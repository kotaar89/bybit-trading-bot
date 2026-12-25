"""
Арена ботов (Multi-Bot Live Competition) v0.5.0.
Позволяет запускать несколько ботов с принципиально разными стратегиями
параллельно внутри одного процесса bot.py на общем WebSocket-потоке Bybit —
без дополнительных аккаунтов, без API-ключей и без доп. сетевых запросов.

Состав по умолчанию:
- Основной бот (реально торгует на Bybit Demo, напр. SUPERTREND_PRO)
- Виртуальные соперники: VWAP_REVERSION (флэт), TTM_SQUEEZE (пробой сжатия), REGIME_SWITCHER (гибрид)
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Optional

import config
from risk_manager import PortfolioRiskManager, PositionRiskState
from strategies import get_strategy

log = logging.getLogger("bot")

TAKER_FEE = 0.00055
MAKER_FEE = 0.00020

BOT_PROFILES: dict[str, dict[str, str]] = {
    "SUPERTREND_PRO": {"label": "TREND PRO", "style": "ТРЕНД 1H", "color": "#E6E3DA"},
    "VWAP_REVERSION": {"label": "VWAP REVERT", "style": "ФЛЭТ VWAP", "color": "#52D98E"},
    "TTM_SQUEEZE": {"label": "TTM SQUEEZE", "style": "ПРОБОЙ VOL", "color": "#EA3D24"},
    "REGIME_SWITCHER": {"label": "ADAPTIVE AI", "style": "ТРЕНД + ФЛЭТ", "color": "#E5A93C"},
    "BB_RSI": {"label": "BB REVERT", "style": "БОКОВИК BB", "color": "#52D98E"},
    "DONCHIAN": {"label": "DONCHIAN", "style": "КАНАЛ ДОНЧ.", "color": "#EA3D24"},
    "MA_RSI": {"label": "MA + RSI", "style": "КРОСС EMA", "color": "#E5A93C"},
    "SUPERTREND": {"label": "SUPERTREND", "style": "ТРЕНД ATR", "color": "#E6E3DA"},
}

FALLBACK_COLORS = ["#E6E3DA", "#52D98E", "#EA3D24", "#E5A93C", "#7DD3FC", "#C4B5FD"]


def build_arena_strategy(name: str):
    """Создаёт экземпляр стратегии Арены с параметрами из config.py."""
    key = (name or "SUPERTREND_PRO").strip().upper()
    strat_use_mtf = config.USE_MTF_FILTER if key not in ("BB_RSI", "VWAP_REVERSION") else False
    return get_strategy(
        key,
        st_period=config.ST_PERIOD,
        st_multiplier=config.ST_MULTIPLIER,
        confirm_ema_period=config.ST_CONFIRM_EMA,
        confirm_lookback=getattr(config, "ST_CONFIRM_LOOKBACK", 1),
        fast_ma=config.FAST_MA,
        slow_ma=config.SLOW_MA,
        rsi_period=config.RSI_PERIOD,
        rsi_long_min=config.RSI_LONG_MIN,
        rsi_long_max=config.RSI_LONG_MAX,
        rsi_short_min=config.RSI_SHORT_MIN,
        rsi_short_max=config.RSI_SHORT_MAX,
        volume_filter=config.VOLUME_FILTER,
        use_mtf_filter=strat_use_mtf,
        htf_ema_period=config.HTF_EMA_PERIOD,
        atr_period=config.ATR_PERIOD,
        cross_lookback=config.SIGNAL_LOOKBACK_CANDLES,
        use_adx_filter=config.USE_ADX_FILTER,
        adx_period=config.ADX_PERIOD,
        adx_threshold=config.ADX_THRESHOLD,
        adx_trend_min=getattr(config, "SWITCHER_ADX_TREND_MIN", 22.0),
        adx_range_max=getattr(config, "SWITCHER_ADX_RANGE_MAX", 18.0),
        er_period=getattr(config, "SWITCHER_ER_PERIOD", 14),
        er_trend_min=getattr(config, "SWITCHER_ER_TREND_MIN", 0.35),
        er_range_max=getattr(config, "SWITCHER_ER_RANGE_MAX", 0.25),
        bb_pctl_window=getattr(config, "SWITCHER_BB_PCTL_WINDOW", 100),
        mr_sl_mult=getattr(config, "SWITCHER_MR_SL_MULT", 1.8),
        mr_tp_mult=getattr(config, "SWITCHER_MR_TP_MULT", 2.5),
    )


class ArenaBot:
    """Один виртуальный бот-участник Арены со своим капиталом, риском и позициями."""

    def __init__(
        self,
        bot_id: str,
        strategy_name: str,
        db=None,
        initial_equity: float = 1000.0,
        leverage: int = 5,
        color: str = "#52D98E",
    ):
        self.lock = threading.RLock()
        self.bot_id = str(bot_id).strip().upper()
        self.strategy_name = str(strategy_name).strip().upper()
        self.db = db
        self.initial_equity = max(10.0, float(initial_equity or 1000.0))
        self.equity = self.initial_equity
        self.leverage = max(1, int(leverage or config.LEVERAGE))
        profile = BOT_PROFILES.get(self.strategy_name, {})
        self.label = profile.get("label", self.strategy_name)
        self.style = profile.get("style", "CUSTOM")
        self.color = profile.get("color", color)

        self.strategy = build_arena_strategy(self.strategy_name)
        self.positions: dict[str, dict] = {}
        self.risk_states: dict[str, PositionRiskState] = {}
        self.last_handled_candles: dict[str, object] = {}
        self.last_prices: dict[str, float] = {}
        self.portfolio_risk = self._new_portfolio_risk(self.equity)

    @staticmethod
    def _new_portfolio_risk(peak_eq: float) -> PortfolioRiskManager:
        return PortfolioRiskManager(
            max_heat_pct=config.MAX_PORTFOLIO_HEAT_PCT,
            use_correlation_scaling=config.USE_CORRELATION_SCALING,
            corr_lookback_bars=config.CORR_LOOKBACK_BARS,
            corr_threshold=config.CORR_THRESHOLD,
            corr_risk_scale=config.CORR_RISK_SCALE,
            use_peak_dd_throttle=config.USE_PEAK_DD_THROTTLE,
            dd_tier1_pct=config.DD_THROTTLE_TIER1_PCT,
            dd_tier1_mult=config.DD_THROTTLE_TIER1_MULT,
            dd_tier2_pct=config.DD_THROTTLE_TIER2_PCT,
            dd_recover_pct=config.DD_THROTTLE_RECOVER_PCT,
            use_loss_cooldown=config.USE_LOSS_STREAK_COOLDOWN,
            symbol_loss_limit=config.LOSS_STREAK_SYMBOL_LIMIT,
            portfolio_loss_limit=config.LOSS_STREAK_PORTFOLIO_LIMIT,
            cooldown_seconds=config.LOSS_STREAK_COOLDOWN_BARS * 3600.0,
            peak_equity=peak_eq,
        )

    def to_dict(self) -> dict:
        with self.lock:
            return {
                "bot_id": self.bot_id,
                "strategy_name": self.strategy_name,
                "initial_equity": self.initial_equity,
                "equity": self.equity,
                "positions": self.positions,
                "risk_states": {s: r.to_dict() for s, r in self.risk_states.items() if r is not None},
                "portfolio_risk": self.portfolio_risk.to_dict(),
            }

    def restore_dict(self, data: dict):
        if not isinstance(data, dict):
            return
        with self.lock:
            if float(data.get("initial_equity") or 0.0) > 0:
                self.initial_equity = float(data["initial_equity"])
            if float(data.get("equity") or 0.0) > 0:
                self.equity = float(data["equity"])
            if isinstance(data.get("positions"), dict):
                self.positions = dict(data["positions"])
            if isinstance(data.get("risk_states"), dict):
                self.risk_states = {
                    s: PositionRiskState.from_dict(r)
                    for s, r in data["risk_states"].items()
                    if isinstance(r, dict)
                }
            if isinstance(data.get("portfolio_risk"), dict):
                self.portfolio_risk = PortfolioRiskManager.from_dict(
                    data["portfolio_risk"],
                    max_heat_pct=config.MAX_PORTFOLIO_HEAT_PCT,
                    use_correlation_scaling=config.USE_CORRELATION_SCALING,
                    corr_lookback_bars=config.CORR_LOOKBACK_BARS,
                    corr_threshold=config.CORR_THRESHOLD,
                    corr_risk_scale=config.CORR_RISK_SCALE,
                    use_peak_dd_throttle=config.USE_PEAK_DD_THROTTLE,
                    dd_tier1_pct=config.DD_THROTTLE_TIER1_PCT,
                    dd_tier1_mult=config.DD_THROTTLE_TIER1_MULT,
                    dd_tier2_pct=config.DD_THROTTLE_TIER2_PCT,
                    dd_recover_pct=config.DD_THROTTLE_RECOVER_PCT,
                    use_loss_cooldown=config.USE_LOSS_STREAK_COOLDOWN,
                    symbol_loss_limit=config.LOSS_STREAK_SYMBOL_LIMIT,
                    portfolio_loss_limit=config.LOSS_STREAK_PORTFOLIO_LIMIT,
                    cooldown_seconds=config.LOSS_STREAK_COOLDOWN_BARS * 3600.0,
                )

    def reset(self, initial_equity: float):
        with self.lock:
            self.initial_equity = max(10.0, float(initial_equity or 1000.0))
            self.equity = self.initial_equity
            self.positions = {}
            self.risk_states = {}
            self.last_handled_candles = {}
            self.portfolio_risk = self._new_portfolio_risk(self.equity)

    def compute_mtm(self) -> tuple[float, float, list[dict]]:
        """Возвращает (mtm_equity, unrealized_pnl, positions_list) по последним котировкам."""
        with self.lock:
            unrealized = 0.0
            pos_list = []
            for sym, pos in self.positions.items():
                if not pos or float(pos.get("size") or 0.0) <= 0:
                    continue
                entry = float(pos.get("entry_price") or 0.0)
                sz = float(pos.get("size") or 0.0)
                mark = float(self.last_prices.get(sym) or pos.get("mark_price") or entry)
                is_long = pos.get("position") == "long" or str(pos.get("side") or "").lower() == "buy"
                diff = (mark - entry) if is_long else (entry - mark)
                pnl_usd = diff * sz if (entry > 0 and sz > 0) else 0.0
                pnl_pct = (diff / entry * 100.0 * self.leverage) if entry > 0 else 0.0
                unrealized += pnl_usd
                risk = self.risk_states.get(sym)
                pos_list.append({
                    "symbol": sym,
                    "side": "Buy" if is_long else "Sell",
                    "size": round(sz, 6),
                    "entry_price": round(entry, 6),
                    "mark_price": round(mark, 6),
                    "stop_loss": round(float(pos.get("stop_loss") or 0.0), 6),
                    "take_profit": round(float(pos.get("take_profit") or 0.0), 6),
                    "breakeven": bool(risk.breakeven_applied) if risk else False,
                    "pnl": round(pnl_usd, 2),
                    "pnl_pct": round(pnl_pct, 2),
                })
            mtm_eq = max(1.0, self.equity + unrealized)
            return mtm_eq, unrealized, pos_list

    def open_position(
        self,
        symbol: str,
        side: str,
        price: float,
        atr_value: float = 0.0,
        klines_map: Optional[dict] = None,
        entry_regime: str = "",
    ) -> Optional[dict]:
        with self.lock:
            sym = symbol.upper()
            if sym in self.positions and self.positions[sym]:
                return None
            if len(self.positions) >= config.MAX_OPEN_POSITIONS:
                return None
            is_long = side.lower() in ("buy", "long")
            target_dir = "long" if is_long else "short"
            same_dir = sum(1 for p in self.positions.values() if p and p.get("position") == target_dir)
            if same_dir >= config.MAX_SAME_DIRECTION_POSITIONS:
                return None

            fill_price = float(price or 0.0)
            if fill_price <= 0:
                return None
            self.last_prices[sym] = fill_price
            fee_rate = MAKER_FEE if config.USE_SMART_EXECUTION else TAKER_FEE

            stops_kwargs = dict(
                entry_price=fill_price,
                side="Buy" if is_long else "Sell",
                atr_value=atr_value,
                stop_loss_pct=config.STOP_LOSS_PCT,
                take_profit_pct=config.TAKE_PROFIT_PCT,
                atr_sl_mult=config.ATR_SL_MULT,
                atr_tp_mult=config.ATR_TP_MULT,
                use_atr=config.USE_ATR_STOPS,
            )
            try:
                stops = self.strategy.calculate_stops(**stops_kwargs, regime=entry_regime) if entry_regime else self.strategy.calculate_stops(**stops_kwargs)
            except TypeError:
                stops = self.strategy.calculate_stops(**stops_kwargs)

            sl_dist = float(stops.get("sl_dist") or (fill_price * config.STOP_LOSS_PCT))
            if sl_dist <= 0:
                return None

            base_risk_usdt = self.equity * config.RISK_PER_TRADE_PCT
            allowed, adj_risk, reason = self.portfolio_risk.check_entry_budget(
                symbol=sym,
                is_long=is_long,
                proposed_risk_usdt=base_risk_usdt,
                equity=self.equity,
                risk_states=self.risk_states,
                open_positions=self.positions,
                klines_map=klines_map,
            )
            if not allowed or adj_risk <= 0:
                return None

            risk_scale_ratio = min(1.0, adj_risk / base_risk_usdt) if base_risk_usdt > 0 else 1.0
            max_margin = self.equity * config.POSITION_SIZE_PCT * risk_scale_ratio
            max_qty = (max_margin * self.leverage) / fill_price
            qty = min(adj_risk / sl_dist, max_qty) if getattr(config, "USE_RISK_BASED_SIZING", True) else max_qty
            notional = qty * fill_price
            if notional < config.MIN_ORDER_NOTIONAL:
                return None

            margin_used = notional / self.leverage
            entry_fee = notional * fee_rate
            now_ts = time.time()
            pos_ref = f"ARENA_{self.bot_id}_{sym}_{int(now_ts)}"

            pos_dict = {
                "symbol": sym,
                "side": "Buy" if is_long else "Sell",
                "position": target_dir,
                "size": qty,
                "entry_price": fill_price,
                "mark_price": fill_price,
                "stop_loss": float(stops["sl"]),
                "take_profit": float(stops["tp"]),
                "margin": margin_used,
                "entry_fee": entry_fee,
            }
            risk = PositionRiskState(
                symbol=sym,
                side="Buy" if is_long else "Sell",
                entry_price=fill_price,
                size=qty,
                initial_size=qty,
                stop_loss=float(stops["sl"]),
                take_profit=float(stops["tp"]),
                atr_value=atr_value,
                r_mult=config.PARTIAL_TP_R_MULT,
                opened_at=now_ts,
                strategy_tag=self.strategy_name,
                entry_regime=entry_regime,
                margin_used=margin_used,
                pos_ref=pos_ref,
            )
            self.positions[sym] = pos_dict
            self.risk_states[sym] = risk

            if self.db is not None:
                self.db.record_arena_trade(
                    bot_id=self.bot_id,
                    symbol=sym,
                    action="ARENA_OPEN",
                    side=pos_dict["side"],
                    strategy=self.strategy_name,
                    price=fill_price,
                    qty=qty,
                    fee_usdt=entry_fee,
                    pos_ref=pos_ref,
                    is_profit=None,
                    details=f"{target_dir.upper()} SL={risk.stop_loss:.4f} TP={risk.take_profit:.4f}",
                    ts=now_ts,
                )
            return pos_dict

    def _finalize_close(self, sym: str, exit_price: float, reason: str, fee_rate: float = TAKER_FEE) -> Optional[dict]:
        pos = self.positions.get(sym)
        risk = self.risk_states.get(sym)
        if not pos or not risk:
            return None

        entry_p = float(risk.entry_price)
        rem_qty = float(risk.size)
        is_long = risk.is_long
        diff = (exit_price - entry_p) if is_long else (entry_p - exit_price)
        gross_usdt = diff * rem_qty
        exit_fee = abs(exit_price * rem_qty) * fee_rate
        entry_fee_share = float(pos.get("entry_fee") or 0.0) * (rem_qty / max(1e-12, risk.initial_size))
        net_usdt = gross_usdt - exit_fee - entry_fee_share
        total_leg_fee = exit_fee + entry_fee_share

        self.equity = max(1.0, self.equity + net_usdt)
        margin_base = float(risk.margin_used or pos.get("margin") or 1.0)
        total_pnl_usdt = net_usdt + float(pos.get("tp1_realized_usdt") or 0.0)
        total_pnl_pct = (total_pnl_usdt / margin_base) * 100.0 if margin_base > 0 else 0.0

        now_ts = time.time()
        self.portfolio_risk.record_closed_trade(sym, total_pnl_usdt, now_ts=now_ts)
        self.portfolio_risk.update_equity(self.equity, valid=True)

        if self.db is not None:
            ret_pct = ((self.equity - self.initial_equity) / self.initial_equity) * 100.0
            self.db.record_arena_trade(
                bot_id=self.bot_id,
                symbol=sym,
                action="ARENA_CLOSE",
                side="Sell" if is_long else "Buy",
                strategy=self.strategy_name,
                price=exit_price,
                qty=rem_qty,
                pnl_pct=total_pnl_pct,
                net_pnl_usdt=net_usdt,
                fee_usdt=total_leg_fee,
                pos_ref=risk.pos_ref,
                is_profit=(total_pnl_usdt > 0),
                details=f"{reason} @ {exit_price:.4f} | Net: {total_pnl_usdt:+.2f}$",
                ts=now_ts,
            )
            self.db.record_arena_equity(
                bot_id=self.bot_id,
                equity=self.equity,
                return_pct=ret_pct,
                ts=int(now_ts),
                min_interval_sec=0,
            )

        self.positions.pop(sym, None)
        self.risk_states.pop(sym, None)
        return {"symbol": sym, "exit_price": exit_price, "net_pnl_usdt": total_pnl_usdt, "reason": reason}

    def close_position(self, symbol: str, price: float, reason: str = "Сигнал") -> Optional[dict]:
        with self.lock:
            sym = symbol.upper()
            if sym not in self.positions or not self.positions[sym]:
                return None
            return self._finalize_close(sym, float(price), reason, fee_rate=TAKER_FEE)

    def on_tick(self, symbol: str, price: float) -> Optional[dict]:
        if price <= 0:
            return None
        with self.lock:
            sym = symbol.upper()
            self.last_prices[sym] = float(price)
            pos = self.positions.get(sym)
            risk = self.risk_states.get(sym)
            if not pos or not risk:
                return None

            pos["mark_price"] = float(price)
            risk.update_price_extremes(price, price)

            # 1. Stop Loss
            if (risk.is_long and price <= risk.stop_loss) or (not risk.is_long and price >= risk.stop_loss):
                reason = "Trailing SL" if risk.trailing_active else ("Безубыток" if risk.breakeven_applied else "SL")
                return self._finalize_close(sym, risk.stop_loss, reason, fee_rate=TAKER_FEE)

            # 2. Partial TP1
            if config.USE_PARTIAL_TP and not risk.tp1_executed:
                trig, close_qty, be_sl = risk.check_partial_tp(
                    price, ratio=config.PARTIAL_TP_RATIO, offset_pct=config.BREAKEVEN_OFFSET
                )
                if trig and close_qty > 0:
                    tp1_p = float(risk.tp1_price)
                    diff = (tp1_p - risk.entry_price) if risk.is_long else (risk.entry_price - tp1_p)
                    gross = diff * close_qty
                    tp1_fee = (tp1_p * close_qty) * (MAKER_FEE if config.USE_EXCHANGE_TP1 else TAKER_FEE)
                    entry_fee_share = float(pos.get("entry_fee") or 0.0) * (close_qty / max(1e-12, risk.initial_size))
                    net_tp1 = gross - tp1_fee - entry_fee_share
                    self.equity = max(1.0, self.equity + net_tp1)
                    pos["tp1_realized_usdt"] = float(pos.get("tp1_realized_usdt") or 0.0) + net_tp1
                    risk.tp1_executed = True
                    risk.tp1_closed_qty = close_qty
                    risk.tp1_fill_price = tp1_p
                    risk.size = max(0.0, risk.size - close_qty)
                    pos["size"] = risk.size
                    if config.PARTIAL_TP_MOVE_BE:
                        if (risk.is_long and be_sl > risk.stop_loss) or (not risk.is_long and be_sl < risk.stop_loss):
                            risk.stop_loss = be_sl
                            pos["stop_loss"] = be_sl
                        risk.breakeven_applied = True
                    if self.db is not None:
                        self.db.record_arena_trade(
                            bot_id=self.bot_id,
                            symbol=sym,
                            action="ЧАСТИЧНЫЙ TP",
                            side="Sell" if risk.is_long else "Buy",
                            strategy=self.strategy_name,
                            price=tp1_p,
                            qty=close_qty,
                            net_pnl_usdt=net_tp1,
                            fee_usdt=tp1_fee + entry_fee_share,
                            pos_ref=risk.pos_ref,
                            is_profit=(net_tp1 > 0),
                            details=f"TP1 @ {tp1_p:.4f} | Net: {net_tp1:+.2f}$",
                        )

            # 3. TP2
            if (risk.is_long and price >= risk.take_profit) or (not risk.is_long and price <= risk.take_profit):
                reason = "TP2" if risk.tp1_executed else "TP"
                return self._finalize_close(sym, risk.take_profit, reason, fee_rate=MAKER_FEE)

            # 4. Time-Stop
            if config.USE_TIME_STOP:
                ts_act, new_sl, ts_reason = risk.check_time_stop(
                    current_price=price,
                    now_ts=time.time(),
                    max_hours=config.TIME_STOP_HOURS,
                    hard_hours=config.TIME_STOP_HARD_HOURS,
                    min_r_progress=config.TIME_STOP_MIN_R,
                    offset_pct=config.BREAKEVEN_OFFSET,
                )
                if ts_act == "close":
                    return self._finalize_close(sym, price, ts_reason, fee_rate=TAKER_FEE)
                elif ts_act == "tighten_be":
                    risk.stop_loss = new_sl
                    pos["stop_loss"] = new_sl
                    risk.breakeven_applied = True
                    risk.time_stop_tightened = True

            # 5. Breakeven & Trailing
            if config.USE_BREAKEVEN and not risk.breakeven_applied:
                be_upd, be_sl = risk.check_breakeven(
                    price, config.BREAKEVEN_TRIGGER, config.BREAKEVEN_OFFSET, config.BREAKEVEN_R_MULT
                )
                if be_upd:
                    risk.stop_loss = be_sl
                    pos["stop_loss"] = be_sl
                    risk.breakeven_applied = True

            if config.USE_TRAILING_STOP and getattr(risk, "entry_regime", "") != "RANGE":
                tr_upd, tr_sl = risk.check_trailing_stop(
                    price, price, price,
                    config.TRAILING_STOP_TRIGGER,
                    config.TRAILING_STOP_ATR_MULT,
                    config.TRAILING_STOP_FALLBACK,
                    config.TRAILING_STOP_R_MULT,
                )
                if tr_upd:
                    risk.stop_loss = tr_sl
                    pos["stop_loss"] = tr_sl
        return None

    def process_candle(
        self,
        symbol: str,
        df,
        price: float,
        htf_df=None,
        klines_map: Optional[dict] = None,
        regime_allowed_fn=None,
        candle_idx: int = -2,
        htf_candle_idx: int = -2,
    ) -> bool:
        """Оценивает свечной сигнал этого участника Арены. Возвращает True при изменении позиций."""
        if df is None or df.empty or len(df) < 35:
            return False
        sym = symbol.upper()
        self.last_prices[sym] = float(price)

        calc_df = self.strategy.calculate_indicators(df.copy())
        idx = candle_idx if abs(candle_idx) <= len(calc_df) else (-2 if len(calc_df) >= 2 else -1)
        if len(calc_df) < abs(idx):
            return False
        sig_candle = calc_df.iloc[idx]
        sig_ts = sig_candle.get("timestamp")
        if sig_ts == self.last_handled_candles.get(sym):
            return False
        self.last_handled_candles[sym] = sig_ts

        sig = int(sig_candle.get("signal", 0))
        exit_sig = int(sig_candle.get("exit_signal", sig))
        atr = float(sig_candle.get("ATR", 0.0) or 0.0)
        entry_regime = str(sig_candle.get("SIGNAL_REGIME", ""))
        changed = False

        cur_pos = self.positions.get(sym)
        cur_risk = self.risk_states.get(sym)
        if cur_pos and cur_risk:
            if (exit_sig == 1 and not cur_risk.is_long) or (exit_sig == -1 and cur_risk.is_long):
                self.close_position(sym, price, reason="Смена сигнала")
                cur_pos = None
                changed = True
            elif cur_risk.entry_regime == "RANGE":
                if (cur_risk.is_long and bool(sig_candle.get("mr_exit_long", False))) or (
                    not cur_risk.is_long and bool(sig_candle.get("mr_exit_short", False))
                ):
                    self.close_position(sym, price, reason="Mean-Reversion цель")
                    cur_pos = None
                    changed = True

        if sig != 0 and not cur_pos:
            if callable(regime_allowed_fn) and entry_regime != "RANGE":
                ok, _ = regime_allowed_fn(sym, sig)
                if not ok:
                    return changed
            if getattr(self.strategy, "use_mtf_filter", False) and htf_df is not None and entry_regime != "RANGE":
                try:
                    htf_trend = self.strategy.get_mtf_trend(htf_df, candle_idx=htf_candle_idx)
                except TypeError:
                    htf_trend = self.strategy.get_mtf_trend(htf_df)
                if (sig == 1 and htf_trend == "bearish") or (sig == -1 and htf_trend == "bullish"):
                    return changed
            opened = self.open_position(
                symbol=sym,
                side="Buy" if sig == 1 else "Sell",
                price=price,
                atr_value=atr,
                klines_map=klines_map,
                entry_regime=entry_regime,
            )
            if opened is not None:
                changed = True
        return changed


class ArenaManager:
    """Координатор живого соревнования 4 ботов (1 реальный Demo + 3 виртуальных соперника)."""

    def __init__(
        self,
        db=None,
        main_strategy_name: str = "SUPERTREND_PRO",
        main_start_equity: float = 1000.0,
        initial_balance: Optional[float] = None,
        strategies: Optional[list[str]] = None,
        leverage: int = 5,
    ):
        self.lock = threading.RLock()
        self.db = db
        self.main_strategy_name = str(main_strategy_name or "SUPERTREND_PRO").strip().upper()
        self.main_bot_id = self.main_strategy_name
        self.initial_balance = max(10.0, float(initial_balance or getattr(config, "ARENA_INITIAL_BALANCE", 1000.0)))
        self.leverage = max(1, int(leverage or config.LEVERAGE))

        roster_raw = list(strategies or getattr(config, "ARENA_STRATEGIES", None) or [
            "SUPERTREND_PRO", "VWAP_REVERSION", "TTM_SQUEEZE", "REGIME_SWITCHER"
        ])
        roster: list[str] = []
        for s in [self.main_strategy_name] + [str(x).strip().upper() for x in roster_raw]:
            if s and s not in roster:
                roster.append(s)
        self.roster = roster

        self.round_started_at = time.time()
        self.main_start_equity = max(1.0, float(main_start_equity or self.initial_balance))
        self.main_peak_equity = self.main_start_equity

        self.bots: dict[str, ArenaBot] = {}
        for idx, strat in enumerate(self.roster):
            if strat == self.main_bot_id:
                continue
            self.bots[strat] = ArenaBot(
                bot_id=strat,
                strategy_name=strat,
                db=self.db,
                initial_equity=self.initial_balance,
                leverage=self.leverage,
                color=FALLBACK_COLORS[idx % len(FALLBACK_COLORS)],
            )

        restored = self.load_state()
        if not restored:
            self.record_periodic_snapshots(self.main_start_equity, force=True)
            self.persist_state()

    def persist_state(self):
        if self.db is None:
            return
        with self.lock:
            payload = {
                "round_started_at": self.round_started_at,
                "main_bot_id": self.main_bot_id,
                "main_start_equity": self.main_start_equity,
                "main_peak_equity": self.main_peak_equity,
                "initial_balance": self.initial_balance,
                "roster": self.roster,
                "bots": {bid: b.to_dict() for bid, b in self.bots.items()},
            }
        try:
            self.db.set_runtime_value("arena_state", payload)
        except Exception as e:
            log.debug(f"[ARENA] Ошибка сохранения состояния: {e}")

    def load_state(self) -> bool:
        if self.db is None:
            return False
        try:
            data = self.db.get_runtime_value("arena_state")
        except Exception:
            return False
        if not isinstance(data, dict):
            return False
        with self.lock:
            if float(data.get("round_started_at") or 0.0) > 0:
                self.round_started_at = float(data["round_started_at"])
            if float(data.get("main_start_equity") or 0.0) > 0:
                self.main_start_equity = float(data["main_start_equity"])
            if float(data.get("main_peak_equity") or 0.0) > 0:
                self.main_peak_equity = float(data["main_peak_equity"])
            bots_raw = data.get("bots")
            if isinstance(bots_raw, dict):
                for bid, b_data in bots_raw.items():
                    if bid in self.bots and isinstance(b_data, dict):
                        self.bots[bid].restore_dict(b_data)
        return True

    def reset_round(self, main_current_equity: float):
        """Начинает новый раунд Арены с чистого листа (0.00% для всех ботов)."""
        with self.lock:
            self.round_started_at = time.time()
            self.main_start_equity = max(1.0, float(main_current_equity or self.initial_balance))
            self.main_peak_equity = self.main_start_equity
            for bot in self.bots.values():
                bot.reset(self.initial_balance)
            if self.db is not None:
                self.db.clear_arena_data()
            self.record_periodic_snapshots(self.main_start_equity, force=True)
            self.persist_state()
            log.info(f"[ARENA] Старт нового раунда | Основной капитал: {self.main_start_equity:.2f} USDT | Ботов: {len(self.roster)}")

    def on_tick(self, symbol: str, price: float):
        if price <= 0:
            return
        changed = False
        for bot in self.bots.values():
            try:
                res = bot.on_tick(symbol, price)
                if res is not None:
                    changed = True
            except Exception as e:
                log.debug(f"[ARENA][{bot.bot_id}] tick error: {e}")
        if changed:
            self.persist_state()

    def process_candle(
        self,
        symbol: str,
        df,
        price: float,
        htf_df=None,
        klines_map: Optional[dict] = None,
        regime_allowed_fn=None,
        candle_idx: int = -2,
        htf_candle_idx: int = -2,
    ):
        changed = False
        for bot in self.bots.values():
            try:
                if bot.process_candle(
                    symbol=symbol,
                    df=df,
                    price=price,
                    htf_df=htf_df,
                    klines_map=klines_map,
                    regime_allowed_fn=regime_allowed_fn,
                    candle_idx=candle_idx,
                    htf_candle_idx=htf_candle_idx,
                ):
                    changed = True
            except Exception as e:
                log.debug(f"[ARENA][{bot.bot_id}] candle error: {e}")
        if changed:
            self.persist_state()

    def record_periodic_snapshots(self, main_equity: float, force: bool = False):
        if self.db is None:
            return
        now_i = int(time.time())
        min_iv = 0 if force else 300
        with self.lock:
            m_eq = max(1.0, float(main_equity or self.main_start_equity))
            if m_eq > self.main_peak_equity:
                self.main_peak_equity = m_eq
            m_ret = ((m_eq - self.main_start_equity) / self.main_start_equity) * 100.0
            self.db.record_arena_equity(self.main_bot_id, m_eq, m_ret, ts=now_i, min_interval_sec=min_iv)

            for bid, bot in self.bots.items():
                mtm_eq, _, _ = bot.compute_mtm()
                ret_pct = ((mtm_eq - bot.initial_equity) / bot.initial_equity) * 100.0
                self.db.record_arena_equity(bid, mtm_eq, ret_pct, ts=now_i, min_interval_sec=min_iv)

    def get_snapshot(self, main_status: Optional[dict] = None) -> dict:
        """Собирает полный лидерборд и наложенные кривые доходности для UI."""
        main_st = main_status or {}
        arena_stats = self.db.get_arena_stats_by_bot() if self.db is not None else {}
        curves = self.db.get_arena_equity_curves(limit_per_bot=300) if self.db is not None else {}
        main_stats = self.db.get_main_stats_since(self.round_started_at) if self.db is not None else {}

        with self.lock:
            m_eq = float(main_st.get("equity") or self.main_start_equity)
            if m_eq > self.main_peak_equity:
                self.main_peak_equity = m_eq
            m_ret = ((m_eq - self.main_start_equity) / self.main_start_equity) * 100.0 if self.main_start_equity > 0 else 0.0
            m_dd = max(
                0.0,
                ((self.main_peak_equity - m_eq) / self.main_peak_equity * 100.0) if self.main_peak_equity > 0 else 0.0,
                float(arena_stats.get(self.main_bot_id, {}).get("max_drawdown_pct", 0.0)),
            )
            m_profile = BOT_PROFILES.get(self.main_strategy_name, {})
            m_positions = list(main_st.get("positions") or [])

            rows: list[dict] = [
                {
                    "id": self.main_bot_id,
                    "label": m_profile.get("label", self.main_strategy_name),
                    "strategy": self.main_strategy_name,
                    "style": m_profile.get("style", "ОСНОВНОЙ"),
                    "color": m_profile.get("color", "#E6E3DA"),
                    "is_live": True,
                    "equity": round(m_eq, 2),
                    "initial_equity": round(self.main_start_equity, 2),
                    "return_pct": round(m_ret, 2),
                    "unrealized_pnl": round(float(main_st.get("unrealized_pnl") or 0.0), 2),
                    "net_pnl_usdt": round(m_eq - self.main_start_equity, 2),
                    "trades": int(main_stats.get("trades", 0)),
                    "wins": int(main_stats.get("wins", 0)),
                    "losses": int(main_stats.get("losses", 0)),
                    "win_rate": float(main_stats.get("win_rate", 0.0)),
                    "profit_factor": float(main_stats.get("profit_factor", 0.0)),
                    "fees_usdt": float(main_stats.get("fees_usdt", 0.0)),
                    "max_drawdown_pct": round(m_dd, 2),
                    "open_positions_count": len(m_positions),
                    "positions": m_positions,
                }
            ]

            for bid, bot in self.bots.items():
                mtm_eq, unreal, pos_list = bot.compute_mtm()
                st = arena_stats.get(bid, {})
                ret_pct = ((mtm_eq - bot.initial_equity) / bot.initial_equity) * 100.0
                cur_dd = max(
                    float(st.get("max_drawdown_pct", 0.0)),
                    ((bot.portfolio_risk.peak_equity - mtm_eq) / bot.portfolio_risk.peak_equity * 100.0)
                    if bot.portfolio_risk.peak_equity > 0 and mtm_eq < bot.portfolio_risk.peak_equity
                    else 0.0,
                )
                rows.append({
                    "id": bid,
                    "label": bot.label,
                    "strategy": bot.strategy_name,
                    "style": bot.style,
                    "color": bot.color,
                    "is_live": False,
                    "equity": round(mtm_eq, 2),
                    "initial_equity": round(bot.initial_equity, 2),
                    "return_pct": round(ret_pct, 2),
                    "unrealized_pnl": round(unreal, 2),
                    "net_pnl_usdt": round(mtm_eq - bot.initial_equity, 2),
                    "trades": int(st.get("trades", 0)),
                    "wins": int(st.get("wins", 0)),
                    "losses": int(st.get("losses", 0)),
                    "win_rate": float(st.get("win_rate", 0.0)),
                    "profit_factor": float(st.get("profit_factor", 0.0)),
                    "fees_usdt": float(st.get("fees_usdt", 0.0)),
                    "max_drawdown_pct": round(cur_dd, 2),
                    "open_positions_count": len(pos_list),
                    "positions": pos_list,
                })

            # Рейтинг: сначала по Return %, при равенстве по Profit Factor и минимальному MaxDD
            rows.sort(key=lambda r: (r["return_pct"], r["profit_factor"], -r["max_drawdown_pct"], r["is_live"]), reverse=True)
            for idx, r in enumerate(rows, 1):
                r["rank"] = idx

            # Добавляем актуальную точку в конец каждой кривой для живого графика
            now_t = int(time.time())
            for r in rows:
                bid = r["id"]
                pts = list(curves.get(bid, []))
                if not pts:
                    pts.append({"time": int(self.round_started_at), "value": 0.0, "equity": r["initial_equity"]})
                last_t = pts[-1]["time"]
                if now_t > last_t:
                    pts.append({"time": now_t, "value": r["return_pct"], "equity": r["equity"]})
                elif pts:
                    pts[-1]["value"] = r["return_pct"]
                    pts[-1]["equity"] = r["equity"]
                curves[bid] = pts

            elapsed_h = max(0.0, (time.time() - self.round_started_at) / 3600.0)
            return {
                "enabled": True,
                "round_started_at": int(self.round_started_at),
                "round_duration_hours": round(elapsed_h, 2),
                "main_bot_id": self.main_bot_id,
                "leaderboard": rows,
                "equity_curves": curves,
            }
