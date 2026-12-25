"""
Стратегия контртрендового возврата к справедливой цене: Rolling VWAP + Z-Score + RSI (v0.5.0).
Принципиально отличается от трендовых стратегий:
- Рассчитывает скользящий VWAP и стандартное отклонение цены от него (Z-score).
- Входит в LONG при сильном отклонении цены вниз (Z <= -z_entry) и перепроданности RSI
  при подтверждении разворота свечи и отсутствии экстремального безоткатного тренда (ADX <= adx_max).
- Входит в SHORT при сильном перегреве выше VWAP (Z >= +z_entry) и RSI >= rsi_overbought.
- Фиксирует прибыль при возврате к средней линии VWAP (mr_exit_long / mr_exit_short).
"""

import numpy as np
import pandas as pd
from strategies.base import BaseStrategy


class VwapReversionStrategy(BaseStrategy):
    """Mean-Reversion стратегия на базе скользящего VWAP, Z-score отклонения и RSI."""

    supports_mtf_filter: bool = False

    def __init__(
        self,
        vwap_period: int = 48,
        z_entry: float = 2.0,
        rsi_period: int = 14,
        rsi_oversold: float = 36.0,
        rsi_overbought: float = 64.0,
        adx_period: int = 14,
        adx_max: float = 36.0,
        atr_period: int = 14,
        mr_sl_mult: float = 1.8,
        mr_tp_mult: float = 2.6,
        use_mtf_filter: bool = False,
        htf_ema_period: int = 200,
        **kwargs,
    ):
        super().__init__(
            name="VWAP_REVERSION",
            use_mtf_filter=use_mtf_filter,
            htf_ema_period=htf_ema_period,
            **kwargs,
        )
        self.vwap_period = max(12, int(vwap_period))
        self.z_entry = float(z_entry)
        self.rsi_period = int(rsi_period)
        self.rsi_oversold = float(rsi_oversold)
        self.rsi_overbought = float(rsi_overbought)
        self.adx_period = int(adx_period)
        self.adx_max = float(adx_max)
        self.atr_period = int(atr_period)
        self.mr_sl_mult = float(mr_sl_mult)
        self.mr_tp_mult = float(mr_tp_mult)
        self.use_mtf_filter = bool(use_mtf_filter)
        self.htf_ema_period = int(htf_ema_period)

    def calculate_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        min_req = max(self.vwap_period, self.rsi_period, self.adx_period, self.atr_period) + 5
        if len(df) < min_req:
            df["signal"] = 0
            df["exit_signal"] = 0
            df["ATR"] = 0.0
            df["SIGNAL_REGIME"] = "RANGE"
            df["mr_exit_long"] = False
            df["mr_exit_short"] = False
            return df

        typical = (df["high"] + df["low"] + df["close"]) / 3.0
        vol = df["volume"].astype(float).clip(lower=0.0)
        pv_sum = (typical * vol).rolling(self.vwap_period, min_periods=self.vwap_period).sum()
        v_sum = vol.rolling(self.vwap_period, min_periods=self.vwap_period).sum().replace(0.0, np.nan)
        vwap = (pv_sum / v_sum).fillna(typical.rolling(self.vwap_period, min_periods=1).mean())

        dev = typical - vwap
        vwap_std = dev.rolling(self.vwap_period, min_periods=self.vwap_period).std().replace(0.0, np.nan)
        z_score = ((df["close"] - vwap) / vwap_std).replace([np.inf, -np.inf], np.nan).fillna(0.0)

        df["VWAP"] = vwap
        df["VWAP_STD"] = vwap_std
        df["VWAP_Z"] = z_score
        df["BB_middle"] = vwap
        df["RSI"] = self.calc_rsi(df["close"], self.rsi_period)
        df["ADX"] = self.calc_adx(df, self.adx_period)
        df["ATR"] = self.calc_atr(df, self.atr_period)
        df["Trend"] = np.where(df["close"] >= vwap, 1, -1)

        df["signal"] = 0
        df["exit_signal"] = 0

        not_parabolic = df["ADX"] <= self.adx_max
        lower_band = vwap - self.z_entry * vwap_std
        upper_band = vwap + self.z_entry * vwap_std

        bar_range = (df["high"] - df["low"]).replace(0.0, np.nan)
        bull_reject = (df["close"] > df["open"]) | (((df["close"] - df["low"]) / bar_range) >= 0.55)
        bear_reject = (df["close"] < df["open"]) | (((df["high"] - df["close"]) / bar_range) >= 0.55)

        long_cond = (
            ((df["VWAP_Z"] <= -self.z_entry) | (df["low"] <= lower_band))
            & (df["RSI"] <= self.rsi_oversold)
            & bull_reject
            & not_parabolic
            & vwap_std.notna()
        )
        short_cond = (
            ((df["VWAP_Z"] >= self.z_entry) | (df["high"] >= upper_band))
            & (df["RSI"] >= self.rsi_overbought)
            & bear_reject
            & not_parabolic
            & vwap_std.notna()
        )

        df.loc[long_cond, "signal"] = 1
        df.loc[short_cond, "signal"] = -1
        df.loc[long_cond, "exit_signal"] = 1
        df.loc[short_cond, "exit_signal"] = -1

        df["SIGNAL_REGIME"] = "RANGE"
        df["mr_exit_long"] = (df["close"] >= df["VWAP"]) & df["VWAP"].notna()
        df["mr_exit_short"] = (df["close"] <= df["VWAP"]) & df["VWAP"].notna()

        return self.apply_mtf_filter_to_df(df)

    def calculate_stops(
        self,
        entry_price: float,
        side: str,
        atr_value: float = 0.0,
        stop_loss_pct: float = 0.02,
        take_profit_pct: float = 0.035,
        atr_sl_mult: float = 1.8,
        atr_tp_mult: float = 2.6,
        use_atr: bool = True,
        **kwargs,
    ) -> dict:
        return super().calculate_stops(
            entry_price=entry_price,
            side=side,
            atr_value=atr_value,
            stop_loss_pct=stop_loss_pct,
            take_profit_pct=take_profit_pct,
            atr_sl_mult=min(float(atr_sl_mult), self.mr_sl_mult) if atr_sl_mult > 0 else self.mr_sl_mult,
            atr_tp_mult=min(float(atr_tp_mult), self.mr_tp_mult) if atr_tp_mult > 0 else self.mr_tp_mult,
            use_atr=use_atr,
        )

    def generate_signal(self, df: pd.DataFrame, htf_df: pd.DataFrame | None = None, candle_idx: int = -2) -> int:
        if "signal" not in df.columns or "ATR" not in df.columns:
            df = self.calculate_indicators(df)
        if len(df) < abs(candle_idx):
            return 0
        raw_signal = int(df["signal"].iloc[candle_idx])
        if raw_signal == 0:
            return 0
        if self.use_mtf_filter and htf_df is not None and "HTF_EMA" not in df.columns:
            trend = self.get_mtf_trend(htf_df)
            if raw_signal == 1 and trend == "bearish":
                return 0
            if raw_signal == -1 and trend == "bullish":
                return 0
        return raw_signal
