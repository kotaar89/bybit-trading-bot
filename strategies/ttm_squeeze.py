"""
Стратегия пробоя сжатой волатильности: TTM Squeeze Breakout (v0.5.0).
Принцип работы:
- Определяет сжатие волатильности (Squeeze ON), когда полосы Боллинджера (20, 2.0)
  целиком заходят внутрь канала Кельтнера (20, 1.5 * ATR).
- Входит в момент «выстрела пружины» (Squeeze Release) по направлению ускоряющегося
  осциллятора импульса (TTM Momentum) с подтверждением всплеска объёма и 4H MTF-тренда.
- Использует асимметричные стопы пробоя (SL = 2.0 * ATR, TP = 5.0 * ATR).
"""

import numpy as np
import pandas as pd
from strategies.base import BaseStrategy


class TtmSqueezeStrategy(BaseStrategy):
    """Volatility Compression / Breakout стратегия на основе TTM Squeeze."""

    def __init__(
        self,
        bb_period: int = 20,
        bb_std: float = 2.0,
        kc_period: int = 20,
        kc_atr_mult: float = 1.5,
        min_squeeze_bars: int = 2,
        squeeze_lookback: int = 4,
        vol_sma_period: int = 20,
        vol_threshold_mult: float = 1.05,
        atr_period: int = 14,
        adx_period: int = 14,
        rsi_period: int = 14,
        breakout_sl_mult: float = 2.0,
        breakout_tp_mult: float = 5.0,
        volume_filter: bool = True,
        use_mtf_filter: bool = True,
        htf_ema_period: int = 200,
        **kwargs,
    ):
        super().__init__(
            name="TTM_SQUEEZE",
            use_mtf_filter=use_mtf_filter,
            htf_ema_period=htf_ema_period,
            **kwargs,
        )
        self.bb_period = max(10, int(bb_period))
        self.bb_std = float(bb_std)
        self.kc_period = max(10, int(kc_period))
        self.kc_atr_mult = float(kc_atr_mult)
        self.min_squeeze_bars = max(1, int(min_squeeze_bars))
        self.squeeze_lookback = max(1, int(squeeze_lookback))
        self.vol_sma_period = max(10, int(vol_sma_period))
        self.vol_threshold_mult = float(vol_threshold_mult)
        self.atr_period = int(atr_period)
        self.adx_period = int(adx_period)
        self.rsi_period = int(rsi_period)
        self.breakout_sl_mult = float(breakout_sl_mult)
        self.breakout_tp_mult = float(breakout_tp_mult)
        self.volume_filter = bool(volume_filter)
        self.use_mtf_filter = bool(use_mtf_filter)
        self.htf_ema_period = int(htf_ema_period)

    def calculate_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        min_req = max(self.bb_period, self.kc_period, self.vol_sma_period, self.atr_period) + 8
        if len(df) < min_req:
            df["signal"] = 0
            df["exit_signal"] = 0
            df["ATR"] = 0.0
            df["SQUEEZE_ON"] = False
            df["TTM_MOM"] = 0.0
            return df

        bb_u, bb_m, bb_l, _ = self.calc_bollinger_bands(df["close"], self.bb_period, self.bb_std)
        atr = self.calc_atr(df, self.atr_period)
        kc_mid = self.calc_ema(df["close"], self.kc_period)
        kc_u = kc_mid + self.kc_atr_mult * atr
        kc_l = kc_mid - self.kc_atr_mult * atr

        squeeze_on = (bb_u < kc_u) & (bb_l > kc_l)
        squeeze_cnt = squeeze_on.astype(int).rolling(self.squeeze_lookback + self.min_squeeze_bars, min_periods=1).sum()

        # Классический TTM Momentum: отклонение цены от середины Donchian + SMA, сглаженное EMA(3)
        hh = df["high"].rolling(self.kc_period, min_periods=self.kc_period).max()
        ll = df["low"].rolling(self.kc_period, min_periods=self.kc_period).min()
        donch_mid = (hh + ll) / 2.0
        baseline = (donch_mid + bb_m) / 2.0
        mom_raw = (df["close"] - baseline).fillna(0.0)
        mom = self.calc_ema(mom_raw, 3)

        vol_sma = self.calc_sma(df["volume"], self.vol_sma_period)
        if self.volume_filter:
            vol_ok = df["volume"] >= (vol_sma * self.vol_threshold_mult)
        else:
            vol_ok = pd.Series(True, index=df.index)

        df["BB_upper"] = bb_u
        df["BB_middle"] = bb_m
        df["BB_lower"] = bb_l
        df["KC_upper"] = kc_u
        df["KC_lower"] = kc_l
        df["SQUEEZE_ON"] = squeeze_on
        df["TTM_MOM"] = mom
        df["ATR"] = atr
        df["ADX"] = self.calc_adx(df, self.adx_period)
        df["RSI"] = self.calc_rsi(df["close"], self.rsi_period)
        df["VOL_SMA"] = vol_sma
        df["Trend"] = np.where(mom >= 0, 1, -1)

        df["signal"] = 0
        df["exit_signal"] = 0

        # Выстрел из сжатия: недавнее сжатие >= min_squeeze_bars и выход из squeeze (или пробой границы KC)
        had_compression = squeeze_cnt.shift(1) >= self.min_squeeze_bars
        released = (~squeeze_on) & had_compression
        breakout_up = released & (mom > 0) & (mom > mom.shift(1)) & (df["close"] > bb_m)
        breakout_dn = released & (mom < 0) & (mom < mom.shift(1)) & (df["close"] < bb_m)

        # Разворотный exit_signal при смене знака импульса
        mom_flip_up = (mom > 0) & (mom.shift(1) <= 0)
        mom_flip_dn = (mom < 0) & (mom.shift(1) >= 0)
        df.loc[mom_flip_up | breakout_up, "exit_signal"] = 1
        df.loc[mom_flip_dn | breakout_dn, "exit_signal"] = -1

        df.loc[breakout_up & vol_ok, "signal"] = 1
        df.loc[breakout_dn & vol_ok, "signal"] = -1
        df["SIGNAL_REGIME"] = "TREND"

        return self.apply_mtf_filter_to_df(df)

    def calculate_stops(
        self,
        entry_price: float,
        side: str,
        atr_value: float = 0.0,
        stop_loss_pct: float = 0.02,
        take_profit_pct: float = 0.055,
        atr_sl_mult: float = 2.0,
        atr_tp_mult: float = 5.0,
        use_atr: bool = True,
        **kwargs,
    ) -> dict:
        return super().calculate_stops(
            entry_price=entry_price,
            side=side,
            atr_value=atr_value,
            stop_loss_pct=stop_loss_pct,
            take_profit_pct=take_profit_pct,
            atr_sl_mult=self.breakout_sl_mult,
            atr_tp_mult=self.breakout_tp_mult,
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
