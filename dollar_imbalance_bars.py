import gc
from dataclasses import dataclass
from calendar import monthrange
from pathlib import Path
from typing import Callable, Generator, Iterable, Optional

import matplotlib.pyplot as plt
import numba as nb
import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
import pandas as pd

@dataclass
class _EWMState:
    exp_T: float
    mu_b: float
    p_buy: float
    v_buy: float
    v_sell: float

@nb.njit
def _scan_one_bar(bt, price, size, exp_T, p_buy, v_buy, v_sell, min_size, threshold_scale):
    n = len(bt)
    theta = 0.0
    for j in range(n):
        theta += bt[j] * price[j] * size[j]

        v_plus = p_buy * v_buy
        v_minus = (1.0 - p_buy) * v_sell
        exp_metric = exp_T * abs(v_plus - v_minus)
        threshold = max(1.0, threshold_scale * exp_metric)

        if (j + 1) >= min_size and abs(theta) >= threshold:
            return j + 1  # bar ends at index j

    return -1  # No bar found


@nb.njit(cache=True, fastmath=True)
def _compute_bar_indices(cum_notional: np.ndarray, threshold: float):
    total = cum_notional[-1]
    if total < threshold:
        return np.empty(0, np.int64), np.empty(0, np.int64)

    n_bars = int(total // threshold)
    cuts = np.arange(threshold, (n_bars + 1) * threshold, threshold)
    ends = np.searchsorted(cum_notional, cuts)
    # ensure unique, valid
    ends = np.unique(ends[ends < len(cum_notional)])
    if len(ends) == 0:
        return np.empty(0, np.int64), np.empty(0, np.int64)

    starts = np.empty_like(ends)
    starts[0] = 0
    starts[1:] = ends[:-1]
    return starts, ends


@nb.njit(cache=True, fastmath=True)
def _ewma_z(x: np.ndarray, mu_prev: float, var_prev: float, alpha: float):
    n = len(x)
    mu = np.empty(n, np.float64)
    var = np.empty(n, np.float64)
    mu[0], var[0] = mu_prev, var_prev
    for i in range(1, n):
        xi = x[i - 1]
        m = (1 - alpha) * mu[i - 1] + alpha * xi
        d = xi - m
        v = (1 - alpha) * var[i - 1] + alpha * d * d
        mu[i], var[i] = m, v
    std = np.sqrt(np.maximum(var, 1e-12))
    z = np.clip((x - mu) / std, -10.0, 10.0)
    return z, mu[-1], var[-1]


# ============================== Class ==============================

class DfPrep:
    """
    One class to:
      • resolve paths
      • stream parquet in fixed row batches across many files (MBO)
      • build dollar bars (fixed/adaptive threshold) with proper carryover of partial bars
      • EWMA-standardize bars with continuity (last-N warm start; no future leak)

    Buffers
    -------
      - self._raw_carry: Polars DF of leftover RAW MBO rows (unencoded) for next batch
      - self._ewma_tail_raw: Polars DF of last-N RAW bars for continuity
    """

    # ---------------------- init ----------------------
    def __init__(
        self,
        *,
        ewma_tail_len: int = 200,
        info_alpha: float = 0.05,
        min_bar_size: int = 10,
        info_threshold_scale: float = 1.0,
    ):
        # Paths
        self.trade_root_dir = Path(__file__).resolve().parents[2]
        self.data_dir = self.trade_root_dir / "data"
        self.historical_dir = self.data_dir / "historical"

        # Dollar-bar carry (RAW MBO rows)
        self._raw_carry: pl.DataFrame = pl.DataFrame()

        # EWMA continuity
        self._ewma_tail_raw: pl.DataFrame = pl.DataFrame()
        self._ewma_tail_len: int = int(ewma_tail_len)
        self.ewma_mu: dict[str, float] = {}
        self.ewma_var: dict[str, float] = {}
        self._ewma_inited: bool = False
        self._alpha_anchor: Optional[float] = None
        # Information-bar state
        self.leftover: pd.DataFrame = pd.DataFrame()
        self._prev_bt: int = 1
        self._last_price: Optional[float] = None
        self._state: Optional[_EWMState] = None
        self.info_alpha: float = float(np.clip(info_alpha, 1e-4, 1.0))
        self.info_threshold_scale: float = float(max(info_threshold_scale, 1e-6))
        self.min_bar_size: int = max(1, int(min_bar_size))
        self._info_leftover: pd.DataFrame = pd.DataFrame()
        # active order tracker (no leak)
        self._active_order_sum: float = 0.0
        self._active_order_count: int = 0
        self._info_last_ts: Optional[int] = None
        self._info_reset_gap_ns: int = 6 * 60 * 60 * 1_000_000_000  # 6 hours

    def load_data(
        self,
        path: Path | str,
        *,
        mbo: bool = True,
        batch_size: int = 10_000_000,
        preprocess: bool = True,
        load_all: bool = True,
        from_: Optional[str] = None,
        to: Optional[str] = None,
        progress_cb: Optional[Callable[[str], None]] = None,
    ) -> Generator[pl.DataFrame, None, None]:
        """
        Stream Polars DataFrame batches from a directory of parquet files using PyArrow
        batches for memory & speed.

        Notes
        -----
        - This function DOES NOT merge carry. Carry is handled inside `dollar_bars()`.
        - Keeps schema minimal to speed everything else.
        """
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(path)

        # columns we keep for MBO speed
        wanted_cols = [
            "ts_recv", "action", "side", "price", "size", "order_id", "ts_in_delta",
        ]

        def preprocess_pl(df: pl.DataFrame) -> pl.DataFrame:
            if not preprocess or df.height == 0:
                return df
            # select & clean
            keep = [c for c in wanted_cols if c in df.columns]
            out = df.select(keep)
            # drop null price
            if "price" in out.columns:
                out = out.drop_nulls("price")
            # enforce types
            cast_map = {}
            if "ts_recv" in out.columns:
                cast_map["ts_recv"] = pl.Int64
            if "price" in out.columns:
                cast_map["price"] = pl.Float64
            if "size" in out.columns:
                cast_map["size"] = pl.Float64
            if "order_id" in out.columns:
                cast_map["order_id"] = pl.Int64
            if "ts_in_delta" in out.columns:
                cast_map["ts_in_delta"] = pl.Int64
            if cast_map:
                out = out.with_columns([pl.col(k).cast(v) for k, v in cast_map.items()])
            # sort (mergesort is stable)
            if "ts_recv" in out.columns:
                out = out.sort("ts_recv")
            return out

        # File list
        files: list[Path]
        if path.is_file():
            files = [path]
        else:
            files = sorted(path.glob("*.parquet"), key=lambda f: f.stem)
            if not files:
                raise ValueError(f"No parquet files in {path}")

            if from_ or to:
                def ok(f: Path):
                    nm = f.stem
                    return (from_ is None or nm >= from_) and (to is None or nm <= to)
                files = [f for f in files if ok(f)]
                if not files:
                    raise ValueError(f"No parquet files match the provided window in {path}")
            elif not load_all:
                files = files[-1:]

        # Stream with PyArrow iter_batches
        for i, f in enumerate(files, 1):
            message = f"⚙️ Reading MBO ({i}/{len(files)}): {f.name}"
            print(message)
            if progress_cb:
                progress_cb(message)
            pf = pq.ParquetFile(f)
            row_accum = 0
            part_batches: list[pl.DataFrame] = []

            for rb in pf.iter_batches(batch_size=batch_size):
                # rb: pyarrow.RecordBatch -> polars
                df_pl = pl.from_arrow(pa.Table.from_batches([rb]))
                if preprocess:
                    df_pl = preprocess_pl(df_pl)
                part_batches.append(df_pl)
                row_accum += df_pl.height

                if row_accum >= batch_size:
                    batch = pl.concat(part_batches, how="vertical")
                    part_batches.clear(); row_accum = 0
                    yield batch
                    del batch
                    gc.collect()

            # tail from this file
            if part_batches:
                batch = pl.concat(part_batches, how="vertical")
                part_batches.clear(); row_accum = 0
                yield batch
                del batch
                gc.collect()
            
    def ewma_standardize(
        self,
        bars: pl.DataFrame,
        *,
        alpha_price: float = 0.01,
        alpha_flow: float = 0.05,
        alpha_state: float = 0.05,
        clear_state: bool = False,
    ) -> pl.DataFrame:
        """
        Stateful EWMA z-scoring with continuity (no leak).
        - Uses last N RAW bars (non-standardized) from prior batch as warmup.
        - Maintains running mean/var per column across batches.
        """
        if bars.height == 0:
            return bars

        # reset?
        if clear_state or (self._alpha_anchor is None):
            self.ewma_mu.clear()
            self.ewma_var.clear()
            self._alpha_anchor = alpha_price
            self._ewma_tail_raw = pl.DataFrame()

        # prepend last tail (RAW) for warm start
        if self._ewma_tail_raw.height > 0:
            print(f"🔹 Prepending {self._ewma_tail_raw.height:,} bars for EWMA continuity")
            bars = pl.concat([self._ewma_tail_raw, bars], how="vertical")
            self._ewma_tail_raw = pl.DataFrame()

        # column groups for CUSUM feature set
        price_cols = [c for c in (
            "price_open", "price_high", "price_low", "price_close",
            "vwap", "avg_bid", "avg_ask", "midprice", "weighted_spread"
        ) if c in bars.columns]

        flow_cols = [c for c in (
            "volume", "tick_all_action", "volume_all_action",
            "dollar_all_action", "n_ticks", "total_active_ids"
        ) if c in bars.columns]

        state_cols = [c for c in (
            "info_value", "info_threshold", "state_exp_T",
            "state_p_buy", "state_v_buy", "state_v_sell", "theta_signed",
            "daily_vol"
        ) if c in bars.columns]

        out = bars.clone()
        groups = (
            (price_cols, alpha_price),
            (flow_cols, alpha_flow),
            (state_cols, alpha_state),
        )
        for cols, alpha in groups:
            for c in cols:
                x = out[c].to_numpy().astype(np.float64)
                if x.size == 0:
                    continue
                finite_iter = (val for val in x if np.isfinite(val))
                first_val = next(finite_iter, 0.0)
                mu_prev = self.ewma_mu.get(c, float(first_val))
                var_prev = self.ewma_var.get(c, 0.0)
                x = np.nan_to_num(x, nan=mu_prev, posinf=mu_prev, neginf=mu_prev)
                z, mu_last, var_last = _ewma_z(x, mu_prev, var_prev, alpha)
                out = out.with_columns(pl.Series(f"{c}_z", z))
                self.ewma_mu[c] = float(mu_last)
                self.ewma_var[c] = float(var_last)

        # drop startup NaNs (if any) — Polars numeric z has no NaN from our function, keep as-is
        # save tail RAW (non-standardized)
        tail_len = min(self._ewma_tail_len, out.height)
        cols_raw = [c for c in out.columns if not c.endswith("_z")]
        self._ewma_tail_raw = out.select(cols_raw).tail(tail_len)

        gc.collect()
        return out

    def pca_weights(
        self,
        returns: np.ndarray,
        risk_dist: Optional[np.ndarray] = None,
        risk_target: float = 1.0,
    ) -> np.ndarray:
        """
        Compute PCA-based portfolio weights that match a desired variance split.

        Parameters
        ----------
        returns : array-like, shape (T, N)
            Matrix of asset return observations (rows = samples, cols = assets).
        risk_dist : array-like, optional, shape (N,)
            Target share of total variance per principal component (sums to 1).
            Defaults to concentrating risk on the lowest-variance component.
        risk_target : float, default 1.0
            Desired total portfolio variance σ².

        Returns
        -------
        np.ndarray, shape (N,)
            Portfolio weights in the original asset basis.
        """
        try:
            from sklearn.decomposition import PCA
        except ImportError as exc:  # pragma: no cover - dependency guard
            raise ImportError(
                "pca_weights requires scikit-learn (`pip install scikit-learn`)."
            ) from exc

        returns = np.asarray(returns, dtype=np.float64)
        if returns.ndim != 2 or returns.shape[0] < 2:
            raise ValueError("returns must be a 2D array with at least two samples.")

        if risk_target <= 0.0:
            raise ValueError("risk_target must be positive.")

        pca = PCA()
        pca.fit(returns)
        eigenvals = pca.explained_variance_
        eigenvecs = pca.components_.T  # columns align with eigenvalues

        if np.any(eigenvals <= 0.0):
            raise ValueError("Covariance must be positive-definite (no non-positive eigenvalues).")

        if risk_dist is None:
            risk_dist = np.zeros_like(eigenvals)
            risk_dist[-1] = 1.0
        else:
            risk_dist = np.asarray(risk_dist, dtype=np.float64)
            if risk_dist.shape != eigenvals.shape:
                raise ValueError("risk_dist must have length equal to number of assets/components.")

        if np.any(risk_dist < 0.0):
            raise ValueError("risk_dist must contain non-negative entries.")

        total_risk = risk_dist.sum()
        if not np.isclose(total_risk, 1.0):
            raise ValueError("risk_dist must sum to 1.")

        beta = np.sqrt(risk_target * risk_dist / eigenvals)
        weights = eigenvecs @ beta
        return weights.astype(np.float64)

    # -------------------------------------------------------------------------
    # Utilities (shared)
    # -------------------------------------------------------------------------
    @staticmethod
    def _encode_actions_sides(df: pd.DataFrame) -> pd.DataFrame:
        if df.empty:
            return df
        out = df
        if "action" in out.columns and not any(c.startswith("action_") for c in out.columns):
            out = pd.get_dummies(out, columns=["action"], dtype=np.int8)
        if "side" in out.columns and not any(c.startswith("side_") for c in out.columns):
            out = pd.get_dummies(out, columns=["side"], dtype=np.int8)
        return out.loc[:, ~out.columns.duplicated()]

    @staticmethod
    def _bar_summary(price_sl: np.ndarray, size_sl: np.ndarray, ts_sl: np.ndarray):
        if price_sl.size == 0:
            return None
        vol = float(np.nansum(size_sl))
        if vol <= 0:
            return None
        vwap = float(np.nansum(price_sl * size_sl) / max(vol, 1e-12))
        return {
            "ts_recv":      ts_sl[-1],
            "price_open":   float(price_sl[0]),
            "price_high":   float(np.nanmax(price_sl)),
            "price_low":    float(np.nanmin(price_sl)),
            "price_close":  float(price_sl[-1]),
            "vwap":         vwap,
            "volume":       vol,
        }

    @staticmethod
    def _all_action_window_features(ts_all, price_all, size_all, t0, t1) -> dict:
        mask = (ts_all >= t0) & (ts_all <= t1)
        if not np.any(mask):
            return {"tick_all_action": 0, "volume_all_action": 0.0, "dollar_all_action": 0.0}
        vol = float(size_all[mask].sum())
        dol = float((price_all[mask] * size_all[mask]).sum())
        return {
            "tick_all_action":  int(mask.sum()),
            "volume_all_action": vol,
            "dollar_all_action": dol,
        }
    
    def _split_exec_vs_all(self, df):
        # If pandas dummies produced action_F, use it
        if "action_F" in df.columns:
            return df[df["action_F"] == 1].copy(), df
        
        # Otherwise fallback to literal 'F' codes
        if "action" in df.columns:
            fills = df[df["action"] == "F"].copy()
            return fills, df
        
        raise ValueError("No fills found: missing both action_F and raw action=='F'.")

    
    @staticmethod
    def _side_price_features(df_all: pd.DataFrame, t0, t1) -> dict:
        if "side_A" not in df_all.columns or "side_B" not in df_all.columns:
            return {
                "avg_bid": np.nan,
                "avg_ask": np.nan,
                "midprice": np.nan,
                "weighted_spread": np.nan,
            }

        ts = df_all["ts_recv"].to_numpy(np.int64)
        price = df_all["price"].to_numpy(np.float64)
        size = df_all["size"].to_numpy(np.float64) if "size" in df_all.columns else None
        side_A = df_all["side_A"].to_numpy(np.int8)
        side_B = df_all["side_B"].to_numpy(np.int8)

        mask = (ts >= t0) & (ts <= t1)
        if not np.any(mask):
            return {
                "avg_bid": np.nan,
                "avg_ask": np.nan,
                "midprice": np.nan,
                "weighted_spread": np.nan,
            }

        # slice window
        p = price[mask]
        A = side_A[mask] == 1
        B = side_B[mask] == 1
        if size is not None:
            v = size[mask]
        else:
            v = None

        # weighted bid/ask
        def wavg(prices, weights):
            w = weights.sum()
            if w <= 0:
                return np.nan
            return float((prices * weights).sum() / max(w, 1e-12))

        if v is not None:
            avg_ask = wavg(p[A], v[A]) if np.any(A) else np.nan
            avg_bid = wavg(p[B], v[B]) if np.any(B) else np.nan
        else:
            avg_ask = float(p[A].mean()) if np.any(A) else np.nan
            avg_bid = float(p[B].mean()) if np.any(B) else np.nan

        if not (np.isfinite(avg_ask) and np.isfinite(avg_bid)):
            return {
                "avg_bid": np.nan,
                "avg_ask": np.nan,
                "midprice": np.nan,
                "weighted_spread": np.nan,
            }

        mid = 0.5 * (avg_bid + avg_ask)
        w_spread = avg_ask - avg_bid

        return {
            "avg_bid": avg_bid,
            "avg_ask": avg_ask,
            "midprice": mid,
            "weighted_spread": w_spread,
        }

    def _reset_info_state(self) -> None:
        self._state = None
        self._prev_bt = 1
        self._last_price = None
        self._active_order_sum = 0.0
        self._active_order_count = 0
        # also reset info-specific buffers
        self._info_leftover = pd.DataFrame()
        self._info_last_ts = None


    def _merge_leftover(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Merge leftover rows from the previous batch (tick bars / volume bars).
        Unlike information bars, this uses the `self.leftover` buffer.

        Behavior:
        ---------
        • If leftover exists, prepend it to the new batch.
        • Then clear leftover.
        • Always returns a single clean DataFrame.
        """
        if not isinstance(df, pd.DataFrame):
            return df

        if hasattr(self, "leftover") and isinstance(self.leftover, pd.DataFrame):
            if not self.leftover.empty:
                df = pd.concat([self.leftover, df], ignore_index=True, sort=False)

        # Clear buffer after merging
        self.leftover = pd.DataFrame()

        return df

    def _merge_info_leftover(self, df: pd.DataFrame) -> pd.DataFrame:
        df_in = df if df is not None else pd.DataFrame()

        if df_in.empty or "ts_recv" not in df_in.columns:
            return df_in

        # ---- gap check: reset state if we jumped too far in time ----
        ts_min_new = int(df_in["ts_recv"].iloc[0])
        if (
            self._info_last_ts is not None
            and ts_min_new - self._info_last_ts > self._info_reset_gap_ns
        ):
            # hard reset of info state + buffers
            self._reset_info_state()
            # after reset, old leftover is irrelevant
            self._info_leftover = pd.DataFrame(columns=df_in.columns)

        # ---- merge any leftover rows from previous batch ----
        if not getattr(self, "_info_leftover", pd.DataFrame()).empty:
            df_in = pd.concat([self._info_leftover, df_in],
                            ignore_index=True, sort=False)

        # ---- sort by time and update last-timestamp tracker ----
        df_in = df_in.sort_values("ts_recv").reset_index(drop=True)
        self._info_last_ts = int(df_in["ts_recv"].iloc[-1])

        # clear leftover; new leftovers will be stashed by _stash_info_leftover
        self._info_leftover = pd.DataFrame(columns=df_in.columns)
        return df_in



    def _stash_info_leftover(self, df_raw: pd.DataFrame, ts_cut: Optional[int]) -> None:
        if df_raw is None or df_raw.empty:
            self._info_leftover = pd.DataFrame()
            return
        if ts_cut is None or "ts_recv" not in df_raw.columns:
            self._info_leftover = df_raw.copy()
            return
        mask = df_raw["ts_recv"] >= ts_cut
        self._info_leftover = df_raw.loc[mask].reset_index(drop=True)

    @staticmethod
    def _apply_outlier_filter(df: pd.DataFrame) -> pd.DataFrame:
        if df is None or df.empty:
            return pd.DataFrame(columns=df.columns if df is not None else None)
        cols = [c for c in ("price", "size") if c in df.columns]
        if cols:
            df = df.dropna(subset=cols)
        if "size" in df.columns:
            df = df[df["size"] > 0]
        if "price" in df.columns:
            df = df[df["price"] > 0]
        return df.reset_index(drop=True)

    def _tick_rule(self, prices: np.ndarray) -> np.ndarray:
        if prices is None or prices.size == 0:
            return np.empty(0, dtype=np.int8)

        out = np.empty(prices.size, dtype=np.int8)
        prev_bt = getattr(self, "_prev_bt", 1)
        last_px = self._last_price

        for i, px in enumerate(prices):
            ref = last_px if (i == 0 and last_px is not None) else prices[i - 1] if i > 0 else px
            delta = px - ref
            if delta > 0:
                curr = 1
            elif delta < 0:
                curr = -1
            else:
                curr = prev_bt
            out[i] = curr
            prev_bt = curr
            last_px = px

        self._prev_bt = prev_bt
        self._last_price = float(last_px)
        return out

    def _current_state_defaults(
        self,
        bar_hint: int,
        *,
        min_bar_size: Optional[int] = None,
    ) -> tuple[float, float, float, float, float]:
        """
        Return (E[T], p_buy, mu_b, v_buy, v_sell) with sane fallbacks when state is empty.
        """
        min_size = max(1, int(min_bar_size) if min_bar_size is not None else self.min_bar_size)
        if self._state is None:
            exp_T = max(min_size, bar_hint)
            return float(exp_T), 0.5, 0.0, 1.0, 1.0

        exp_T = max(min_size, float(self._state.exp_T))
        p_buy = float(np.clip(self._state.p_buy, 1e-4, 1 - 1e-4))
        mu_b = float(self._state.mu_b)
        v_buy = float(max(self._state.v_buy, 1e-6))
        v_sell = float(max(self._state.v_sell, 1e-6))
        return exp_T, p_buy, mu_b, v_buy, v_sell

    def _update_state_from_bar(
        self,
        bt_slice: np.ndarray,
        v_slice: np.ndarray,
        *,
        alpha: Optional[float] = None,
    ) -> None:
        if bt_slice.size == 0:
            return

        alpha = float(np.clip(alpha, 1e-4, 1.0)) if alpha is not None else self.info_alpha
        alpha_compl = 1.0 - alpha
        bar_len = float(bt_slice.size)
        mu_b = float(np.mean(bt_slice))
        buys = bt_slice == 1
        sells = bt_slice == -1
        buy_count = float(buys.sum())
        p_buy_bar = float(np.clip(buy_count / bar_len if bar_len > 0 else 0.5, 1e-3, 1 - 1e-3))

        # Side-conditional dollar volumes (Lopez de Prado)
        buy_vols = v_slice[buys]
        sell_vols = v_slice[sells]
        prev_v_buy = self._state.v_buy if self._state is not None else 1.0
        prev_v_sell = self._state.v_sell if self._state is not None else 1.0
        buy_vol = float(np.mean(buy_vols)) if buy_vols.size > 0 else prev_v_buy
        sell_vol = float(np.mean(sell_vols)) if sell_vols.size > 0 else prev_v_sell

        if self._state is None:
            self._state = _EWMState(
                exp_T=bar_len,
                mu_b=mu_b,
                p_buy=p_buy_bar if np.isfinite(p_buy_bar) else 0.5,
                v_buy=buy_vol if np.isfinite(buy_vol) else prev_v_buy,
                v_sell=sell_vol if np.isfinite(sell_vol) else prev_v_sell,
            )
            return

        # Exact AFML-style EWMA updates (side-conditional)
        self._state.exp_T = alpha_compl * self._state.exp_T + alpha * bar_len
        self._state.mu_b = alpha_compl * self._state.mu_b + alpha * mu_b
        self._state.p_buy = alpha_compl * self._state.p_buy + alpha * p_buy_bar
        if np.isfinite(buy_vol):
            self._state.v_buy = alpha_compl * self._state.v_buy + alpha * buy_vol
        if np.isfinite(sell_vol):
            self._state.v_sell = alpha_compl * self._state.v_sell + alpha * sell_vol

    def _mark_active_orders(self, sizes: np.ndarray) -> np.ndarray:
        """
        Flag fills whose size is at or above the historical average (no future leak).
        """
        flags = np.zeros_like(sizes, dtype=bool)
        for i, sz in enumerate(sizes):
            avg = self._active_order_sum / self._active_order_count if self._active_order_count > 0 else np.nan
            if self._active_order_count > 0 and sz >= avg:
                flags[i] = True
            self._active_order_sum += float(sz)
            self._active_order_count += 1
        return flags

    # ---------------------- symmetric CUSUM on info bars ----------------------
    # =========================================================================
    # Labeling helpers (volatility, barriers, triple barrier)
    # =========================================================================
    @staticmethod
    def get_daily_vol(close: pd.Series, span: int = 100) -> pd.Series:
        """
        Estimate daily volatility as an EWMA standard deviation of daily log returns.
        Falls back to bar-to-bar EWMA std when index is not datetime-like.
        """
        if close.empty:
            return pd.Series(dtype=float)
        close = close.astype(float).dropna()
        if close.empty:
            return pd.Series(dtype=float)
        idx = close.index
        if isinstance(idx, pd.DatetimeIndex):
            prev_idx = idx.searchsorted(idx - pd.Timedelta(days=1))
            prev_idx = prev_idx[prev_idx > 0]
            if prev_idx.size == 0:
                return close.pct_change().ewm(span=span).std().reindex(idx)
            prev_index = pd.Series(idx[prev_idx - 1], index=idx[idx.shape[0] - prev_idx.shape[0]:])
            daily_ret = close.loc[prev_index.index].to_numpy() / close.loc[prev_index.values].to_numpy() - 1.0
            daily_ret = pd.Series(daily_ret, index=prev_index.index)
            return daily_ret.ewm(span=span).std().reindex(idx, method="bfill")
        # fallback to bar-to-bar EWMA std
        return close.pct_change().ewm(span=span).std()

    @staticmethod
    def _get_vertical_barrier(
        close: pd.Series,
        t_events: pd.Index,
        *,
        num_days: Optional[float] = None,
        num_bars: Optional[int] = None,
    ) -> pd.Series:
        """
        Derive vertical barrier timestamps per event either by days or by bar count.
        """
        if t_events.empty:
            return pd.Series(pd.NaT, index=t_events)
        close_idx = close.index
        if isinstance(close_idx, pd.DatetimeIndex) and num_days is not None:
            barrier_times = t_events + pd.Timedelta(days=num_days)
            pos = close_idx.searchsorted(barrier_times)
            pos = pos[pos < close_idx.shape[0]]
            return pd.Series(close_idx[pos], index=t_events[: pos.shape[0]])
        if num_bars is not None:
            # convert to positional lookup
            loc = close_idx.get_indexer(t_events)
            loc = loc[loc >= 0]
            t_events = t_events[: loc.shape[0]]
            tgt_pos = loc + num_bars
            tgt_pos = tgt_pos[tgt_pos < close_idx.shape[0]]
            return pd.Series(close_idx[tgt_pos], index=t_events[: tgt_pos.shape[0]])
        return pd.Series(pd.NaT, index=t_events)

    @staticmethod
    def _apply_pt_sl_on_t1(close: pd.Series, events: pd.DataFrame, pt_sl: list[float]) -> pd.DataFrame:
        """
        Apply profit-taking and stop-loss barriers to each event path until t1.
        """
        out = events[["t1"]].copy()
        pt = pt_sl[0] * events["trgt"] if len(pt_sl) > 0 and pt_sl[0] > 0 else pd.Series(np.nan, index=events.index)
        sl = -pt_sl[1] * events["trgt"] if len(pt_sl) > 1 and pt_sl[1] > 0 else pd.Series(np.nan, index=events.index)
        for loc, t1 in events["t1"].fillna(close.index[-1]).items():
            if loc not in close.index:
                continue
            path = close.loc[loc:t1]
            ret = (path / close.loc[loc] - 1.0) * events.at[loc, "side"]
            if pt_sl[0] > 0:
                hit_pt = ret[ret > pt.loc[loc]].index.min()
                out.at[loc, "pt"] = hit_pt
            if pt_sl[1] > 0:
                hit_sl = ret[ret < sl.loc[loc]].index.min()
                out.at[loc, "sl"] = hit_sl
        return out

    def _get_events(
        self,
        close: pd.Series,
        t_events: pd.Index,
        trgt: pd.Series,
        *,
        pt_sl: tuple[float, float] = (1.0, 1.0),
        min_ret: float = 0.0,
        t1: Optional[pd.Series] = None,
        side: Optional[pd.Series] = None,
    ) -> pd.DataFrame:
        """
        Build events DataFrame using triple-barrier configuration.
        """
        if t_events.empty:
            return pd.DataFrame(columns=["t1", "trgt"])
        trgt = trgt.reindex(t_events).dropna()
        trgt = trgt[trgt > min_ret]
        if trgt.empty:
            return pd.DataFrame(columns=["t1", "trgt"])
        if t1 is None:
            t1 = pd.Series(pd.NaT, index=t_events)
        t1 = t1.reindex(trgt.index)
        if side is None:
            side_ = pd.Series(1.0, index=trgt.index)
            pt_sl_vec = [pt_sl[0], pt_sl[0]]
        else:
            side_ = side.reindex(trgt.index).dropna()
            trgt = trgt.reindex(side_.index).dropna()
            t1 = t1.reindex(trgt.index)
            pt_sl_vec = [pt_sl[0], pt_sl[1]]
        events = pd.concat({"t1": t1, "trgt": trgt, "side": side_}, axis=1).dropna(subset=["trgt"])
        if events.empty:
            return events
        first_touch = self._apply_pt_sl_on_t1(close, events, pt_sl_vec)
        touches = first_touch.reindex(columns=["t1", "pt", "sl"])

        def _earliest_label(row: pd.Series) -> Optional[str]:
            valid = row.dropna()
            if valid.empty:
                return None
            # idxmin works on datetime/float equally
            return valid.idxmin()

        events["t1"] = touches.min(axis=1)
        events["barrier_type"] = touches.apply(_earliest_label, axis=1)
        if side is None:
            events = events.drop(columns="side")
        return events

    @staticmethod
    def _get_bins(
        events: pd.DataFrame,
        close: pd.Series,
        *,
        zero_tol: float = 0.0,
    ) -> pd.DataFrame:
        """
        Compute realized return and label (bin) for each event.
        """
        events_ = events.dropna(subset=["t1"]).copy()
        if events_.empty:
            return pd.DataFrame(columns=["ret", "bin"])
        px = events_.index.union(events_["t1"]).unique()
        px = close.reindex(px, method="bfill")
        out = pd.DataFrame(index=events_.index)
        ret = px.loc[events_["t1"]].values / px.loc[events_.index].values - 1.0
        if zero_tol > 0:
            ret = np.where(np.abs(ret) < zero_tol, 0.0, ret)
        out["ret"] = ret
        if "side" in events_.columns:
            out["ret"] *= events_["side"]
            if zero_tol > 0:
                out["ret"] = out["ret"].where(out["ret"].abs() >= zero_tol, 0.0)
            out["bin"] = (out["ret"] > 0).astype(int)
        else:
            out["bin"] = np.sign(out["ret"])
        if "barrier_type" in events_.columns:
            vert_mask = events_["barrier_type"] == "t1"
            out.loc[vert_mask, "bin"] = 0
            out["barrier_type"] = events_["barrier_type"]
        return out

    def symmetric_cusum_bars(
        self,
        df: pd.DataFrame,
        *,
        use_close: bool = True,
        threshold: float = 1.0,
        vol_span: int = 100,
    ) -> pd.DataFrame:
        """
        Build symmetric CUSUM event bars from dollar imbalance bars.

        Parameters
        ----------
        df : pd.DataFrame
            Output from `dollar_imbalance_bars` (or compatible schema).
        use_close : bool, default True
            If True, use `price_close` for the run signal; otherwise use `midprice`
            (falls back to `price_close` if midprice is missing).
        threshold : float, default 1.0
            Multiplier applied to the EWMA volatility to set the CUSUM threshold.
        vol_span : int, default 100
            Span used for the EWMA volatility estimate on log returns.
        """
        if df is None or df.empty:
            return pd.DataFrame()

        work = df.copy()
        if "ts_recv" not in work.columns:
            raise ValueError("Input DataFrame must include ts_recv column.")
        work = work.sort_values("ts_recv").reset_index(drop=True)
        work = work.drop(columns=["info_type"], errors="ignore")

        target_col = "price_close" if use_close else "midprice"
        if target_col not in work.columns:
            alt = "midprice" if target_col == "price_close" else "price_close"
            if alt not in work.columns:
                raise ValueError("Neither price_close nor midprice present for CUSUM signal.")
            target_col = alt

        prices = (
            work[target_col]
            .astype(float)
            .replace([np.inf, -np.inf], np.nan)
            .ffill()
            .bfill()
        )
        if prices.isna().all():
            raise ValueError("CUSUM signal contains only NaNs after cleaning.")

        log_price = np.log(prices.clip(lower=1e-12))
        diffs = log_price.diff().fillna(0.0)
        vol_series = diffs.ewm(span=max(2, vol_span)).std().bfill().ffill()
        if vol_series.isna().all():
            vol_series = pd.Series(np.full(len(work), 1e-4), index=work.index)
        min_vol = float(np.nanmin(vol_series.replace(0.0, np.nan)))
        if not np.isfinite(min_vol):
            min_vol = 1e-6
        vol_series = vol_series.fillna(min_vol).replace(0.0, min_vol)
        work["daily_vol"] = vol_series.to_numpy(np.float64)
        diffs_np = diffs.to_numpy(np.float64)

        s_pos = 0.0
        s_neg = 0.0
        event_idx: list[int] = []
        for i in range(1, len(work)):
            change = diffs_np[i]
            dyn_thresh = max(work["daily_vol"].iloc[i], min_vol) * threshold
            s_pos = max(0.0, s_pos + change)
            s_neg = min(0.0, s_neg + change)
            if s_pos > dyn_thresh:
                s_pos = 0.0
                s_neg = 0.0
                event_idx.append(i)
            elif s_neg < -dyn_thresh:
                s_pos = 0.0
                s_neg = 0.0
                event_idx.append(i)

        if not event_idx:
            return pd.DataFrame()

        def _segment_bar(seg: pd.DataFrame) -> Optional[dict]:
            if seg.empty:
                return None
            out: dict[str, float | int | np.number | np.nan] = {}
            out["ts_recv"] = int(seg["ts_recv"].iloc[-1])
            # price-based aggregates
            if "price_open" in seg.columns:
                out["price_open"] = float(seg["price_open"].iloc[0])
            if "price_close" in seg.columns:
                out["price_close"] = float(seg["price_close"].iloc[-1])
            if "price_high" in seg.columns:
                out["price_high"] = float(np.nanmax(seg["price_high"]))
            if "price_low" in seg.columns:
                out["price_low"] = float(np.nanmin(seg["price_low"]))

            volumes = seg.get("volume", pd.Series(dtype=float)).fillna(0.0).to_numpy(np.float64) if "volume" in seg else None
            vol_total = float(np.nansum(volumes)) if volumes is not None else 0.0
            if "vwap" in seg.columns:
                vwap_vals = seg["vwap"].to_numpy(np.float64)
                if volumes is not None and vol_total > 0:
                    out["vwap"] = float(np.nansum(vwap_vals * volumes) / max(vol_total, 1e-12))
                else:
                    out["vwap"] = float(seg["vwap"].iloc[-1])

            if "volume" in seg.columns:
                out["volume"] = float(seg["volume"].sum())

            def _sum_int(col: str) -> Optional[int]:
                if col in seg.columns:
                    return int(seg[col].sum())
                return None

            def _sum_float(col: str) -> Optional[float]:
                if col in seg.columns:
                    return float(seg[col].sum())
                return None

            for col in ("tick_all_action", "total_active_ids"):
                val = _sum_int(col)
                if val is not None:
                    out[col] = val
            for col in ("volume_all_action", "dollar_all_action", "n_ticks"):
                val = _sum_float(col)
                if val is not None:
                    out[col] = val

            def _weighted(col: str) -> Optional[float]:
                if col not in seg.columns:
                    return None
                vals = seg[col].to_numpy(np.float64)
                if volumes is not None and vol_total > 0:
                    return float(np.nansum(vals * volumes) / max(vol_total, 1e-12))
                clean = seg[col].dropna()
                if clean.empty:
                    return None
                return float(clean.mean())

            for col in ("avg_bid", "avg_ask", "midprice", "weighted_spread"):
                val = _weighted(col)
                if val is not None:
                    out[col] = val

            trailing_cols = [
                "info_value",
                "info_threshold",
                "daily_vol",
                "dominant_side",
                "state_exp_T",
                "state_p_buy",
                "state_v_buy",
                "state_v_sell",
                "theta_signed",
            ]
            for col in trailing_cols:
                if col in seg.columns:
                    val = seg[col].iloc[-1]
                    out[col] = int(val) if col == "dominant_side" else float(val)

            return out

        bars: list[dict] = []
        start = 0
        for idx in event_idx:
            seg = work.iloc[start : idx + 1]
            bar = _segment_bar(seg)
            if bar:
                bars.append(bar)
            start = idx + 1

        if "ts_recv" in work.columns and not work.empty:
            self._info_last_ts = int(work["ts_recv"].iloc[-1])

        return pd.DataFrame(bars).reset_index(drop=True) if bars else pd.DataFrame()

    def triple_barrier_labels(
        self,
        cusum_df: pd.DataFrame,
        *,
        price_col: str = "price_close",
        target_col: str = "daily_vol",
        pt_mult: float = 1.0,
        sl_mult: float = 1.0,
        min_ret: float = 0.0,
        num_days: Optional[float] = None,
        num_bars: Optional[int] = None,
        side_col: Optional[str] = None,
        ret_zero_tol: float = 0.0,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """
        Apply the triple-barrier method to CUSUM bars and return (events, labels).

        Parameters
        ----------
        ret_zero_tol : float, default 0.0
            Absolute tolerance used to clamp realized returns near zero before
            binning (helps reduce noise for high-frequency setups).
        """
        if cusum_df is None or cusum_df.empty:
            raise ValueError("CUSUM DataFrame is empty.")
        if price_col not in cusum_df.columns:
            raise ValueError(f"{price_col} column not found.")
        idx = cusum_df.index
        if isinstance(idx, pd.RangeIndex) or not isinstance(idx, pd.DatetimeIndex):
            if "ts_recv" in cusum_df.columns:
                raw_ts = cusum_df["ts_recv"]
                if np.issubdtype(raw_ts.dtype, np.integer):
                    idx = pd.to_datetime(raw_ts, unit="ns")
                else:
                    idx = pd.to_datetime(raw_ts, errors="coerce")
            else:
                idx = pd.RangeIndex(len(cusum_df))
        close = pd.Series(cusum_df[price_col].to_numpy(np.float64), index=idx).dropna()
        if close.empty:
            raise ValueError("Close series empty after dropping NaNs.")
        t_events = close.index
        if target_col not in cusum_df.columns:
            raise ValueError(f"{target_col} column not found for targets.")
        trgt = (
            pd.Series(cusum_df[target_col].abs().to_numpy(np.float64), index=idx)
            .reindex(t_events)
            .ffill()
        )
        if trgt.isna().all():
            raise ValueError("Target series is NaN.")
        if num_days is None and num_bars is None:
            t1 = pd.Series(pd.NaT, index=t_events)
        else:
            t1 = self._get_vertical_barrier(close, t_events, num_days=num_days, num_bars=num_bars)
        side_series = cusum_df[side_col].reindex(idx) if side_col and side_col in cusum_df.columns else None
        events = self._get_events(
            close,
            t_events,
            trgt,
            pt_sl=(pt_mult, sl_mult),
            min_ret=min_ret,
            t1=t1,
            side=side_series,
        )
        labels = self._get_bins(events, close, zero_tol=max(0.0, float(ret_zero_tol)))
        return events, labels

    # ---------------------- dollar bars (fixed threshold by default) ----------------------
    def dollar_bars(
        self,
        df: pl.DataFrame,
        *,
        dollar_threshold: float = 500_000.0,
        adaptive: bool = False,
        min_threshold: float = 50_000.0,
        max_threshold: float = 10_000_000.0,
    ) -> pl.DataFrame:
        """
        High-speed, stateful dollar-bar builder with RAW carry and zero schema drift.

        - Carry is RAW (unencoded). We merge it BEFORE processing the new batch.
        - No one-hot. We just use action == 'F' and side in {'A','B'}.
        - Leftover is captured via a timestamp tail (t_tail) to preserve all rows needed.
        """
        if df.height == 0:
            return pl.DataFrame()

        # 1) Merge RAW carry before processing
        if self._raw_carry.height > 0:
            print(f"🔸 Prepending {self._raw_carry.height:,} leftover RAW rows from previous batch")
            df = pl.concat([self._raw_carry, df], how="vertical")
            self._raw_carry = pl.DataFrame()  # cleared

        # 2) Split fills (action == 'F')
        if "action" not in df.columns:
            raise ValueError("Column `action` missing in MBO batch.")
        if "price" not in df.columns or "size" not in df.columns or "ts_recv" not in df.columns:
            raise ValueError("Columns `price`, `size`, `ts_recv` required.")

        df_fills = df.filter(pl.col("action") == "F")
        if df_fills.height == 0:
            print("⚠️ No executed fills in this batch — carrying RAW forward.")
            self._raw_carry = df
            return pl.DataFrame()

        price_f = df_fills["price"].to_numpy().astype(np.float64)
        size_f  = df_fills["size"].to_numpy().astype(np.float64)
        ts_f    = df_fills["ts_recv"].to_numpy().astype(np.int64)
        if "order_id" in df_fills.columns:
            order_f = df_fills["order_id"].to_numpy().astype(np.int64)
        else:
            order_f = np.arange(df_fills.height, dtype=np.int64)
        active_flags = self._mark_active_orders(size_f)

        notional = price_f * size_f
        cum = np.cumsum(notional)

        if adaptive:
            mean_notional = float(np.nanmean(notional)) if notional.size else 100.0
            if not np.isfinite(mean_notional) or mean_notional <= 0:
                mean_notional = 100.0
            dollar_threshold = float(np.clip(mean_notional * 1500, min_threshold, max_threshold))

        if cum[-1] < dollar_threshold:
            print(f"ℹ️ Carrying all {df_fills.height:,} RAW rows forward (below threshold).")
            self._raw_carry = df
            return pl.DataFrame()

        starts, ends = _compute_bar_indices(cum, dollar_threshold)
        if len(ends) == 0:
            print("⚠️ Threshold not reached — carrying RAW forward.")
            self._raw_carry = df
            return pl.DataFrame()

        # Arrays for 'all actions' window features
        ts_all    = df["ts_recv"].to_numpy().astype(np.int64)
        price_all = df["price"].to_numpy().astype(np.float64)
        size_all  = df["size"].to_numpy().astype(np.float64)


        # Optional side features need 'side' column. Convert once to boolean masks to
        # avoid allocating huge Python object arrays when batches are large.
        has_side = "side" in df.columns
        if has_side:
            side_is_ask = (df["side"] == "A").to_numpy()
            side_is_bid = (df["side"] == "B").to_numpy()
        else:
            side_is_ask = side_is_bid = None

        # Build bars
        bars = []
        for s, e in zip(starts, ends):
            s_i = int(s); e_i = int(e)
            sl = slice(s_i, e_i)

            # summary (OHLCV+VWAP) from fills
            vol = float(np.nansum(size_f[sl]))
            if vol <= 0:
                continue
            o = float(price_f[s_i])
            h = float(np.nanmax(price_f[sl]))
            l = float(np.nanmin(price_f[sl]))
            c = float(price_f[e_i - 1])
            vwap = float(np.nansum(price_f[sl] * size_f[sl]) / max(vol, 1e-12))
            t0, t1 = ts_f[s_i], ts_f[e_i - 1]

            # aggregate all-action features in [t0, t1]
            m = (ts_all >= t0) & (ts_all <= t1)
            ticks_all = int(np.count_nonzero(m))
            vol_all = float(size_all[m].sum()) if ticks_all > 0 else 0.0
            dol_all = float((price_all[m] * size_all[m]).sum()) if ticks_all > 0 else 0.0

            # side-based averages (optional)
            avg_bid = avg_ask = mid = w_spread = np.nan
            if has_side and ticks_all > 0:
                ask_mask = m & side_is_ask
                bid_mask = m & side_is_bid
                if ask_mask.any():
                    ask_sizes = size_all[ask_mask]
                    ask_vol = float(np.nansum(ask_sizes))
                    if ask_vol > 0:
                        avg_ask = float(
                            np.nansum(price_all[ask_mask] * ask_sizes) / max(ask_vol, 1e-12)
                        )
                if bid_mask.any():
                    bid_sizes = size_all[bid_mask]
                    bid_vol = float(np.nansum(bid_sizes))
                    if bid_vol > 0:
                        avg_bid = float(
                            np.nansum(price_all[bid_mask] * bid_sizes) / max(bid_vol, 1e-12)
                        )
                if np.isfinite(avg_ask) and np.isfinite(avg_bid):
                    mid = 0.5 * (avg_bid + avg_ask)
                    w_spread = avg_ask - avg_bid

            active_ids = np.unique(order_f[sl][active_flags[sl]])
            bars.append({
                "ts_recv": t1,
                "price_open": o,
                "price_high": h,
                "price_low":  l,
                "price_close": c,
                "vwap": vwap,
                "volume": vol,
                "tick_all_action": ticks_all,
                "volume_all_action": vol_all,
                "dollar_all_action": dol_all,
                "avg_bid": avg_bid,
                "avg_ask": avg_ask,
                "midprice": mid,
                "weighted_spread": w_spread,
                "total_active_ids": int(active_ids.size),
            })

        # Save unfinished tail by timestamp (safe and fast)
        last_end = int(ends[-1])
        if last_end < df_fills.height:
            t_tail = int(ts_f[last_end])  # ts of the first *unclosed* fill
            leftover_raw = df.filter(pl.col("ts_recv") >= t_tail)
            if leftover_raw.height > 0:
                print(f"ℹ️ Carrying {leftover_raw.height:,} leftover RAW rows to next batch")
                self._raw_carry = leftover_raw
            else:
                self._raw_carry = pl.DataFrame()
        else:
            self._raw_carry = pl.DataFrame()

        out = pl.DataFrame(bars)
        if out.height == 0:
            print("⚠️ No completed bars formed in this batch.")
        else:
            print(f"✅ Created {out.height:,} dollar bars.")
        gc.collect()
        return out


    # =========================================================================
    # Regular bars
    # =========================================================================
    def tick_bars(self, df: pd.DataFrame, *, ticks_per_bar: int = 1000) -> pd.DataFrame:
        """
        Tick bars built from executed fills (action_F == 1).
        Adds *_all_action features over the same time window:
        - tick_all_action, volume_all_action, dollar_all_action
        """
        df = self._merge_leftover(df)
        df = self._encode_actions_sides(df)
        df = self._apply_outlier_filter(df)

        df_fills, df_all = self._split_exec_vs_all(df)
        if df_fills.empty:
            self.leftover = df  # stash entire batch; no fills yet
            return pd.DataFrame()

        n = len(df_fills)
        cut_idx = np.arange(ticks_per_bar, n + 1, ticks_per_bar) - 1
        full_groups = cut_idx[cut_idx < n]
        if full_groups.size == 0:
            self.leftover = df_fills
            return pd.DataFrame()

        ends = full_groups + 1
        starts = np.concatenate(([0], ends[:-1]))

        price_f = df_fills["price"].to_numpy(float)
        size_f  = df_fills["size"].to_numpy(float)
        ts_f    = df_fills["ts_recv"].to_numpy()

        ts_all    = df_all["ts_recv"].to_numpy()
        price_all = df_all["price"].to_numpy(float)
        size_all  = df_all["size"].to_numpy(float)

        bars = []
        for s, e in zip(starts, ends):
            sl = slice(s, e)
            bar = self._bar_summary(price_f[sl], size_f[sl], ts_f[sl])
            if bar is None:
                continue
            t0, t1 = ts_f[s], ts_f[e - 1]
            bar.update(self._all_action_window_features(ts_all, price_all, size_all, t0, t1))
            bars.append(bar)

        last_end = int(ends[-1])
        if last_end < len(df_fills):
            self.leftover = df_fills.iloc[last_end:].copy()

        return pd.DataFrame(bars).reset_index(drop=True) if bars else pd.DataFrame()

    def volume_bars(self, df: pd.DataFrame, *, vol_threshold: float = 50_000.0) -> pd.DataFrame:
        """
        Volume bars based on executed fills (action_F == 1).
        Adds *_all_action features over the same time window.
        """
        df = self._merge_leftover(df)
        df = self._encode_actions_sides(df)
        df = self._apply_outlier_filter(df)

        df_fills, df_all = self._split_exec_vs_all(df)
        if df_fills.empty:
            self.leftover = df
            return pd.DataFrame()

        price_f = df_fills["price"].to_numpy(float)
        size_f  = df_fills["size"].to_numpy(float)
        ts_f    = df_fills["ts_recv"].to_numpy()

        cum = np.cumsum(size_f)
        if cum[-1] < vol_threshold:
            self.leftover = df_fills
            return pd.DataFrame()

        cuts  = np.searchsorted(cum, np.arange(vol_threshold, cum[-1] + 1e-12, vol_threshold))
        ends  = (cuts + 1).astype(int)
        starts = np.concatenate(([0], ends[:-1]))

        ts_all    = df_all["ts_recv"].to_numpy()
        price_all = df_all["price"].to_numpy(float)
        size_all  = df_all["size"].to_numpy(float)

        bars = []
        for s, e in zip(starts, ends):
            sl = slice(s, e)
            bar = self._bar_summary(price_f[sl], size_f[sl], ts_f[sl])
            if bar is None:
                continue
            t0, t1 = ts_f[s], ts_f[e - 1]
            bar.update(self._all_action_window_features(ts_all, price_all, size_all, t0, t1))
            bars.append(bar)

        last_end = int(ends[-1])
        if last_end < len(df_fills):
            self.leftover = df_fills.iloc[last_end:].copy()

        return pd.DataFrame(bars).reset_index(drop=True) if bars else pd.DataFrame()
    
    def dollar_imbalance_bars(
        self,
        df: pd.DataFrame,
        *,
        min_bar_size: Optional[int] = None,
        threshold_scale: Optional[float] = None,
        info_alpha: Optional[float] = None,
    ) -> pd.DataFrame:
        """
        Dollar Imbalance Bars (DIB)
        ------------------------------------------------------------
        High-speed, stateful AFML-style information bars based on 
        signed dollar flow with adaptive EWMA state.
        """

        # ----------------- 1) MERGE + FILTER RAW -----------------
        df_raw = self._merge_info_leftover(df)
        if df_raw.empty:
            return pd.DataFrame()

        df_raw = self._apply_outlier_filter(df_raw)
        if df_raw.empty:
            self._stash_info_leftover(df_raw, None)
            return pd.DataFrame()

        # ----------------- 2) ENCODING ---------------------------
        df_proc = self._encode_actions_sides(df_raw.copy())
        df_fills, df_all_proc = self._split_exec_vs_all(df_proc)
        if df_fills.empty:
            self._stash_info_leftover(df_raw, None)
            return pd.DataFrame()

        # ----------------- 3) EXTRACT ARRAYS ---------------------
        price = df_fills["price"].to_numpy(float)
        size  = df_fills["size"].to_numpy(float)
        ts    = df_fills["ts_recv"].to_numpy(np.int64)
        n     = len(df_fills)

        order_ids = (
            df_fills["order_id"].to_numpy(np.int64)
            if "order_id" in df_fills.columns else np.arange(n, np.int64)
        )
        active_flags = self._mark_active_orders(size)

        # full-window arrays
        ts_all    = df_raw["ts_recv"].to_numpy(np.int64)
        price_all = df_raw["price"].to_numpy(float)
        size_all  = df_raw["size"].to_numpy(float)

        # tick rule
        bt = self._tick_rule(price)

        # parameters
        min_size = max(1, int(min_bar_size) if min_bar_size is not None else self.min_bar_size)
        threshold_scale = float(threshold_scale) if threshold_scale is not None else self.info_threshold_scale
        threshold_scale = max(1e-6, threshold_scale)
        alpha = float(np.clip(info_alpha, 1e-4, 1.0)) if info_alpha is not None else self.info_alpha

        # ----------------- 4) MAIN LOOP (BAR-BY-BAR) -------------
        bars = []
        i = 0

        while i < n:
            # --- Current state ---
            exp_T, p_buy, mu_b, v_buy, v_sell = self._current_state_defaults(
                min_size, min_bar_size=min_size
            )

            # --- compute threshold for diagnostics ---
            v_plus  = p_buy * v_buy
            v_minus = (1.0 - p_buy) * v_sell
            exp_metric = exp_T * abs(v_plus - v_minus)
            threshold = max(1.0, threshold_scale * exp_metric)

            # --- scan one bar only ---
            end_rel = _scan_one_bar(
                bt[i:], price[i:], size[i:],
                exp_T, p_buy, v_buy, v_sell,
                min_size, threshold_scale
            )

            # no bar found → stash leftover and quit
            if end_rel == -1:
                ts_cut = int(ts[i]) if i < n else None
                self._stash_info_leftover(df_raw, ts_cut)
                break

            # bar slice (absolute indices)
            s = i
            e = i + end_rel
            sl = slice(s, e)

            # ----------------- 5) BUILD BAR -----------------------
            bar = self._bar_summary(price[sl], size[sl], ts[sl])
            if bar is None:
                i = e
                continue

            t0, t1 = ts[s], ts[e - 1]

            # all-action features
            bar.update(self._all_action_window_features(ts_all, price_all, size_all, t0, t1))

            # side-price features
            bar.update(self._side_price_features(df_all_proc, t0, t1))

            # type casts (consistent schema)
            for key, caster in (
                ("tick_all_action", int),
                ("volume_all_action", float),
                ("dollar_all_action", float),
            ):
                if key in bar:
                    try:
                        bar[key] = caster(bar[key])
                    except Exception:
                        bar[key] = caster(0)

            # dominant flow
            dollar_flow = np.sum(bt[sl] * price[sl] * size[sl])
            dominant_side = 0 if np.isclose(dollar_flow, 0.0) else (1 if dollar_flow > 0 else -1)

            # --- record diagnostics ---
            bar_len = e - s
            v_bar = price[sl] * size[sl]

            bar.update({
                "n_ticks": bar_len,
                "info_value": float(dollar_flow),
                "info_threshold": float(threshold),
                "info_type": "dollar_imbalance",
                "dominant_side": dominant_side,
                "state_exp_T": float(exp_T),
                "state_p_buy": float(p_buy),
                "state_v_buy": float(v_buy),
                "state_v_sell": float(v_sell),
                "theta_signed": float(dollar_flow),
                "total_active_ids": int(np.unique(order_ids[sl][active_flags[sl]]).size),
            })
            self._info_last_ts = int(t1)


            bars.append(bar)

            # ----------------- 6) UPDATE STATE --------------------
            self._update_state_from_bar(bt[sl], v_bar, alpha=alpha)
            self._prev_bt = int(bt[e - 1])  # last direction

            # move pointer
            i = e

        return pd.DataFrame(bars).reset_index(drop=True)


    def resolve_path(self, asset_type: str, asset_name: str, interval: str = None, year_month: str = None, sub_type: str = None):
        """
        Resolve the file or folder path for a given asset.

        Parameters
        ----------
        asset_type : str
            The category of asset. Examples include:
              - 'commodities'
              - 'crypto'
              - 'fundamentals'
              - 'technicals'
              - 'stocks'
              - 'fx_majors'
              - 'indices'
              - 'exotics'
        
        asset_name : str
            The symbol or ticker for the asset.
            Examples: 'BTC', 'AAPL', 'PLTR', 'EURUSD'.

        interval : str, optional
            The timeframe or data frequency.
            Examples:
              - '1m', '1h', '1d' for candles
              - 'ticks' for tick-level data
              - 'mbo' for Market-By-Order (ITCH-style) data
        
        year_month : str, optional
            The year or year-month identifying which Parquet file to resolve.
            Examples:
              - '2024' for daily/yearly data
              - '2024-12' for monthly data
              - For MBO, the file pattern will be derived as:
                '20241201-20241231.parquet' (based on year and month)

        sub_type : str, optional
            Used for 'fundamentals' or 'technicals' to specify the data subtype.
            Examples: 'earnings', 'moving_average'.

        Returns
        -------
        pathlib.Path
            The fully resolved path to the CSV or Parquet file or containing folder.

        Examples
        --------
        >>> self.resolve_path(asset_type='stocks', asset_name='PLTR', interval='1m', year_month='2023-07')
        PosixPath('/data/historical/stocks/PLTR/PLTR_1min_parts/2023-07.parquet')

        >>> self.resolve_path(asset_type='stocks', asset_name='PLTR', interval='mbo', year_month='2023-01')
        PosixPath('/data/historical/stocks/PLTR/PLTR_mbo_parts/20230101-20230131.parquet')

        >>> self.resolve_path(asset_type='fundamentals', asset_name='AAPL', sub_type='earnings')
        PosixPath('/data/historical/fundamentals/AAPL_earnings_parts/AAPL_earnings.parquet')
        """

        asset_type = asset_type.lower()
        crypto_like = {'crypto', 'exotics', 'fx_crosses', 'fx_majors', 'indices', 'stocks'}
        commodity_like = {'commodities', 'economic', 'market'}

        # Commodities / Economic / Market
        if asset_type in commodity_like:
            path = self.historical_dir / asset_type / f"{asset_name.upper()}.csv"

        # Crypto-like assets (includes stocks)
        elif asset_type in crypto_like:
            if not interval:
                raise ValueError(f"Interval required for asset_type {asset_type}")
            interval_map = {'1m': '1min', '1h': '1h', '1d': '1d'}
            interval_str = interval_map.get(interval, interval)
            folder_name = f"{asset_name.upper()}_{interval_str}_parts"
            path = self.historical_dir / asset_type / asset_name.upper() / folder_name

            # Handle specific intervals
            if year_month:
                if interval_str == 'mbo':
                    # Convert year_month like '2023-01' → '20230101-20230131.parquet'
                    year, month = map(int, year_month.split('-'))
                    last_day = monthrange(year, month)[1]
                    file_name = f"{year:04d}{month:02d}01-{year:04d}{month:02d}{last_day:02d}.parquet"
                    path = path / file_name
                else:
                    # Normal minute/hour/day data
                    path = path / f"{year_month}.parquet"

        # Fundamentals
        elif asset_type == 'fundamentals':
            if not sub_type:
                raise ValueError("sub_type required for fundamentals")
            folder_name = f"{asset_name.upper()}_{sub_type}_parts"
            path = self.historical_dir / asset_type / folder_name / f"{asset_name.upper()}_{sub_type}.parquet"

        # Technicals
        elif asset_type == 'technicals':
            if not sub_type or not interval:
                raise ValueError("sub_type and interval required for technicals")
            interval_map = {'1m': '1min', '1h': '1h', '1d': '1d'}
            interval_str = interval_map.get(interval, interval)
            folder_name = f"{asset_name.upper()}_{sub_type}_{interval_str}_parts"
            path = self.historical_dir / asset_type / folder_name

            if year_month:
                path = path / f"{year_month}.parquet"

        else:
            raise ValueError(f"Unsupported asset_type: {asset_type}")

        return Path(path)
