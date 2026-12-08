"""E2: crowd state from predicted tracks vs. from GT tracks (ADR-006, Q2).

Every table is per sequence plus a COMBINED (pooled) row. Bins are defined on GT only, so predicted
false positives in GT-empty cells land in the "empty" bin. Each feature is scored only where both
sides pass its validity mask.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from odins_eye.eval.trackeval_runner import COMBINED

KEYS = ["video_id", "window_id", "cell_id"]
SMALL_BIN = 500  # fewer cells than this in a table row: too small to read (ADR-006)
FEATURE_MASKS = {
    "f4_speed_std": "speed_valid",
    "f5_divergence": "deriv_valid",
    "f6_curl": "deriv_valid",
    "f7_direction_entropy": "dir_valid",
    "f8_counter_flow": "dir_valid",
    "f9_stationary": "flow_valid",
}


def cell_bins(gt_f0: pd.Series, edges: list[float]) -> pd.Series:
    """Label cells by GT count: empty, (0,1), then [e_i, e_i+1) per lower bound; top bin open."""
    edges = [float(e) for e in edges]
    if edges[0] != 1 or sorted(edges) != edges:
        raise ValueError("edges must be increasing lower bounds starting at 1")
    labels = [f"[{a:g},{b:g})" for a, b in zip(edges[:-1], edges[1:], strict=True)]
    labels.append(f"{edges[-1]:g}+")
    f0 = gt_f0.to_numpy(np.float64)
    idx = np.searchsorted(edges, f0, side="right") - 1  # -1 below the first edge
    out = np.where(idx >= 0, np.array(labels, dtype=object)[np.clip(idx, 0, None)], "(0,1)")
    out = np.where(f0 == 0, "empty", out)
    return pd.Series(pd.Categorical(out, categories=["empty", "(0,1)", *labels]), index=gt_f0.index)


def pair_cells(gt: pd.DataFrame, pred: pd.DataFrame) -> pd.DataFrame:
    """Join GT and predicted crowd-state rows on (video, window, cell); columns get _gt / _pred."""
    for name, df in (("GT", gt), ("prediction", pred)):
        if df["config_hash"].nunique() != 1:
            raise ValueError(f"{name} mixes crowd-state configs")
    if gt["config_hash"].iloc[0] != pred["config_hash"].iloc[0]:
        raise ValueError("GT and prediction were encoded with different crowd-state configs")
    if len(gt) != len(pred):
        raise ValueError(f"GT has {len(gt)} cells, prediction {len(pred)}: not the same cells")
    pairs = gt.merge(pred, on=KEYS, suffixes=("_gt", "_pred"), validate="one_to_one")
    if len(pairs) != len(gt):
        raise ValueError("GT and prediction do not cover the same cells")
    return pairs


def _per_seq(df: pd.DataFrame, by: list[str], agg) -> pd.DataFrame:
    """agg(group) per (video_id, *by) plus a COMBINED block pooled over sequences."""
    parts = [df.groupby(["video_id", *by], observed=False).apply(agg, include_groups=False)]
    pooled = df.groupby(by, observed=False).apply(agg, include_groups=False)
    pooled.index = pd.MultiIndex.from_tuples(
        [(COMBINED, *(i if isinstance(i, tuple) else (i,))) for i in pooled.index],
        names=["video_id", *by],
    )
    out = pd.concat([parts[0], pooled])
    out.index = out.index.set_names(["seq", *by])
    return out


def _with_bins(pairs: pd.DataFrame, edges: list[float]) -> pd.DataFrame:
    return pairs.assign(bin=cell_bins(pairs["f0_count_gt"], edges))


def count_table(pairs: pd.DataFrame, edges: list[float]) -> pd.DataFrame:
    """Per bin: cells, MAE, bias (pred - GT) and p50/p90/p95 of |error| of f0."""

    def agg(g: pd.DataFrame) -> pd.Series:
        err = (g["f0_count_pred"] - g["f0_count_gt"]).to_numpy(np.float64)
        if len(err) == 0:
            return pd.Series({"cells": 0, "gt_mean": np.nan, "MAE": np.nan, "bias": np.nan,
                              "p50": np.nan, "p90": np.nan, "p95": np.nan})  # fmt: skip
        a = np.abs(err)
        return pd.Series(
            {
                "cells": len(err),
                "gt_mean": g["f0_count_gt"].mean(),
                "MAE": a.mean(),
                "bias": err.mean(),
                "p50": np.quantile(a, 0.5),
                "p90": np.quantile(a, 0.9),
                "p95": np.quantile(a, 0.95),
            }
        )

    out = _per_seq(_with_bins(pairs, edges), ["bin"], agg)
    out["small"] = out["cells"] < SMALL_BIN
    return out


def window_count_table(gt_glob: pd.DataFrame, pred_glob: pd.DataFrame, frame_edges) -> pd.DataFrame:
    """Per GT people-per-frame bin (lower bounds, open top): windows, MAE, bias, relative error."""
    g = gt_glob.merge(
        pred_glob, on=["video_id", "window_id"], suffixes=("_gt", "_pred"), validate="one_to_one"
    )
    if not len(g) == len(gt_glob) == len(pred_glob):
        raise ValueError("GT and prediction do not cover the same windows")
    edges = [float(e) for e in frame_edges]
    labels = [f"{a:g}-{b:g}" for a, b in zip(edges[:-1], edges[1:], strict=True)]
    labels.append(f"{edges[-1]:g}+")
    idx = np.searchsorted(edges, g["total_count_gt"].to_numpy(), side="right") - 1
    if (idx < 0).any():
        raise ValueError("frame edges must start at or below the smallest GT count")
    g["bin"] = pd.Categorical(np.array(labels, dtype=object)[idx], categories=labels)

    def agg(d: pd.DataFrame) -> pd.Series:
        err = d["total_count_pred"] - d["total_count_gt"]
        with np.errstate(invalid="ignore", divide="ignore"):
            rel = 100 * err.abs() / d["total_count_gt"]
        return pd.Series(
            {
                "windows": len(d),
                "gt_mean": d["total_count_gt"].mean(),
                "MAE": err.abs().mean(),
                "bias": err.mean(),
                "rel_err_pct": rel.mean(),
            }
        )

    out = _per_seq(g, ["bin"], agg)
    out["windows"] = out["windows"].fillna(0).astype(int)
    return out


def _angle_deg(ax, ay, bx, by) -> np.ndarray:
    d = np.abs(np.degrees(np.arctan2(ay, ax) - np.arctan2(by, bx))) % 360
    return np.minimum(d, 360 - d)


def flow_table(pairs: pd.DataFrame, edges: list[float], tau: float) -> pd.DataFrame:
    """GT-moving cells: coverage, angle error (deg) and speed error (body heights / s)."""
    p = _with_bins(pairs, edges)
    gt_speed = np.hypot(p["f2_vx_gt"], p["f3_vy_gt"])
    pred_speed = np.hypot(p["f2_vx_pred"], p["f3_vy_pred"])
    p["gt_moving"] = p["flow_valid_gt"] & (gt_speed >= tau * p["h_median_gt"])
    p["covered"] = p["gt_moving"] & p["flow_valid_pred"]
    p["angle"] = _angle_deg(p["f2_vx_pred"], p["f3_vy_pred"], p["f2_vx_gt"], p["f3_vy_gt"])
    with np.errstate(invalid="ignore", divide="ignore"):
        p["speed_err"] = np.abs(pred_speed - gt_speed) / p["h_median_gt"]
        p["gt_speed_h"] = gt_speed / p["h_median_gt"]

    def agg(g: pd.DataFrame) -> pd.Series:
        moving, covered = int(g["gt_moving"].sum()), g[g["covered"]]
        return pd.Series(
            {
                "gt_moving_cells": moving,
                "coverage": len(covered) / moving if moving else np.nan,
                "angle_err_median": covered["angle"].median(),
                "angle_err_mean": covered["angle"].mean(),
                "speed_err_median": covered["speed_err"].median(),
                "speed_err_mean": covered["speed_err"].mean(),
                "gt_speed_median": g.loc[g["gt_moving"], "gt_speed_h"].median(),  # body heights / s
            }
        )

    out = _per_seq(p, ["bin"], agg)
    out["small"] = out["gt_moving_cells"] < SMALL_BIN
    return out


def feature_table(pairs: pd.DataFrame, edges: list[float]) -> pd.DataFrame:
    """Per feature and bin: both-valid cells, mask agreement, MAE and GT mean |value| on them."""
    p = _with_bins(pairs, edges)
    rows = []
    for feature, mask in FEATURE_MASKS.items():
        both = p[f"{mask}_gt"] & p[f"{mask}_pred"]
        either = p[f"{mask}_gt"] | p[f"{mask}_pred"]
        err = (p[f"{feature}_pred"] - p[f"{feature}_gt"]).abs()
        gt_abs = p[f"{feature}_gt"].abs()
        d = pd.DataFrame(
            {"video_id": p["video_id"], "bin": p["bin"], "both": both, "either": either}
        ).assign(err=err.where(both), gt_abs=gt_abs.where(both))

        def agg(g: pd.DataFrame) -> pd.Series:
            n_both, n_either = int(g["both"].sum()), int(g["either"].sum())
            return pd.Series(
                {
                    "both_valid": n_both,
                    "either_valid": n_either,
                    "mask_agreement": n_both / n_either if n_either else np.nan,
                    "MAE": g["err"].mean(),
                    "gt_mean_abs": g["gt_abs"].mean(),  # scale of the feature, same cells
                }
            )

        t = _per_seq(d, ["bin"], agg)
        t.insert(0, "feature", feature)
        rows.append(t)
    out = pd.concat(rows).set_index("feature", append=True)
    out["small"] = out["both_valid"] < SMALL_BIN
    return out


def births_deaths_table(gt: pd.DataFrame, pred: pd.DataFrame) -> pd.DataFrame:
    """Fragmentation diagnostic: births (window 0 left out) and deaths, border vs interior cells."""
    grid = int(gt["row"].max()) + 1

    def counts(df: pd.DataFrame, column: str) -> pd.DataFrame:
        seconds = df["t_end_s"] - df["t_start_s"]
        n = (df[column] * seconds).round().astype(int)
        border = (
            (df["row"] == 0) | (df["col"] == 0) | (df["row"] == grid - 1) | (df["col"] == grid - 1)
        )
        keep = df["window_id"] > 0 if column == "f10_births" else df["window_id"] >= 0
        d = pd.DataFrame({"video_id": df["video_id"], "n": n.where(keep, 0), "border": border})
        per = d.groupby(["video_id", "border"])["n"].sum().unstack(fill_value=0)
        per = per.reindex(columns=[False, True], fill_value=0)
        out = pd.DataFrame({"border": per[True], "interior": per[False]})
        out["all"] = out["border"] + out["interior"]
        out.loc[COMBINED] = out.sum()
        return out

    rows = []
    for event, column in (("births", "f10_births"), ("deaths", "f11_deaths")):
        g, p = counts(gt, column), counts(pred, column)
        for where in ("all", "border", "interior"):
            for seq in g.index:
                gv, pv = int(g.loc[seq, where]), int(p.loc[seq, where]) if seq in p.index else 0
                rows.append({"seq": seq, "event": event, "where": where, "gt": gv, "pred": pv,
                             "ratio": pv / gv if gv else np.nan})  # fmt: skip
    return pd.DataFrame(rows)
