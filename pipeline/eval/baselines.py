"""幾何的なベースラインと、手首の深度から 21 点を作る手続き、学習側での補正（pipeline/CLAUDE.md「評価」）。"""

from __future__ import annotations

import numpy as np

CENTER_MM = 400.0


def wrist_geometric(z_pnp: np.ndarray, l_mp: np.ndarray, length_mm) -> np.ndarray:
    """core の geometric_wrist_depth と同じ式。length_mm が None なら Z_pnp（B2₀）。解が無い手は 0。"""
    if length_mm is None:
        return z_pnp.copy()
    return np.where(l_mp > 0, z_pnp * length_mm / np.where(l_mp > 0, l_mp, 1.0), 0.0)


def fit_line(z: np.ndarray, truth: np.ndarray) -> tuple[float, float]:
    """truth ≒ z + b400 + (a − 1)(z − 400) の (b400, a)。

    外れ値に強い損失（soft L1、20 mm）で当てはめ、残差が大きい手を除いてもう一度当てはめる。soft L1 だけでは、
    片側に偏った外れ値（隠れや背景は決まった向きに外れる）に 1 mm 強引かれる。
    """
    from scipy.optimize import least_squares
    d = z - CENTER_MM
    q = np.ones(len(z), bool)
    p = np.array([np.median(truth - z), 0.0])
    for _ in range(3):
        p = least_squares(lambda p: (truth[q] - z[q] - p[0] - p[1] * d[q]) / 20.0, p, loss="soft_l1", x_scale=[10.0, 0.05]).x
        e = np.abs(truth - z - p[0] - p[1] * d)
        q = e <= max(10.0, 4.0 * 1.4826 * np.median(e))
    return float(p[0]), float(1.0 + p[1])


def apply_line(z: np.ndarray, line: tuple[float, float]) -> np.ndarray:
    return z + line[0] + (line[1] - 1.0) * (z - CENTER_MM)


def points_from_wrist(wrist: np.ndarray, shape_z: np.ndarray) -> np.ndarray:
    """spec 第 6.1 節：Z_i = s · P_i.z、s = 手首の深度 / Z_pnp。形が無い手は全部 0（＝予測できない）。"""
    ok = shape_z[:, 0] > 0
    s = np.where(ok, wrist / np.where(ok, shape_z[:, 0], 1.0), 0.0)
    return s[:, None] * shape_z


def point_offsets(pred: np.ndarray, truth: np.ndarray, use: np.ndarray, min_n: int = 30) -> np.ndarray:
    """点ごとの定数（関節の中心と皮膚の表面の差）。学習側の「正解 − 予測」の中央値。姿勢では分けない
    （分けると、姿勢による形の誤りまで消える）。標本が min_n に届かない点は 0。"""
    return np.array([np.median((truth - pred)[use[:, k], k]) if use[:, k].sum() >= min_n else 0.0 for k in range(pred.shape[1])])
