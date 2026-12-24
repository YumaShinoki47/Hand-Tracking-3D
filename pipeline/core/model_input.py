"""モデル入力（spec/handframe.md 第 5 節）。simulator/core/modelInput.js と対。"""
from __future__ import annotations

UNDISTORT_ITERATIONS = 20


def undistort_point(x: float, y: float, intrinsics: dict, width: int, height: int) -> tuple[float, float]:
    """画像上の 1 点（0〜1、landmarks と同じ規約）→ 歪みを除いた正規化座標 (xn, yn)（第 5.1 節）。"""
    fx, fy, cx, cy = intrinsics['fx'], intrinsics['fy'], intrinsics['cx'], intrinsics['cy']
    k1, k2, p1, p2, k3 = intrinsics['dist']
    u = x * width - 0.5
    v = y * height - 0.5
    x0 = (u - cx) / fx
    y0 = (v - cy) / fy
    xn, yn = x0, y0
    for _ in range(UNDISTORT_ITERATIONS):
        r2 = xn * xn + yn * yn
        radial = 1 + k1 * r2 + k2 * r2 * r2 + k3 * r2 * r2 * r2
        dx = 2 * p1 * xn * yn + p2 * (r2 + 2 * xn * xn)
        dy = p1 * (r2 + 2 * yn * yn) + 2 * p2 * xn * yn
        xn = (x0 - dx) / radial
        yn = (y0 - dy) / radial
    return xn, yn


def normalized_landmarks(hf: dict) -> list[tuple[float, float]]:
    """21 点の正規化座標 (xn, yn)。歪みを除き、左右の反転はしない（第 5.1 節）。"""
    return [undistort_point(p['x'], p['y'], hf['intrinsics'], hf['width'], hf['height']) for p in hf['landmarks']]


def model_input(hf: dict) -> list[float]:
    """42 次元 [xn_0, yn_0, ..., xn_20, yn_20]。左手は xn の符号を反転する（第 5.2 節）。"""
    sign = -1.0 if hf['handedness'] == 'Left' else 1.0
    vec = []
    for xn, yn in normalized_landmarks(hf):
        vec.append(sign * xn)
        vec.append(yn)
    return vec
