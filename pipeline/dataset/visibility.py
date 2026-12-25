"""ランドマークが、その手自身に隠れずに見えているか。2 次元の点と、補正した左右のラベルだけで決める。

**深度の値も、MediaPipe の手の形（worldLandmarks）も使わない。** 「形から予想される深度と合わない点」を隠れとみなすと、
MediaPipe が形を間違える姿勢で正しい読みを捨て、評価からその姿勢が消える（2026-12-25 の試験収録では、グーで見えている
手首の 94 % がそうなった。MediaPipe はグーの手首を、中央値で約 50 mm 奥に置く）。
"""

from __future__ import annotations

import numpy as np

FINGER_RADIUS_MM = 9.0      # 指の太さの半分。ランドマークは指の中心線にあるので、見える指はこの分だけ外まである


def palm_faces_camera(uv: np.ndarray, is_right: bool) -> bool:
    """手のひら側が映っているか。手首 → 人差し指の付け根、手首 → 小指の付け根 の回る向き（鏡像化していない画像）。"""
    a, b = uv[5] - uv[0], uv[17] - uv[0]
    c = a[0] * b[1] - a[1] * b[0]
    return bool(c < 0) if is_right else bool(c > 0)


def wrist_hidden(uv: np.ndarray, is_right: bool, radius_px: float) -> bool:
    """手首（ランドマーク 0）が指に隠れているか。

    指の点（5〜20）の輪郭の中なら隠れている。手のひら側が映っているときは、輪郭を指の太さだけ広げる（拳をカメラに
    向けると、手首は拳の真下、輪郭のすぐ外に来ることがある）。手の甲側では広げない（親指を立てた手で、輪郭のすぐ外に
    見えている手首まで外してしまう）。
    """
    import cv2
    d = cv2.pointPolygonTest(cv2.convexHull(uv[5:21].astype(np.float32)), (float(uv[0, 0]), float(uv[0, 1])), True)
    return bool(d > (-radius_px if palm_faces_camera(uv, is_right) else 0.0))
