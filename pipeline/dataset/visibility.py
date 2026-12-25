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


FINGERS = ((1, 2, 3, 4), (5, 6, 7, 8), (9, 10, 11, 12), (13, 14, 15, 16), (17, 18, 19, 20))
PALM_OUTLINE = (0, 1, 5, 9, 13, 17)
KNUCKLES = (5, 9, 13, 17)


def _segment_distance(p, a, b) -> float:
    d = b - a
    t = min(1.0, max(0.0, float((p - a) @ d) / max(float(d @ d), 1e-9)))
    return float(np.hypot(*(p - a - t * d)))


def visible_points(uv: np.ndarray, is_right: bool, radius_px: float, width: int, height: int) -> np.ndarray:
    """21 点が、その手自身に隠れずに見えているか。**迷う点は見えないとする**（評価に使う点を選ぶため）。

    - 画像の外の点は見えない。手首は wrist_hidden
    - 指の点が、ほかの指の骨、または同じ指の隣り合わない骨から指の太さ以内なら見えない。どちらが手前かは 2 次元では
      決まらないので、手前の点もいっしょに外す
    - 手の甲側が映っているとき、指は必ず向こう側へ曲がるので、手のひらの輪郭に入った指の点は見えない。逆に、
      指の付け根（5・9・13・17）はいつも手前にあるので、上の規則で外さない
    - 手の甲側で、指先が折り返している（第 2 関節から先が付け根のほうへ戻る）指は、第 1 関節と指先が裏にある
    - 手首が隠れている（拳を正面から見ている）とき、親指の付け根（1）と、各指の第 1 関節・指先も奥にある
    - 親指の付け根側（1・2）が、ほかの指の点の輪郭の中にあれば見えない。手の甲側では、輪郭に手首も入れる（手のひらの
      裏に回った付け根）
    """
    import cv2
    front = palm_faces_camera(uv, is_right)
    v = (uv[:, 0] >= 0) & (uv[:, 1] >= 0) & (uv[:, 0] <= width - 1) & (uv[:, 1] <= height - 1)
    v[0] &= not wrist_hidden(uv, is_right, radius_px)
    outline = cv2.convexHull(uv[list(PALM_OUTLINE)].astype(np.float32))
    for f in FINGERS:
        for k in f:
            if not front and k in KNUCKLES:
                continue
            for g in FINGERS:
                for a, b in zip(g, g[1:]):
                    if k not in (a, b) and _segment_distance(uv[k], uv[a], uv[b]) < radius_px:
                        v[k] = False
            if not front and f != FINGERS[0] and cv2.pointPolygonTest(outline, (float(uv[k, 0]), float(uv[k, 1])), False) > 0:
                v[k] = False
    behind = wrist_hidden(uv, is_right, radius_px)
    if behind:
        v[1] = False
    fingers = cv2.convexHull((uv[5:21] if front else np.r_[uv[:1], uv[5:21]]).astype(np.float32))
    for k in (1, 2):
        if cv2.pointPolygonTest(fingers, (float(uv[k, 0]), float(uv[k, 1])), False) > 0:
            v[k] = False
    for mcp, pip, dip, tip in FINGERS[1:]:
        if behind or (not front and (uv[tip] - uv[pip]) @ (uv[pip] - uv[mcp]) < 0):
            v[[dip, tip]] = False
    return v
