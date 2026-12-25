"""左右のラベルの補正（データセット構築の必須の工程。pipeline/CLAUDE.md「左右のラベルの補正」）。

モデル入力は左手の x を反転して作る（spec 第 5.2 節）。ラベルが間違っていると入力だけが鏡像になり、正解の深度は
正しいまま残る。学習は回るのに精度が出ない形で現れるので、入力を作る前に必ず通す。

**worldLandmarks の形からは直せない。** MediaPipe はラベルと手の立体の形をそろえて間違える：2026-12-25 の
試験収録で、ラベルが誤っていた手の 93 % は、形も誤ったラベルの側に合っていた。

代わりに、時間の連続性を使う：
1. 手を画像上の位置で追跡する（ラベルは見ない）
2. 各フレームの証拠 = 左右判定の信頼度の対数オッズ（右なら正）。2 本映っているフレームでは、もう一方の手の証拠を
   引く（同じ人の手なので、一方が左ならもう一方は右）
3. 追跡した手ごとに、前後 WINDOW_MS の証拠の和で決める。2 本映っていれば、和の大きいほうを右手とする

前後を見るので、運用時（ブラウザ）には使えない。

「画像の左にあるのが右手」という並びは**証拠に使わず、検算に使う**。腕を交差すれば成り立たないため。補正した
ラベルと並びが食い違うフレームは suspect とし、学習・評価から外す（build.py）。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

WINDOW_MS = 2000.0          # 前後それぞれ
TRACK_MAX_GAP_MS = 200.0    # これより長く見失ったら別の手として追い直す
TRACK_MAX_JUMP = 0.10       # 1 フレームで手のひら中心が動いてよい距離（正規化座標）
SAME_HAND_DIST = 0.05       # 2 本の手のひら中心がこれより近ければ、1 つの手の二重検出とみなす
ORDER_MIN_SEP = 0.12        # 並びで検算するのは、手のひら中心が横にこれ以上離れているとき
MAX_SCORE = 0.999


@dataclass
class LabelResult:
    label: list[str]            # 補正したラベル（入力の手ごと）
    margin: np.ndarray          # 決めたときの証拠の差（0 に近いほど不確か）
    track: np.ndarray           # 追跡の番号
    suspect: np.ndarray         # 並びと食い違う、または二重検出（学習・評価に使わない）
    order: list[str | None]     # 並びから決めたラベル（検算用。使えないときは None）


def track_hands(t_ms: np.ndarray, frame: np.ndarray, palm: np.ndarray) -> np.ndarray:
    """手ごとの追跡の番号。同じフレームの手は別の番号になる。入力はフレームの昇順。"""
    out = np.full(len(frame), -1, dtype=np.int64)
    active: dict[int, tuple[float, np.ndarray]] = {}      # 番号 → (最後の時刻, 最後の位置)
    n_tracks = 0
    starts = np.flatnonzero(np.r_[True, frame[1:] != frame[:-1]]) if len(frame) else []
    for a, b in zip(starts, np.r_[starts[1:], len(frame)].astype(int) if len(frame) else []):
        t = t_ms[a]
        active = {k: v for k, v in active.items() if t - v[0] <= TRACK_MAX_GAP_MS}
        pairs = sorted((float(np.hypot(*(palm[i] - p))), i, k) for i in range(a, b) for k, (_, p) in active.items())
        used: set[int] = set()
        for d, i, k in pairs:
            if d > TRACK_MAX_JUMP or out[i] >= 0 or k in used:
                continue
            out[i] = k
            used.add(k)
        for i in range(a, b):
            if out[i] < 0:
                out[i] = n_tracks
                n_tracks += 1
            active[int(out[i])] = (t, palm[i])
    return out


def correct_labels(t_ms, frame, palm, label, score, window_ms: float = WINDOW_MS) -> LabelResult:
    """手の列（フレームの昇順、1 手 1 要素）のラベルを補正する。

    t_ms：時刻、frame：映像フレームの番号、palm：手のひら中心 (N, 2)（正規化座標、鏡像化しない）、
    label：MediaPipe の "Left" / "Right"、score：左右判定の信頼度。
    """
    t_ms = np.asarray(t_ms, float); frame = np.asarray(frame); palm = np.asarray(palm, float).reshape(-1, 2)
    n = len(frame)
    track = track_hands(t_ms, frame, palm)
    p = np.clip(np.asarray(score, float), 0.5, MAX_SCORE)
    own = np.where(np.asarray(label) == "Right", 1.0, -1.0) * np.log(p / (1 - p))

    # 同じフレームのもう一方の手（無ければ −1）
    other = np.full(n, -1, dtype=np.int64)
    if n > 1:
        same = np.flatnonzero(frame[1:] == frame[:-1])
        other[same] = same + 1
        other[same + 1] = same
    has2 = other >= 0
    dup = np.zeros(n, bool)
    dup[has2] = np.hypot(*(palm[has2] - palm[other[has2]]).T) < SAME_HAND_DIST
    pair = has2 & ~dup
    ev = own.copy()
    ev[pair] -= own[other[pair]]

    total = np.zeros(n)
    for k in np.unique(track):
        i = np.flatnonzero(track == k)
        c = np.r_[0.0, np.cumsum(ev[i])]
        total[i] = c[np.searchsorted(t_ms[i], t_ms[i] + window_ms, "right")] - c[np.searchsorted(t_ms[i], t_ms[i] - window_ms)]
    margin = total.copy()
    margin[pair] = total[pair] - total[other[pair]]
    fixed = np.where(margin > 0, "Right", "Left")
    tie = pair & (margin == 0)              # 2 本の証拠がまったく同じ：左右を 1 本ずつにするため、並びに頼らず元の順で
    fixed[tie] = np.where(np.arange(n)[tie] < other[tie], "Right", "Left")

    order: list[str | None] = [None] * n
    for i in np.flatnonzero(pair):
        dx = palm[i, 0] - palm[other[i], 0]
        if abs(dx) >= ORDER_MIN_SEP:
            order[i] = "Right" if dx < 0 else "Left"
    suspect = dup | tie | np.array([o is not None and o != f for o, f in zip(order, fixed)], bool)
    return LabelResult([str(x) for x in fixed], np.abs(margin), track, suspect, order)


def correct_containers(containers: list[dict], hands: list[dict]) -> list[dict]:
    """state.jsonl の containers の lid.heldBy を、補正したラベルに直す（元の値は変えず、写しを返す）。

    hands：そのフレームの手 {'raw': 元のラベル, 'fixed': 補正したラベル, 'palm': [x, y]}。
    シミュレータは元のラベルで蓋を持たせたので、元のラベルが heldBy と同じ手（複数なら蓋に最も近い手）を探し、
    その補正したラベルに置き換える。見つからなければ holderVisible を False にする：その間、蓋の位置は止まって
    いて分からないので、覆っているかの判定は「分からない」（None）として扱うこと。
    """
    out = []
    for c in containers:
        lid = dict(c["lid"])
        if lid["placement"] == "held":
            cand = [h for h in hands if h["raw"] == lid["heldBy"]]
            lid["holderVisible"] = bool(cand)
            if cand:
                h = min(cand, key=lambda q: (q["palm"][0] - lid["x"]) ** 2 + (q["palm"][1] - lid["y"]) ** 2)
                lid["heldBy"] = h["fixed"]
        out.append({**c, "lid": lid})
    return out
