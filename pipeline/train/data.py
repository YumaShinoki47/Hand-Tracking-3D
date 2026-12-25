"""dataset/build.py が作った hands.npz を、被験者をまたいでまとめる。"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
USE = ("input", "world", "depthMm", "valid", "pointVisible", "shapeZ", "zPnp", "handLengthMp", "wristHidden", "labelChanged",
       "gesture", "speedMmS", "trainMotion", "evalMotion", "trial", "phaseTask", "timestampMs")


@dataclass
class Hands:
    """全被験者の手。d は USE の列、subject は手ごとの被験者 ID、provisional は仮の較正が混じっているか。"""
    d: dict[str, np.ndarray]
    subject: np.ndarray
    provisional: bool

    @property
    def seen(self) -> np.ndarray:
        """(N, 21) D405 の深度が読めて、自分の手に隠れていない点。手首は wristHidden で決める（pointVisible と同じ規則）。"""
        return self.d["valid"] & self.d["pointVisible"]

    @property
    def rays(self) -> np.ndarray:
        """(N, 21) 深度 1 mm のずれが 3 次元の位置で何 mm になるか（√(xn² + yn² + 1)）。左右の反転には依らない。"""
        p = self.d["input"].reshape(-1, 21, 2)
        return np.sqrt((p ** 2).sum(2) + 1.0)


def load(folders: list[Path], allow_provisional: bool = False) -> Hands:
    parts, subject, prov = [], [], False
    for f in folders:
        s = json.loads((Path(f) / "summary.json").read_text(encoding="utf-8"))
        if s["provisional"] and not allow_provisional:
            raise SystemExit(f"{f} は仮の外部パラメータで作ったデータ。学習・評価には使わない（道具の確認なら --allow-provisional）")
        prov |= s["provisional"]
        z = np.load(Path(f) / "hands.npz")
        parts.append({k: z[k] for k in USE})
        subject += [s["subjectId"]] * len(z["line"])
    return Hands({k: np.concatenate([p[k] for p in parts]) for k in USE}, np.array(subject), prov)


def folds(h: Hands, n_blocks: int = 4, gap_ms: float = 2000.0):
    """(名前, 学習側の印, 評価側の印) を順に返す。

    被験者が 2 人以上なら 1 人抜き（leave-one-subject-out）。1 人だけなら、時間を n_blocks に区切って 1 区間を抜く
    （前後 gap_ms は学習側からも外す）。**後者は道具の確認用**。同じ人の手で学習しているので、主張には使えない。
    """
    ids = sorted(set(h.subject.tolist()))
    if len(ids) >= 2:
        for i in ids:
            yield i, h.subject != i, h.subject == i
        return
    t = h.d["timestampMs"]
    e = np.quantile(t, np.linspace(0, 1, n_blocks + 1))
    for k in range(n_blocks):
        test = (t >= e[k]) & ((t < e[k + 1]) | (k == n_blocks - 1))
        yield f"{ids[0]}-block{k + 1}", (t < e[k] - gap_ms) | (t > e[k + 1] + gap_ms), test
