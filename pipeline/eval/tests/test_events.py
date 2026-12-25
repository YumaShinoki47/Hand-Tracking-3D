"""侵入の数え直しのテスト（合成データ）。リポジトリの根で：  python pipeline/eval/tests/test_events.py"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "pipeline")]
from eval.events import compare_thick, entry, hand_positions, replay      # noqa: E402

n_ok = n_ng = 0


def check(name, ok, detail=""):
    global n_ok, n_ng
    n_ok += bool(ok); n_ng += not ok
    print(f"  {'ok  ' if ok else 'FAIL'}  {name}  {detail}")


INTR = {"fx": 500.0, "fy": 500.0, "cx": 319.5, "cy": 239.5, "dist": [0, 0, 0, 0, 0]}
SHAPE = np.c_[np.linspace(-15, 15, 21), np.linspace(-10, 10, 21), np.zeros(21)]


def run(path, lid=lambda f: "placed", thickness=0.0):
    """path：フレームごとの手の中心 (X, Z)。容器は (0, 400)、手は開口部より 50 mm 上。"""
    fr = [{"timestampMs": 1000.0 + 33 * f, "containers": [{"id": "A", "Xc": 0.0, "Yc": 100.0, "Zc": 400.0,
           "lid": {"placement": lid(f), "heldBy": None, "x": None, "y": None}}]} for f in range(len(path))]
    P = np.array([SHAPE + [x, 50.0, z] for x, z in path]); V = np.ones((len(P), 21), bool)
    of = {f: [f] for f in range(len(P))}
    ev, lids = replay(fr, of, ["Right"] * len(P), P, V, INTR, (640, 480), thickness)
    return ev, [entry(e, fr, of, np.zeros(len(P), int), P, V, lids)["kind"] for e in ev]


go = np.linspace(0, 1, 30)
near = [(0, 250 + 140 * t) for t in go]                       # カメラ寄りから奥へ
far = [(0, 560 - 150 * t) for t in go]                        # 奥から手前へ
side = [(-160 + 150 * t, 380 + 5 * t) for t in go]            # 横から、カメラ側の半分へ
skew = [(-160 + 150 * t, 340 + 50 * t) for t in go]           # カメラ側の半分へ、奥にも動くが横のほうが大きい
back = [(-118 + 70 * t, 334 + 91 * t) for t in go]            # 主に奥向きだが、入るのは軸より奥の半分
for name, path, want in (("カメラ寄りから奥へ", near, "fromCamera"), ("奥から手前へ", far, "other"), ("横から", side, "other"),
                         ("斜め：横の動きのほうが大きい", skew, "other"), ("奥向きだが、奥の半分に入る", back, "other")):
    ev, k = run(path); check(f"{name}：1 件、{want}", len(ev) == 1 and k == [want], str(k))
ev, k = run([(0, 400)] * 30, lambda f: "on" if f < 10 else "placed")
check("手が真上にあるまま蓋が外れた", k == ["lidOpened"] and ev[0]["startFrame"] == 10)
check("蓋が閉じていれば数えない", run(near, lambda f: "on")[0] == [])

stop = [(0, 250 + 90 * t) for t in go]                        # 皮膚は円柱の 15 mm 手前（Z = 340）で止まる
b, t20, t0 = run(stop)[0], run(stop, thickness=20)[0], run(stop, thickness=5)[0]
check("手前で止まった手：厚み 20 mm なら新しい侵入、5 mm なら無し", b == [] and compare_thick(b, t20)["new"] == 1 and compare_thick(b, t0)["new"] == 0)
b, t = run(near)[0], run(near, thickness=20)[0]; c = compare_thick(b, t)
speed = 140 / 29 / 33                                         # mm/ms
check("奥へ入る手：新しくは増えず、厚み ÷ 速さ だけ早く始まる", c["new"] == 0 and c["earlier"] == 1 and abs(c["earlierMedianMs"] - 20 / speed) < 40, f"{c['earlierMedianMs']} / {20 / speed:.0f} ms")
b, t = run(far)[0], run(far, thickness=20)[0]; c = compare_thick(b, t)
check("奥から来る手：見えている皮膚が先に入るので、早くならない", c == {"new": 0, "newAtMs": [], "earlier": 0, "earlierMedianMs": 0.0})

inp = np.tile([0.1, 0.2], (2, 21)); p = hand_positions(inp, np.array([True, False]), np.full((2, 21), 400.0))
check("左手は x の反転を戻す", np.allclose(p[0, 0], [40, 80, 400]) and np.allclose(p[1, 0], [-40, 80, 400]))

print(f"\nevents：{n_ok} / {n_ok + n_ng} 件が通った")
sys.exit(1 if n_ng else 0)
