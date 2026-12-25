"""学習・評価の部品のテスト（合成データ）。リポジトリの根で：

    python pipeline/eval/tests/test_compare.py
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "pipeline")]
import torch                                                                                            # noqa: E402
from core.geometry import geometric_wrist_depth, hand_length_mp, mean_hand_pose, z_pnp                   # noqa: E402
from eval.baselines import apply_line, fit_line, point_offsets, points_from_wrist, wrist_geometric       # noqa: E402
from eval.compare import fold_predictions, summarize, train_mask                                         # noqa: E402
from train.data import Hands, folds                                                                      # noqa: E402
from train.model import fit, predict                                                                     # noqa: E402

torch.set_num_threads(2)
n_ok = n_ng = 0


def check(name, ok, detail=""):
    global n_ok, n_ng
    n_ok += bool(ok); n_ng += not ok
    print(f"  {'ok  ' if ok else 'FAIL'}  {name}  {detail}")


rng = np.random.default_rng(0)

# ------------------------------------------------------------------ 合成の手。平らな手を回して置く。人ごとに大きさが違う
BASE = np.zeros((21, 3))
for f, x in enumerate([30, 10, -10, -28]):
    BASE[5 + 4 * f:9 + 4 * f] = np.c_[np.full(4, x), [-88, -125, -150, -170], np.zeros(4)]
BASE[1:5] = [[25, -15, 0], [45, -40, 0], [60, -60, 0], [72, -78, 0]]
MP_LEN = float(np.linalg.norm(np.diff(BASE[[0, 9, 10, 11, 12]], axis=0), axis=1).sum())
SIZE = {"a": 0.88, "b": 0.95, "c": 1.0, "d": 1.06, "e": 1.12}
SURFACE = np.r_[0.0, np.full(20, -8.0)]                      # 手首以外は、表面が関節の中心より 8 mm 手前


def make(n=500):
    d = {k: [] for k in ("input", "world", "depthMm", "shapeZ", "zPnp", "handLengthMp")}; sub = []
    for s, k in SIZE.items():
        for _ in range(n):
            a, b, c = rng.normal(0, [0.5, 0.4, 0.3])
            Rx = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
            Ry = np.array([[np.cos(b), 0, np.sin(b)], [0, 1, 0], [-np.sin(b), 0, np.cos(b)]])
            Rz = np.array([[np.cos(c), -np.sin(c), 0], [np.sin(c), np.cos(c), 0], [0, 0, 1]])
            W = BASE @ (Rz @ Ry @ Rx).T
            t = np.array([rng.uniform(-60, 60), rng.uniform(0, 60), rng.uniform(330, 480)])
            X = W * k + t
            d["input"].append((X[:, :2] / X[:, 2:]).ravel()); d["world"].append(W.ravel()); d["depthMm"].append(X[:, 2] + SURFACE)
            d["shapeZ"].append(X[:, 2] / k); d["zPnp"].append(t[2] / k); d["handLengthMp"].append(MP_LEN); sub.append(s)
    N = len(sub); d = {k: np.array(v, float) for k, v in d.items()}
    d |= {"valid": np.ones((N, 21), bool), "pointVisible": np.ones((N, 21), bool), "wristHidden": np.zeros(N, bool), "labelChanged": np.zeros(N, bool),
          "gesture": np.full(N, "OPEN"), "trainMotion": np.ones(N, bool), "evalMotion": np.ones(N, bool), "timestampMs": np.arange(N) * 33.0}
    return Hands(d, np.array(sub), False)


h = make()
info = {s: {"handLengthMm": MP_LEN * k} for s, k in SIZE.items()}

print("分割")
F = list(folds(h))
check("1 人ずつ抜き、同じ人が両側に入らない", [f[0] for f in F] == list(SIZE) and all(not set(h.subject[tr]) & set(h.subject[te]) and set(h.subject[te]) == {n} for n, tr, te in F))
one = Hands({k: v[:500] for k, v in h.d.items()}, h.subject[:500], False)
G = list(folds(one)); t = one.d["timestampMs"]
check("1 人なら時間で区切り、境目の 2 秒は学習側からも外す", len(G) == 4 and sum(te.sum() for *_, te in G) == 500
      and all(np.abs(t[tr][:, None] - t[te][None]).min() > 2000 for _, tr, te in G))

print("幾何的なベースライン")
wl = BASE * 1.0; Xh = wl + [10, 20, 400.0]
hf = {"handedness": "Right", "width": 640, "height": 480, "intrinsics": {"fx": 500.0, "fy": 500.0, "cx": 319.5, "cy": 239.5, "dist": [0, 0, 0, 0, 0]},
      "worldLandmarks": [dict(zip("xyz", p)) for p in wl],
      "landmarks": [{"x": (500 * X / Z + 320) / 640, "y": (500 * Y / Z + 240) / 480} for X, Y, Z in Xh]}
zp, lm = np.array([z_pnp(hf)]), np.array([hand_length_mp(hf)])
check("core の geometric_wrist_depth と同じ値", all(abs(wrist_geometric(zp, lm, L)[0] - geometric_wrist_depth(hf, L)) < 1e-9 for L in (None, 178.0, 160.0)))
sh = mean_hand_pose(hf)["points"][:, 2]
check("手首の深度から 21 点（第 6.1 節の式）", np.allclose(points_from_wrist(np.array([440.0]), sh[None])[0], sh * 440 / sh[0]))
check("形が無い手は 0（予測なし）", (points_from_wrist(np.array([400.0]), np.zeros((1, 21))) == 0).all())
z = rng.uniform(300, 500, 2000); y = z - 14 + 0.05 * (z - 400) + rng.normal(0, 5, 2000); y[:100] += 200
b, a = fit_line(z, y)
check("直線の補正を、外れ値 5 % があっても取り戻す", abs(b + 14) < 1.0 and abs(a - 1.05) < 0.01, f"b400 {b:.1f}、a {a:.3f}")
check("apply_line が当てはめと同じ式", abs(apply_line(np.array([500.0]), (b, a))[0] - (500 + b + (a - 1) * 100)) < 1e-9)
tr_, use = rng.normal(400, 30, (500, 21)), np.ones((500, 21), bool); use[:, 3] = False; use[:480, 4] = False
o = point_offsets(tr_ + 7, tr_, use)
check("点ごとの定数：標本の足りない点は 0", np.allclose(np.delete(o, [3, 4]), -7) and o[3] == o[4] == 0)

print("学習")
name, tr, te = F[2]
X = h.d["input"]; Y = h.d["depthMm"].copy(); M = np.ones_like(Y, bool); M[:, 20] = False; M[::2, 8] = False
Y2 = Y.copy(); Y2[~M] = 9999.0
p1, p2 = (predict([fit(X[tr], q[tr], M[tr], seed=1, epochs=3)], X[te]) for q in (Y, Y2))
check("正解が無い点の値は、学習にまったく影響しない", np.array_equal(p1, p2) and np.isfinite(p1).all())
half = np.ones_like(M); half[rng.random(len(half)) < 0.5, 12] = False              # 中指の先だけ、半分の手で正解が無い
p = predict([fit(X[tr], Y[tr], half[tr], seed=0, epochs=40)], X[te])
bias = [float(np.mean(p[:, k] - Y[te][:, k])) for k in (12, 11)]
check("正解が半分しか無い点も、隣の点と同じように当たる（0 に引かれない）", abs(bias[0] - bias[1]) < 8, f"偏り {bias[0]:+.1f} / 隣の点 {bias[1]:+.1f} mm")
mid = float(np.sqrt(np.mean((p - Y[te]) ** 2)))
check("平均を出すより、ずっとよく当たる（大きさが中ほどの人）", mid < 0.5 * Y[tr].std(), f"RMS {mid:.1f} mm、平均を出すと {Y[tr].std():.1f} mm")
h2 = make(20); h2.d["labelChanged"][:10] = True; h2.d["world"][10:15] = 0.0
check("+world の版だけ、ラベルを直した手と worldLandmarks の無い手を学習から外す",
      train_mask(h2, "points21+world")[0].sum() == 85 and train_mask(h2, "points21")[0].all())

h3 = make(20); h3.d["pointVisible"][:, 8] = False; h3.d["valid"][:, 9] = False; h3.d["pointVisible"][:7, 0] = False
m21, m1 = train_mask(h3, "points21")[2], train_mask(h3, "wrist")[2]
check("21 点の版は隠れた点も（読めていれば）学習に使い、手首の版は見えている手首だけを使う", m21[:, 8].all() and not m21[:, 9].any() and m1[:, 0].sum() == 93)

print("評価")
pred, coef = fold_predictions(h, tr, te, {"wrist": h.d["depthMm"][te][:, :1], "points21": h.d["depthMm"][te]}, info)
S = lambda q: summarize(q, h.d["depthMm"][te], h.seen[te], h.rays[te], h.d["gesture"][te], h.subject[te])
check("本人の手長を使う B3 は、合成データでは誤差がほぼ 0（表面のずれは補正が取る）", max(v["rms"] for v in S(pred["B3"]).values()) < 0.5, f"{S(pred['B3'])['指先/ALL']['rms']}")
check("補正なしでは、表面のずれ 8 mm が残る", 7.5 < S(pred["B3（補正なし）"])["指先/ALL"]["rms"] < 9.5)
check("手首が正しければ、形と定数で 21 点が合う", S(pred["wrist"])["指先/ALL"]["rms"] < 0.5 and S(pred["D405 の手首"])["指先/ALL"]["rms"] < 0.5)
check("性別が無ければ B2′ は出さない", "B2′" not in pred and "B3" in pred)
q0 = {**{k: v.copy() for k, v in h.d.items()}}; q0["depthMm"][te] += 500.0
pr2, _ = fold_predictions(Hands(q0, h.subject, False), tr, te, {}, info)
check("抜いた人の正解を変えても、B1〜B3 の予測は変わらない（漏れが無い）", all(np.array_equal(pr2[k], pred[k]) for k in ("B1", "B2₀", "B2", "B3")))
e = summarize(h.d["depthMm"][te] + 10, h.d["depthMm"][te], h.seen[te], h.rays[te], h.d["gesture"][te], h.subject[te])["手首/ALL"]["rms"]
check("3 次元の誤差は深度の誤差 × 光線の長さ", abs(e - 10 * np.sqrt(np.mean(h.rays[te][:, 0] ** 2))) < 0.06, f"{e}")

print(f"\ncompare：{n_ok} / {n_ok + n_ng} 件が通った")
sys.exit(1 if n_ng else 0)
