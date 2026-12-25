"""データセット構築の部品のテスト（合成データ。収録データは要らない）。リポジトリの根で：

    python pipeline/dataset/tests/test_dataset.py
"""
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "pipeline")]
from dataset.build import in_other_hand, too_far, invalidate_far, invalidate_occluded, pair_frames, palm_speed, wrist_residual   # noqa: E402
from dataset.check_extrinsics import judge, project_color_points, rodrigues                             # noqa: E402
from dataset.depth_map import DepthProjector, distort_project, read_landmarks                           # noqa: E402
from dataset.labels import correct_containers, correct_labels                                           # noqa: E402
from dataset.visibility import palm_faces_camera, visible_points, wrist_hidden                                          # noqa: E402

n_ok = n_ng = 0


def check(name, ok, detail=""):
    global n_ok, n_ng
    n_ok += bool(ok); n_ng += not ok
    print(f"  {'ok  ' if ok else 'FAIL'}  {name}  {detail}")


rng = np.random.default_rng(0)
pr = DepthProjector()

# ------------------------------------------------------------------ 投影
print("投影")
X = np.c_[rng.uniform(-150, 150, 200), rng.uniform(-110, 110, 200), rng.uniform(300, 500, 200)]
want = cv2.projectPoints(X, np.zeros(3), np.zeros(3), pr.K, pr.dist)[0][:, 0]
got = np.stack(distort_project(*X.T, pr.K, pr.dist), 1)
check("歪みを含む投影が OpenCV と一致", np.abs(want - got).max() < 1e-9, f"最大の差 {np.abs(want - got).max():.1e}")
# 深度カメラの点 → カラー → 内蔵カメラ を 1 段ずつ、別に計算した値と比べる
Xd = np.array([30.0, -20.0, 420.0])
Rc, tc = np.array(pr.d405["depth_to_color"]["R"]), np.array(pr.d405["depth_to_color"]["t_mm"])
Xw = np.linalg.solve(pr.R5, Rc @ Xd + tc - pr.T5)
check("深度 → カラー → 内蔵カメラ（A5 の逆変換）", np.allclose(pr.R @ Xd + pr.t, Xw, atol=1e-9))


def scene(fn):
    """内蔵カメラの座標系の面 Z = fn(x_n, y_n) を、D405 から見た深度画像にする（光線ごとに解く）。"""
    d = np.full((pr.dH, pr.dW), 400.0)
    for _ in range(12):
        P = pr.dir * d[..., None] + pr.t
        d = d * fn(P[..., 0] / P[..., 2], P[..., 1] / P[..., 2]) / P[..., 2]
    return d.astype(np.float32)


uv = np.array([[u, v] for u in (120, 320, 520) for v in (100, 240, 380)] + [[320, 60], [60, 240], [580, 240]] * 4, float)[:21]
z, ok, _ = read_landmarks(pr.render(scene(lambda x, y: 400.0 + 0 * x)), uv)
check("内蔵カメラに正対する 400 mm の面を 400 mm と読む", ok.all() and np.abs(z - 400).max() < 0.05, f"最大の差 {np.abs(z - 400).max():.3f} mm")
tilt = scene(lambda x, y: 400.0 / (1 - 0.5 * x - 0.3 * y))
n = cv2.undistortPoints(uv.reshape(-1, 1, 2), pr.K, pr.dist)[:, 0]
z, ok, _ = read_landmarks(pr.render(tilt), uv)
true = 400.0 / (1 - 0.5 * n[:, 0] - 0.3 * n[:, 1])
check("傾いた面でも 1 mm 以内", ok.all() and np.abs(z - true).max() < 1.0, f"最大の差 {np.abs(z - true).max():.2f} mm")
box = (300, 220, 420, 330)
full, part = pr.render(tilt), pr.render(tilt, box)
u0, v0, u1, v1 = box
check("範囲を絞っても同じ値になる", np.array_equal(full[v0:v1, u0:u1], part[v0:v1, u0:u1]))

# 手前の手（400 mm、幅 80 mm）と背景（800 mm）。D405 と内蔵カメラの視点の差で、縁に背景が透けないこと
d = np.zeros((pr.dH, pr.dW), np.float32)
Pn = pr.dir * 400.0 + pr.t
d[:] = scene(lambda x, y: 800.0 + 0 * x)
near = scene(lambda x, y: 400.0 + 0 * x)
hand = (np.abs(Pn[..., 0]) < 40) & (np.abs(Pn[..., 1]) < 40)
d[hand] = near[hand]
zm = pr.render(d)
c = (int(pr.K[0, 2]), int(pr.K[1, 2]))
in_hand = zm[c[1] - 46:c[1] + 46, c[0] - 46:c[0] + 46]       # 手の縁（約 50 画素）の 4 画素内側まで
check("手の内側に、奥の背景も隙間も混じらない", np.abs(in_hand - 400).max() < 0.5, f"{in_hand.min():.1f}〜{in_hand.max():.1f} mm")
hole = np.zeros((480, 640), np.float32); hole[100:103, 100:105] = 400
z, ok, cnt = read_landmarks(hole, np.array([[102.0, 101.0], [102.0, 100.0], [300.0, 300.0], [-3.0, 10.0], [639.6, 10.0]]))
check("深度のある画素が過半数なら読み、足りなければ無効（埋めない）", ok.tolist() == [True, True, False, False, False] and z[2] == 0 and cnt[0] == 15)
z, ok, _ = read_landmarks(hole, np.array([[102.0, 99.0]]))
check("過半数に届かない縁は無効", not ok[0])

# ------------------------------------------------------------------ 無効にする規則
print("別の面を読んだ点")
grid = np.array([[x, y] for y in range(3) for x in range(7)], float) * 20
za = np.full(21, 450.0); vis = np.ones(21, bool)
zfar = za.copy(); zfar[3] = 900; zfar[5] = 560
check("手の長さより離れた点だけを無効にする（110 mm 奥は残す）", np.flatnonzero(~invalidate_far(zfar, vis)).tolist() == [3])
a_uv, b_uv = grid + [100, 100], grid + [100 + 200, 100]                          # A の右端の列が B の輪郭（＋40 px）に入らない
r = invalidate_occluded([za, za - 120], [vis, vis], [a_uv, b_uv])
check("離れた 2 本の手は何も変えない", r[0].all() and r[1].all())
b_uv = grid + [100 + 110, 100]
zb = np.full(21, 330.0)
over = a_uv[:, 0] >= 210 - 40
zr = np.where(a_uv[:, 0] >= 200, 330.0, 450.0)                                   # A の右側は B に隠れて 330 と読む
r = invalidate_occluded([zr, zb], [vis, vis], [a_uv, b_uv])
check("隠れた点（手前の手の深度を読んだ点）だけを無効にする", np.array_equal(~r[0], zr == 330) and r[1].all())
r = invalidate_occluded([zr], [vis], [a_uv])
check("手が 1 本なら何も変えない", r[0].all())

print("手首の残差")
sh = np.linspace(500, 440, 21)
check("形どおりなら 0（大きさの違いは吸収する）", abs(wrist_residual(sh * 0.9, vis, sh)) < 1e-9)
zz = sh * 0.9; zz = zz.copy(); zz[0] -= 100
check("手首だけ 100 mm 手前なら −100", abs(wrist_residual(zz, vis, sh) + 100) < 1e-9)

# ------------------------------------------------------------------ ペアリングと速さ
print("ペアリングと速さ")
d_ms = np.arange(0, 1000, 33.333)
t_ms = rng.uniform(5, 960, 300)
i, dt = pair_frames(t_ms, d_ms)
check("最も近いフレームを選ぶ", np.array_equal(i, [np.argmin(np.abs(d_ms - t)) for t in t_ms]) and np.abs(dt).max() <= 16.7)
t = np.arange(30) * 33.333
p = np.c_[t * 0.2, np.zeros(30), 400 + t * 0.1]                                  # 200 と 100 mm/s → 223.6 mm/s
sp = palm_speed(np.zeros(30, int), np.arange(30), t, p, np.ones(30, bool))
check("等速の動きの速さ", np.allclose(sp[2:-2], np.hypot(200, 100), rtol=1e-6) and (sp[[0, 1, -1, -2]] == -1).all())
tg = t.copy(); tg[15:] += 500
sp = palm_speed(np.zeros(30, int), np.arange(30), tg, p, np.ones(30, bool))
check("間が空いたところは決めない（−1）", (sp[13:17] == -1).all() and sp[10] > 0 and sp[20] > 0)
tr = np.r_[np.zeros(15, int), np.ones(15, int)]
sp = palm_speed(tr, np.arange(30), t, p, np.ones(30, bool))
check("追跡をまたいで求めない", (sp[13:17] == -1).all())

# ------------------------------------------------------------------ ラベル
print("左右のラベル")


def hands(n_frames, flip=(), score=0.97, one_from=None, cross=False):
    T, F, P, L, S = [], [], [], [], []
    for f in range(n_frames):
        for side, x in (("Right", 0.3), ("Left", 0.7)):
            if one_from is not None and f >= one_from and side == "Left":
                continue
            if cross:
                x = x + (0.4 if side == "Right" else -0.4) * min(1, f / n_frames * 1.5)
            wrong = f in flip
            T.append(f * 33.3); F.append(f); P.append([x, 0.5 if side == "Right" else 0.75])
            L.append(("Left" if side == "Right" else "Right") if wrong else side); S.append(0.7 if wrong else score)
    true = [("Right" if q[1] == 0.5 else "Left") for q in P]
    return np.array(T), np.array(F), np.array(P), L, S, true


T, F, P, L, S, true = hands(300, flip=range(100, 130))
r = correct_labels(T, F, P, L, S)
check("両手とも 1 秒逆になっても直す", r.label == true and not r.suspect.any(), f"元の誤り {sum(a != b for a, b in zip(L, true))} 件")
T, F, P, L, S, true = hands(300, flip=range(200, 230), one_from=150)
r = correct_labels(T, F, P, L, S)
check("片手しか映っていない間の誤りも直す", r.label == true)
L2 = list(L); k = np.flatnonzero(F == 50); L2[k[1]] = "Right"
r = correct_labels(T, F, P, L2, S)
check("同じラベルが 2 本出たフレームを、左右 1 本ずつにする", [r.label[j] for j in k] == ["Right", "Left"])
T, F, P, L, S, true = hands(300, cross=True)
r = correct_labels(T, F, P, L, S)
crossed = np.array([a != b for a, b in zip(r.label, r.order) if b])
check("腕を交差しても並びに引きずられず、食い違いは suspect に残す", r.label == true and crossed.any()
      and all(r.suspect[j] for j in range(len(F)) if r.order[j] and r.order[j] != r.label[j]))
T2 = np.repeat(np.arange(60) * 33.3, 2); F2 = np.repeat(np.arange(60), 2); P2 = np.tile([[0.4, 0.5], [0.41, 0.5]], (60, 1))
r = correct_labels(T2, F2, P2, ["Right"] * 120, [0.95] * 120)
check("1 つの手の二重検出は、左右に割り振らず suspect にする", r.suspect.all() and set(r.label) == {"Right"})

print("蓋を持つ手")
lid = {"placement": "held", "heldBy": "Left", "x": 0.31, "y": 0.5}
C = [{"id": "A", "lid": lid}, {"id": "B", "lid": {"placement": "on", "heldBy": None, "x": None, "y": None}}]
r = correct_containers(C, [{"raw": "Left", "fixed": "Right", "palm": [0.3, 0.5]}, {"raw": "Right", "fixed": "Left", "palm": [0.7, 0.7]}])
check("元のラベルで持っていた手の、補正したラベルに直す", r[0]["lid"]["heldBy"] == "Right" and r[0]["lid"]["holderVisible"])
check("元の記録は変えず、持っていない蓋もそのまま", lid["heldBy"] == "Left" and "holderVisible" not in lid and r[1] == C[1])
r = correct_containers(C, [{"raw": "Right", "fixed": "Left", "palm": [0.7, 0.7]}])
check("持っている手が見えなければ holderVisible = False（別の手に付け替えない）", r[0]["lid"]["holderVisible"] is False)

yy, xx = np.mgrid[0:40, 0:40]
steep = 400.0 + 6.0 * xx + 2.0 * yy                                              # 幅 32 mm の急な面
edge = np.where(xx < 20, 400.0, 430.0)
z, ok, _ = read_landmarks(steep, np.array([[20.0, 20.0]]))
check("急に傾いた面は、窓の中の幅が大きくても読む", ok[0] and abs(z[0] - 560) < 1e-6)
check("指の縁（30 mm の段差）は読まない。2 画素離れれば読む", not read_landmarks(edge, np.array([[20.0, 20.0]]))[1][0] and read_landmarks(edge, np.array([[23.0, 20.0]]))[1][0])
box = np.array([[100 + 10 * (k % 5), 100 + 10 * (k // 5)] for k in range(21)], float)
far_ = box + [300, 0]; far_[3] = [120, 120]; far_[4] = [145, 120]; far_[5] = [160, 120]
io = in_other_hand([box, far_], [9.0, 9.0])
check("もう一方の手の輪郭（指の太さ込み）に入る点を、手前かどうかに関わらず外す", io[1].tolist() == [k in (3, 4) for k in range(21)] and not in_other_hand([box], [9.0])[0].any())

face = np.linspace(855.0, 943.0, 21); hand = np.linspace(640.0, 735.0, 21); on = np.ones(21, bool)
part = np.r_[np.full(8, 900.0), np.full(13, 420.0)]                              # 背景を読んだ点が混じった、本物の手
check("顔ほど遠い「手」は 21 点とも無効、作業域の外でも本物の手の距離なら残す",
      too_far(face, on) and not invalidate_far(face, on).any() and invalidate_far(hand, on).all())
check("背景を読んだ点が混じっても、手ごと捨てず、その点だけを外す", invalidate_far(part, on).tolist() == [False] * 8 + [True] * 13)

# ------------------------------------------------------------------ 手首が見えているか
print("手首が見えているか")
# 右手の手のひらをカメラに向けて指を伸ばした形（鏡像化していない画像では、親指と人差し指が右に来る）
palm = np.zeros((21, 2)); palm[0] = [300, 400]
for f, x in enumerate([340, 310, 290, 270]):                                     # 人差し指 → 小指
    palm[5 + 4 * f:9 + 4 * f] = np.c_[np.full(4, x), [320, 290, 265, 240]]
palm[1:5] = [[330, 385], [355, 365], [370, 345], [385, 325]]
flip = lambda p: np.c_[640 - p[:, 0], p[:, 1]]
check("手のひら・甲の向き（右手、左手、裏返し）", palm_faces_camera(palm, True) and palm_faces_camera(flip(palm), False)
      and not palm_faces_camera(flip(palm), True) and not palm_faces_camera(palm, False))
check("開いた手の手首は見えている", not wrist_hidden(palm, True, 12))
fist = palm.copy()
for f in range(4):                                                               # 指を手前に折り、拳をカメラに向ける
    fist[5 + 4 * f:9 + 4 * f, 1] = [320, 350, 370, 360]
at = lambda p, y: np.r_[[[300, y]], p[1:]]
check("拳の輪郭の中の手首は隠れている", wrist_hidden(at(fist, 350), True, 12))
check("手のひら側：輪郭のすぐ外（指の太さより近い）も隠れている", wrist_hidden(at(fist, 378), True, 12))
check("手のひら側：指の太さより離れれば見えている", not wrist_hidden(at(fist, 386), True, 12))
check("手の甲側：輪郭のすぐ外は見えている", not wrist_hidden(at(fist, 378), False, 12))
check("左手（左右を裏返した形）でも同じ", wrist_hidden(flip(at(fist, 378)), False, 12) and not wrist_hidden(flip(at(fist, 378)), True, 12))

vp = lambda p, r=True: set(np.flatnonzero(~visible_points(p, r, 9, 640, 480)).tolist())
check("開いた手は 21 点とも見えている（左手も）", vp(palm) == set() and vp(flip(palm), False) == set())
q = palm.copy(); q[20] = [270, -5]
check("画像の外の点は見えない", vp(q) == {20})
q = palm.copy(); q[8] = q[11] + [3, 0]                                            # 人差し指の先が中指の第 1 関節に重なる
check("ほかの指に重なった点は、重ねられた側もいっしょに外す", {8, 11} <= vp(q) and not {5, 9, 13, 17, 0} & vp(q))
check("拳の正面：付け根だけが確実に見えている", {0, 1, 7, 8, 11, 12, 15, 16, 19, 20} <= vp(at(fist, 350)) and not {5, 9, 13, 17} & vp(at(fist, 350)))
back = flip(palm)                                                                # 右手の甲側。指を向こうへ折る
for f in range(4):
    back[5 + 4 * f:9 + 4 * f, 1] = [320, 275, 290, 310]
check("手の甲側で折った指：先の 2 点は裏、付け根は見えている", {7, 8, 11, 12, 15, 16, 19, 20} <= vp(back) and not {0, 5, 9, 13, 17} & vp(back))

for f in range(4):
    back[8 + 4 * f, 1] = 318                                                     # 指先が付け根の真裏に来ても
check("手の甲側では、指先が真裏に来ても付け根は見えている", not {5, 9, 13, 17} & vp(back))

q = back.copy(); q[1] = (q[0] + q[5] + q[17]) / 3                                 # 親指の付け根が、手のひらの真裏にある
check("手の甲側：手のひらの裏に回った親指の付け根は見えない", 1 in vp(q) and 1 not in vp(at(palm, 400)))

# ------------------------------------------------------------------ A5 の検査
print("A5 の検査")
Y = np.c_[rng.uniform(-120, 120, 1500), rng.uniform(-80, 80, 1500), rng.uniform(300, 500, 1500)]
R0, t0 = pr.R5.T, -pr.R5.T @ pr.T5
sec = np.sort(rng.uniform(0, 100, 1500))
U = project_color_points(Y, R0, t0, pr) + rng.normal(0, 3, (1500, 2))
g = judge(Y, U, sec, pr)
check("位置関係が同じなら合格", g["ok"], f"{g['offset_px']} 画素")
rot = np.radians([-3.5, -0.5, -1.0])
U = project_color_points(Y, rodrigues(rot) @ R0, t0, pr) + rng.normal(0, 3, (1500, 2))
U[:150] += rng.uniform(-200, 200, (150, 2))                                      # 1 割は対応の誤り
g = judge(Y, U, sec, pr)
check("3.5° ずれたら不合格にし、回転を 0.1° 以内で取り戻す", not g["ok"] and np.abs(np.array(g["rotation_fix_deg"]) - np.degrees(rot)).max() < 0.1, f"{g['rotation_fix_deg']}")
Rn, Tn = g["_R"], g["_T"]
Xw = rng.uniform(-100, 100, (5, 3)) + [0, 0, 400]
check("書き出す R・T は X_color = R·X_web + T の向き", np.allclose(((Xw @ Rn.T + Tn) @ (rodrigues(np.radians(g["rotation_fix_deg"])) @ R0).T) + t0, Xw, atol=0.05))
U = project_color_points(Y, rodrigues(np.radians([0.5, 0, 0])) @ R0, t0, pr) + rng.normal(0, 3, (1500, 2))
check("0.5° のずれも見つける", not judge(Y, U, sec, pr)["ok"])

print(f"\ndataset：{n_ok} / {n_ok + n_ng} 件が通った")
sys.exit(1 if n_ng else 0)
