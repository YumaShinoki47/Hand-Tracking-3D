"""spec/vectors/ のテストベクタを作る。

    python spec/vectors/make_vectors.py      （リポジトリの根で）

期待値の出どころ（どの期待値も、検証される側の実装を写したものにしない）：

- **厳密な合成**（kind = "frame" の多く）：実際の MediaPipe の手の形（source_hands.json）を、決めた姿勢で
  置き、内蔵カメラの歪みモデル（A1）を順方向に掛けて landmarks を作る。正解の姿勢が分かっているので、
  正規化座標・Z_pnp・3 次元位置の期待値は閉じた式で出る。歪みの除去は OpenCV の undistortPoints でも検算する
- **実際の手（雑音あり）**：Z_pnp の期待値は参照実装（pipeline/core/sqpnp.py）で作り、OpenCV の SQPnP と
  突き合わせる（SQPnP の目的関数で OpenCV より悪くないこと）。正規化座標は構成から厳密に分かる
- **判定の系列**（kind = "sequence"、"region"）：期待値を手で書いた
- **蓋が開口部を覆っているか**（kind = "lid"）：蓋の中心の 3 次元位置を先に決め、歪みを順方向に掛けて
  画像上の位置を作る。期待値（3 次元位置と真偽）は決めた位置から閉じた式で出る
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'pipeline'))
from core.sqpnp import solve_sqpnp  # noqa: E402  雑音ありの Z_pnp の期待値にだけ使う

CAL = json.loads((ROOT / 'calib' / 'webcam_intrinsics.json').read_text(encoding='utf-8'))
W, H = CAL['image_width'], CAL['image_height']
K = np.array(CAL['K'])
DIST = list(CAL['dist'])
INTR = {'fx': K[0, 0], 'fy': K[1, 1], 'cx': K[0, 2], 'cy': K[1, 2], 'dist': DIST}
SRC = json.loads((OUT / 'source_hands.json').read_text(encoding='utf-8'))
TOL = {'normalized': 1e-9, 'modelInput': 1e-9, 'zPnpMm': 1e-5, 'positionsMm': 1e-5, 'palm2d': 1e-12}
PALM = [0, 5, 9, 13, 17]


# ---------------------------------------------------------------- 幾何の道具

def distort(xn, yn):
    """OpenCV の 5 係数モデル（順方向）。理想ピンホールの正規化座標 → 歪んだ正規化座標。"""
    k1, k2, p1, p2, k3 = DIST
    r2 = xn * xn + yn * yn
    radial = 1 + k1 * r2 + k2 * r2 ** 2 + k3 * r2 ** 3
    xd = xn * radial + 2 * p1 * xn * yn + p2 * (r2 + 2 * xn * xn)
    yd = yn * radial + p1 * (r2 + 2 * yn * yn) + 2 * p2 * xn * yn
    return xd, yd


def landmarks_from_normalized(norm):
    """理想ピンホールの正規化座標 → MediaPipe の landmarks（0〜1、画素の端が基準）。"""
    out = []
    for xn, yn in norm:
        xd, yd = distort(xn, yn)
        u = K[0, 0] * xd + K[0, 2]
        v = K[1, 1] * yd + K[1, 2]
        out.append({'x': (u + 0.5) / W, 'y': (v + 0.5) / H})
    return out


def check_undistort(lm, norm):
    """歪みの除去を OpenCV でも検算する（期待値の出どころを独立に確かめる）。"""
    px = np.array([[p['x'] * W - 0.5, p['y'] * H - 0.5] for p in lm])
    cv = cv2.undistortPoints(px.reshape(-1, 1, 2), K, np.array(DIST)).reshape(-1, 2)
    d = np.abs(cv - np.array(norm)).max()
    assert d < 1e-9, f'OpenCV の undistortPoints と {d:.2e} 食い違う'


def rot_axis(axis, deg):
    v, _ = cv2.Rodrigues(np.array(axis, float) / np.linalg.norm(axis) * math.radians(deg))
    return v


def facing_rotation(world):
    """手の面がカメラに正対し、指が画像の上を向く回転。"""
    w = np.array(world)
    up = w[9] - w[0]
    up /= np.linalg.norm(up)
    n = np.cross(w[5] - w[0], w[17] - w[0])
    n -= (n @ up) * up
    n /= np.linalg.norm(n)
    src = np.stack([up, n, np.cross(up, n)])               # 手の座標の 3 軸
    dst = np.stack([[0, -1, 0], [0, 0, -1], np.cross([0, -1, 0], [0, 0, -1])])
    return dst.T @ src


def world_dicts(world):
    return [{'x': p[0], 'y': p[1], 'z': p[2]} for p in world]


def hand_frame(ts, label, lm, world, width=W, height=H):
    return {'timestampMs': ts, 'width': width, 'height': height, 'intrinsics': INTR,
            'handedness': label, 'handednessScore': 0.98, 'landmarks': lm,
            'worldLandmarks': None if world is None else world_dicts(world)}


def model_depth(ts, wrist):
    return {'timestampMs': ts, 'wristDepthMm': wrist, 'source': 'model',
            'perLandmarkDepthMm': None, 'valid': [True] * 21}


def model_input_of(norm, label):
    s = -1.0 if label == 'Left' else 1.0
    return [v for xn, yn in norm for v in (s * xn, yn)]


def palm2d(lm):
    return [sum(lm[i]['x'] for i in PALM) / 5, sum(lm[i]['y'] for i in PALM) / 5]


def palm3d(pos):
    if any(pos[i] is None for i in PALM):
        return None
    return [sum(pos[i][c] for i in PALM) / 5 for c in range(3)]


def lst(a):
    return [float(x) for x in a]


# ---------------------------------------------------------------- frame：厳密な合成

BASE = np.array(SRC['hands'][0]['worldLandmarksMm'])


def exact_case(vid, desc, label, world, R, wrist_at, surface=0.97):
    """world を R で回し、手首が wrist_at に来るように置く。期待値は閉じた式。"""
    t = np.array(wrist_at, float) - R @ world[0]
    P = world @ R.T + t
    assert (P[:, 2] > 0).all()
    norm = [(p[0] / p[2], p[1] / p[2]) for p in P]
    lm = landmarks_from_normalized(norm)
    check_undistort(lm, norm)
    ts = 1766000000000.0 + int(vid[:3])
    hf = hand_frame(ts, label, lm, world.tolist())
    de = model_depth(ts, surface * P[0, 2])
    pos = [lst(surface * p) for p in P]                    # Z_i = s·P_i.z、X_i = xn_i·Z_i = s·P_i.x
    warnings = sum(1 for p in lm if not (0 <= p['x'] <= 1 and 0 <= p['y'] <= 1))
    return {
        'id': vid, 'kind': 'frame', 'description': desc,
        'input': {'handFrame': hf, 'depthEstimate': de},
        'expected': {
            'validation': {'ok': True, 'warningCount': warnings},
            'normalized': [list(p) for p in norm],
            'modelInput': model_input_of(norm, label),
            'zPnp': float(P[0, 2]),
            'positions3d': {'positions': pos, 'valid': [True] * 21},
            'palmCenter2d': palm2d(lm),
            'palmCenter3d': palm3d(pos),
        },
        'tolerance': TOL,
    }


R_FACE = facing_rotation(BASE)
LEFT = BASE * np.array([-1.0, 1.0, 1.0])                   # 左手の形（x を反転）
FLAT = BASE * np.array([1.0, 1.0, 0.0])                    # 平らな手（z を潰す）

vectors = [
    exact_case('001-right-center', '右手。手の面がカメラに正対し、画像の中央、手首の深度 400 mm。雑音なしの合成なので、Z_pnp は正解の姿勢の手首の深度に一致するはず',
               'Right', BASE, R_FACE, [0.0, 40.0, 400.0]),
    exact_case('002-left-mirrored', '左手（右手の形の x を反転）。画像の左寄り。modelInput は xn の符号が反転し、3 次元位置は反転しない',
               'Left', LEFT, facing_rotation(LEFT), [-60.0, 40.0, 420.0]),
    exact_case('003-near-image-corner', '画像の右下の隅の近く（歪みが大きい）。歪みの除去が効いていないと正規化座標が数画素ずれる',
               'Right', BASE, R_FACE, [95.0, 150.0, 330.0]),
    exact_case('004-sideways', '手が横を向いた姿勢（正対から縦軸まわりに 75°）。深度方向の広がりが手長に近く、s の掛け方の誤りが大きく出る',
               'Right', BASE, rot_axis([0, 1, 0], 75) @ R_FACE, [-20.0, 40.0, 450.0]),
    exact_case('005-flat-hand-facing', '平らな手（worldLandmarks の z を 0 にした）が正対。Z_pnp が悪条件になる姿勢。雑音なしなら正解に一致するはず',
               'Right', FLAT, facing_rotation(FLAT), [10.0, 30.0, 380.0]),
    exact_case('006-tilted-far', '奥（作業域の端 500 mm）で前後に 40° 傾いた手',
               'Right', BASE, rot_axis([1, 0, 0], 40) @ R_FACE, [30.0, 60.0, 500.0]),
]

# 一部が画面外（警告だけで計算は進む）
v = exact_case('007-partly-outside', '手の一部が画像の右端からはみ出す。landmarks の 0〜1 の範囲外は警告だけで、計算は進む（第 3 節「検証」）',
               'Right', BASE, R_FACE, [170.0, 40.0, 360.0])
assert v['expected']['validation']['warningCount'] > 0
vectors.append(v)

# ---------------------------------------------------------------- frame：実際の手（雑音あり）


def real_case(vid, desc, src, wrist):
    world = np.array(src['worldLandmarksMm'])
    norm = [tuple(p) for p in src['normalizedImage']]
    lm = landmarks_from_normalized(norm)
    check_undistort(lm, norm)
    R, t = solve_sqpnp(world, np.array(norm))
    P = world @ R.T + t

    def alg(R_, t_):
        Q = world @ np.asarray(R_).T + np.asarray(t_)
        n = np.array(norm)
        return float(np.sum((Q[:, 0] - n[:, 0] * Q[:, 2]) ** 2 + (Q[:, 1] - n[:, 1] * Q[:, 2]) ** 2))
    cv_R, cv_t = src['opencvSqpnp']['R'], src['opencvSqpnp']['t']
    ours, theirs = alg(R, t), alg(cv_R, cv_t)
    assert ours <= theirs + 1e-6, (ours, theirs)
    ts = 1766000000000.0 + int(vid[:3])
    hf = hand_frame(ts, 'Right', lm, world.tolist())
    s = wrist / P[0, 2]
    pos = [lst([norm[i][0] * s * P[i, 2], norm[i][1] * s * P[i, 2], s * P[i, 2]]) for i in range(21)]
    note = (f'参照実装の Z_pnp = {P[0, 2]:.4f} mm、OpenCV の SQPnP = {cv_t[2] + (np.asarray(cv_R) @ world[0])[2]:.4f} mm。'
            f'SQPnP の目的関数：参照実装 {ours:.4f}、OpenCV {theirs:.4f}')
    return {
        'id': vid, 'kind': 'frame', 'description': desc + '。' + note,
        'input': {'handFrame': hf, 'depthEstimate': model_depth(ts, wrist)},
        'expected': {
            'validation': {'ok': True, 'warningCount': sum(1 for p in lm if not (0 <= p['x'] <= 1 and 0 <= p['y'] <= 1))},
            'normalized': [list(p) for p in norm],
            'modelInput': model_input_of(norm, 'Right'),
            'zPnp': float(P[0, 2]),
            'positions3d': {'positions': pos, 'valid': [True] * 21},
            'palmCenter2d': palm2d(lm),
            'palmCenter3d': palm3d(pos),
        },
        'tolerance': TOL,
    }


vectors.append(real_case('008-real-typical', f"実際の MediaPipe の出力（D405 カラー、blob {SRC['hands'][0]['blob']}）。再投影の残差が全体の中央値の手",
                         SRC['hands'][0], 300.0))
vectors.append(real_case('009-real-opencv-suboptimal', f"実際の MediaPipe の出力（blob {SRC['hands'][1]['blob']}）。OpenCV の SQPnP が目的関数で約 3 倍悪い解を返す手（第 6.3 節）",
                         SRC['hands'][1], 280.0))

# ---------------------------------------------------------------- frame：深度の欠測・null・失敗

base = vectors[0]
hf0 = json.loads(json.dumps(base['input']['handFrame']))
norm0 = base['expected']['normalized']
P0z = [p[2] / 0.97 for p in base['expected']['positions3d']['positions']]
sensor_z = [z - 10.0 for z in P0z]                           # 表面は関節の中心より 10 mm 手前、とした
valid = [True] * 21
for i in (4, 8, 13):                                         # 指先 2 つと、手のひらの 5 点のうちの 1 つ
    valid[i] = False
hf_s = dict(hf0, timestampMs=hf0['timestampMs'] + 100)
pos_s = [lst([norm0[i][0] * sensor_z[i], norm0[i][1] * sensor_z[i], sensor_z[i]]) if valid[i] else None for i in range(21)]
vectors.append({
    'id': '010-sensor-partially-invalid', 'kind': 'frame',
    'description': '深度センサが出所で、3 点が欠測（valid が false）。欠測の点は null。手のひらの 5 点の 1 つ（13）が欠けるので、3 次元の手のひら中心は null（第 6.5 節）',
    'input': {'handFrame': hf_s, 'depthEstimate': {'timestampMs': hf_s['timestampMs'], 'wristDepthMm': sensor_z[0], 'source': 'sensor',
                                                    'perLandmarkDepthMm': [z if valid[i] else 0.0 for i, z in enumerate(sensor_z)], 'valid': valid}},
    'expected': {'validation': {'ok': True, 'warningCount': 0}, 'positions3d': {'positions': pos_s, 'valid': valid}, 'palmCenter3d': None},
    'tolerance': TOL,
})

hf_n = dict(hf0, timestampMs=hf0['timestampMs'] + 200, worldLandmarks=None)
vectors.append({
    'id': '011-world-null', 'kind': 'frame',
    'description': 'worldLandmarks が null。モデルが手首深度だけを与えても 21 点の深度を導けないので、全点が無効（第 6.4 節）',
    'input': {'handFrame': hf_n, 'depthEstimate': model_depth(hf_n['timestampMs'], 390.0)},
    'expected': {'validation': {'ok': True, 'warningCount': 0}, 'zPnp': None,
                 'positions3d': {'positions': [None] * 21, 'valid': [False] * 21}, 'palmCenter3d': None},
    'tolerance': TOL,
})

for vid, desc, hf_bad, de_bad in [
    ('012-resolution-mismatch', '解像度が較正時（640 × 480）と違う。失敗させる（内部パラメータが当てはまらない）',
     dict(hf0, width=1280, height=720), None),
    ('013-non-finite-landmark', 'landmarks に数でない値（null）がある。失敗させる',
     dict(hf0, landmarks=[{'x': None, 'y': 0.5}] + hf0['landmarks'][1:]), None),
    ('014-depth-timestamp-mismatch', 'DepthEstimate の時刻が HandFrame と違う。失敗させる',
     hf0, model_depth(hf0['timestampMs'] + 1, 390.0)),
]:
    vectors.append({'id': vid, 'kind': 'frame', 'description': desc,
                    'input': {'handFrame': hf_bad, 'depthEstimate': de_bad},
                    'expected': {'validation': {'ok': False}}, 'tolerance': TOL})

# ---------------------------------------------------------------- region：汚染領域の幾何（手で書いた期待値）

A = {'id': 'A', 'Xc': 0.0, 'Yc': 100.0, 'Zc': 400.0, 'lidClosed': False}
pts = [
    ([0.0, 0.0, 400.0], True, True, '開口部の真上'),
    ([27.0, 0.0, 436.0], True, True, '水平距離ちょうど 45 mm（27² + 36² = 45²）。境界上は内側'),
    ([27.000001, 0.0, 436.0], True, False, '境界のわずかに外'),
    ([0.0, 100.0, 400.0], True, True, '開口部の高さちょうど（Y = Yc）。内側'),
    ([0.0, 100.000001, 400.0], True, False, '開口部よりわずかに下（+Y が下）'),
    ([0.0, -1000.0, 400.0], True, True, '1 m 上。高さの上限はない'),
    ([44.9, 50.0, 400.0], True, True, '縁の内側'),
    ([0.0, 0.0, 400.0], False, False, '内側の位置だが valid が false。判定から除く'),
    ([60.0, 0.0, 400.0], True, False, '水平に 60 mm 外'),
]
positions = [p for p, _, _, _ in pts] + [[300.0, 0.0, 400.0]] * (21 - len(pts))
vectors.append({
    'id': '015-region-geometry', 'kind': 'region',
    'description': '汚染領域（半径 45 mm の鉛直円柱、高さの上限なし）の内外と境界（第 7.1 節）。' + ' / '.join(f'{i}: {d}' for i, (_, _, _, d) in enumerate(pts)),
    'input': {'positions': positions, 'valid': [v for _, v, _, _ in pts] + [True] * (21 - len(pts)), 'container': A},
    'expected': {'insideLandmarks': [i for i, (_, _, inside, _) in enumerate(pts) if inside]},
})

# ---------------------------------------------------------------- sequence：侵入イベント（手で書いた期待値）

CA = {'id': 'A', 'Xc': 0.0, 'Yc': 100.0, 'Zc': 400.0}
CB = {'id': 'B', 'Xc': 150.0, 'Yc': 100.0, 'Zc': 450.0}
IN_A, IN_B, AWAY = [0.0, 0.0, 400.0], [150.0, 0.0, 450.0], [-200.0, 0.0, 400.0]


def hand(label, pt, valid=True):
    return {'handedness': label, 'positions': [pt] * 21, 'valid': [valid] * 21}


def seq(vid, desc, steps, events, inside, lids=None):
    """steps：フレームごとの手の一覧。inside：フレームごとの {容器: 侵入あり}。"""
    frames = []
    for i, hands in enumerate(steps):
        lid = (lids[i] if lids else {})
        frames.append({'timestampMs': 1000 + 33 * i, 'hands': hands,
                       'containers': [dict(CA, lidClosed=lid.get('A', False)), dict(CB, lidClosed=lid.get('B', False))]})
    assert len(inside) == len(frames)
    return {'id': vid, 'kind': 'sequence', 'description': desc, 'params': {'k': 3, 'lostTimeoutMs': 500},
            'frames': frames, 'expected': {'inside': inside, 'events': events}}


def t(i):
    return 1000 + 33 * i


R_ = 'Right'
vectors += [
    seq('016-enter-chatter-exit', '入る → 1 フレームだけ出る → 戻る → 3 フレーム出る。境界のちらつきでイベントが割れず 1 件。終了は連続 3 フレームの最初の時刻',
        [[hand(R_, AWAY)], [hand(R_, IN_A)], [hand(R_, AWAY)], [hand(R_, IN_A)], [hand(R_, AWAY)], [hand(R_, AWAY)], [hand(R_, AWAY)], [hand(R_, AWAY)]],
        [{'containerId': 'A', 'startMs': t(1), 'endMs': t(4), 'endReason': 'exit'}],
        [{'A': False, 'B': False}, {'A': True, 'B': False}, {'A': False, 'B': False}, {'A': True, 'B': False}] + [{'A': False, 'B': False}] * 4),
    seq('017-lost-short', '入る → 手を 462 ms 見失う → 戻る → 出る。見失いが 500 ms 未満なので 1 件のまま',
        [[hand(R_, IN_A)]] + [[]] * 14 + [[hand(R_, IN_A)], [hand(R_, AWAY)], [hand(R_, AWAY)], [hand(R_, AWAY)]],
        [{'containerId': 'A', 'startMs': t(0), 'endMs': t(16), 'endReason': 'exit'}],
        [{'A': True, 'B': False}] + [{'A': False, 'B': False}] * 14 + [{'A': True, 'B': False}] + [{'A': False, 'B': False}] * 3),
    seq('018-lost-long', '入る → 見失いが 528 ms 続く → 最後に観測した時刻でイベントを終える（lost）→ 再び入ると 2 件目。収録の終わりで 2 件目を打ち切る（end）',
        [[hand(R_, IN_A)]] + [[]] * 16 + [[hand(R_, IN_A)]],
        [{'containerId': 'A', 'startMs': t(0), 'endMs': t(0), 'endReason': 'lost'},
         {'containerId': 'A', 'startMs': t(17), 'endMs': t(17), 'endReason': 'end'}],
        [{'A': True, 'B': False}] + [{'A': False, 'B': False}] * 16 + [{'A': True, 'B': False}]),
    seq('019-lost-during-exit', '入る → 出る → 見失う → 出る → 出る。見失ったフレームは k に数えず、リセットもしない。終了は最初に出たフレームの時刻',
        [[hand(R_, IN_A)], [hand(R_, AWAY)], [], [hand(R_, AWAY)], [hand(R_, AWAY)]],
        [{'containerId': 'A', 'startMs': t(0), 'endMs': t(1), 'endReason': 'exit'}],
        [{'A': True, 'B': False}] + [{'A': False, 'B': False}] * 4),
    seq('020-invalid-hand-is-lost', '入る → 手は検出されたが有効なランドマークが 1 つもない（見えていない扱い）→ 戻る → 出る。1 件',
        [[hand(R_, IN_A)], [hand(R_, IN_A, valid=False)], [hand(R_, IN_A)], [hand(R_, AWAY)], [hand(R_, AWAY)], [hand(R_, AWAY)]],
        [{'containerId': 'A', 'startMs': t(0), 'endMs': t(3), 'endReason': 'exit'}],
        [{'A': True, 'B': False}, {'A': False, 'B': False}, {'A': True, 'B': False}] + [{'A': False, 'B': False}] * 3),
    seq('021-two-hands', '右手が入る → 左手も入る → 右手だけ出る（左手が中なので続く）→ 左手を見失う（観測なし）→ 両手とも外 3 フレーム。両手をまとめて 1 件',
        [[hand(R_, IN_A)], [hand(R_, IN_A), hand('Left', IN_A)], [hand(R_, AWAY), hand('Left', IN_A)], [hand(R_, AWAY), hand('Left', IN_A)],
         [hand(R_, AWAY)], [hand(R_, AWAY), hand('Left', AWAY)], [hand(R_, AWAY), hand('Left', AWAY)], [hand(R_, AWAY), hand('Left', AWAY)]],
        [{'containerId': 'A', 'startMs': t(0), 'endMs': t(5), 'endReason': 'exit'}],
        [{'A': True, 'B': False}] * 4 + [{'A': False, 'B': False}] * 4),
    seq('022-lid', '入る → 侵入中に蓋が閉じる（lid で終える）→ 閉じている間は数えない → 手が中にあるまま蓋が開く（その時点で 2 件目が始まる）→ 出る',
        [[hand(R_, IN_A)], [hand(R_, IN_A)], [hand(R_, IN_A)], [hand(R_, IN_A)], [hand(R_, IN_A)], [hand(R_, AWAY)], [hand(R_, AWAY)], [hand(R_, AWAY)]],
        [{'containerId': 'A', 'startMs': t(0), 'endMs': t(2), 'endReason': 'lid'},
         {'containerId': 'A', 'startMs': t(4), 'endMs': t(5), 'endReason': 'exit'}],
        [{'A': True, 'B': False}, {'A': True, 'B': False}, {'A': False, 'B': False}, {'A': False, 'B': False}, {'A': True, 'B': False}] + [{'A': False, 'B': False}] * 3,
        lids=[{}, {}, {'A': True}, {'A': True}, {}, {}, {}, {}]),
    seq('023-two-containers', '容器 A に入る → B へ移る（A は 3 フレーム後に終わる）→ B に入ったまま収録が終わる（end）。容器は独立に数える',
        [[hand(R_, IN_A)], [hand(R_, IN_B)], [hand(R_, IN_B)], [hand(R_, IN_B)]],
        [{'containerId': 'A', 'startMs': t(0), 'endMs': t(1), 'endReason': 'exit'},
         {'containerId': 'B', 'startMs': t(1), 'endMs': t(3), 'endReason': 'end'}],
        [{'A': True, 'B': False}] + [{'A': False, 'B': True}] * 3),
]

# ---------------------------------------------------------------- lid：持たれた蓋が開口部を覆っているか（第 7.4 節）

CL = {'id': 'A', 'Xc': 0.0, 'Yc': 100.0, 'Zc': 400.0}


def palm_hand(label, palm, valid=True):
    """21 点すべてを同じ位置に置いた手。手のひら中心はその位置そのもの。"""
    v = [valid] * 21 if isinstance(valid, bool) else valid
    return {'handedness': label, 'positions': [list(palm)] * 21, 'valid': v}


def lid_case(vid, desc, lid, hands, expected_closed, lid3d=None):
    """lid3d：持たれた蓋の中心の 3 次元位置（その Z は持っている手の手のひら中心の深度）。画像上の位置はここから作る。"""
    lid = dict(lid)
    if lid3d is not None:
        xn, yn = lid3d[0] / lid3d[2], lid3d[1] / lid3d[2]
        img = landmarks_from_normalized([(xn, yn)])
        check_undistort(img, [(xn, yn)])
        lid.update(x=img[0]['x'], y=img[0]['y'])
    elif lid['placement'] == 'held':
        lid.update(x=0.5, y=0.5)
    expected_pos = None if (lid3d is None or expected_closed is None) else [float(c) for c in lid3d]
    return {'id': vid, 'kind': 'lid', 'description': desc,
            'input': {'lid': lid, 'hands': hands, 'container': CL, 'intrinsics': INTR, 'width': W, 'height': H},
            'expected': {'lidPosition3d': expected_pos, 'lidClosed': expected_closed}, 'tolerance': TOL}


HELD_L = {'placement': 'held', 'heldBy': 'Left'}
vectors += [
    lid_case('024-lid-on-placed', '蓋が容器に載っている（on）。手が無くても閉じている',
             {'placement': 'on', 'heldBy': None, 'x': None, 'y': None}, [], True),
    lid_case('025-lid-placed', '蓋が置き場所にある（placed）。手が開口部の真上にあっても開いている',
             {'placement': 'placed', 'heldBy': None, 'x': None, 'y': None}, [palm_hand('Left', [0.0, 30.0, 400.0])], False),
    lid_case('026-lid-held-over', '持った蓋の中心が軸から水平に 20 mm（覆っている）。手のひら中心は軸から 80 mm で円柱の外。'
             '判定に使うのは手ではなく蓋の位置',
             HELD_L, [palm_hand('Left', [-80.0, 30.0, 400.0])], True, lid3d=[20.0, 30.0, 400.0]),
    lid_case('027-lid-held-beside', '持った蓋の中心が軸から水平に 60 mm（覆っていない）。手のひら中心は開口部の真上',
             HELD_L, [palm_hand('Left', [0.0, 30.0, 400.0])], False, lid3d=[60.0, 30.0, 400.0]),
    lid_case('028-lid-2d-overlap-other-depth', '画像上では蓋が開口部の真上（400 mm の軸上の点と同じ画素）にあるが、持っている手は 300 mm。'
             '蓋は 100 mm 手前にあり覆っていない。2 次元の重なりで判定すると誤って閉じていることになる',
             HELD_L, [palm_hand('Left', [0.0, 0.0, 300.0])], False, lid3d=[0.0, 0.0, 300.0]),
    lid_case('029-lid-below-opening', '蓋の中心が軸上だが開口部より 20 mm 下（+Y が下）。覆っていない',
             HELD_L, [palm_hand('Left', [0.0, 120.0, 400.0])], False, lid3d=[0.0, 120.0, 400.0]),
    lid_case('030-lid-near-edge', '蓋の中心が軸から水平に 44 mm（内側）',
             HELD_L, [palm_hand('Left', [44.0, 30.0, 400.0])], True, lid3d=[44.0, 30.0, 400.0]),
    lid_case('031-lid-past-edge', '蓋の中心が軸から水平に 46 mm（外側）',
             HELD_L, [palm_hand('Left', [46.0, 30.0, 400.0])], False, lid3d=[46.0, 30.0, 400.0]),
    lid_case('032-lid-holder-absent', '蓋を持っているのは左手だが、そのフレームに左手が無い。分からない（null）',
             HELD_L, [palm_hand('Right', [0.0, 30.0, 400.0])], None, lid3d=[0.0, 30.0, 400.0]),
    lid_case('033-lid-holder-palm-invalid', '左手はあるが、手のひら中心の 5 点のうち 1 つ（ランドマーク 13）の深度が無効。分からない（null）',
             HELD_L, [palm_hand('Left', [0.0, 30.0, 400.0], valid=[i != 13 for i in range(21)])], None, lid3d=[0.0, 30.0, 400.0]),
    lid_case('034-lid-two-holders', '左手のラベルが 2 つ出た（取り違え）。手のひら中心が蓋の位置に画像上で近い手（2 つ目、400 mm）を採る。'
             '1 つ目（450 mm、画像上で遠い）を採ると、蓋は 450 mm になり覆っていないことになる',
             HELD_L, [palm_hand('Left', [-150.0, 30.0, 450.0]), palm_hand('Left', [10.0, 30.0, 400.0])], True, lid3d=[0.0, 30.0, 400.0]),
]

vectors.append(
    seq('035-lid-unknown-holds', '蓋の状態が分からない（null）フレームは直前の値を保つ。閉 → 不明（閉のまま、侵入なし）→ 開（侵入が始まる）→ 不明（開のまま続く）'
        '→ 閉（lid で終える）→ 不明。容器 B は最初から不明で、閉じているとみなす（手が B に入っても数えない）',
        [[hand(R_, IN_A)], [hand(R_, IN_A)], [hand(R_, IN_A)], [hand(R_, IN_A)], [hand(R_, IN_A)], [hand(R_, IN_B)]],
        [{'containerId': 'A', 'startMs': t(2), 'endMs': t(4), 'endReason': 'lid'}],
        [{'A': False, 'B': False}, {'A': False, 'B': False}, {'A': True, 'B': False}, {'A': True, 'B': False},
         {'A': False, 'B': False}, {'A': False, 'B': False}],
        lids=[{'A': True, 'B': None}, {'A': None, 'B': None}, {'A': False, 'B': None}, {'A': None, 'B': None},
              {'A': True, 'B': None}, {'A': None, 'B': None}]))

# ---------------------------------------------------------------- 書き出し

for old in OUT.glob('[0-9][0-9][0-9]-*.json'):
    old.unlink()
# 幾何的な手首深度（第 6.6 節）。L_mp は worldLandmarks から直接、Z_pnp は上で独立に作った期待値
for v in vectors:
    e = v.get('expected', {})
    if v['kind'] == 'frame' and isinstance(e.get('zPnp'), float):
        w = np.array([[p['x'], p['y'], p['z']] for p in v['input']['handFrame']['worldLandmarks']])
        L = float(sum(np.linalg.norm(w[b] - w[a]) for a, b in [(0, 9), (9, 10), (10, 11), (11, 12)]))
        e['handLengthMp'] = L
        e['geometricWristDepth'] = {'none': e['zPnp'], '178.0': e['zPnp'] * 178.0 / L, '169.3': e['zPnp'] * 169.3 / L}

# スキーマ（spec/handframe.schema.json）に通るか。解像度の一致と時刻の一致はスキーマで表せないので、
# 012・014 はスキーマには通り、core の検証で落ちる
for v in vectors:
    if v['kind'] == 'frame':
        v['expected']['schemaValid'] = v['expected']['validation']['ok'] or v['id'][:3] in ('012', '014')
for v in vectors:
    (OUT / f"{v['id']}.json").write_text(json.dumps(v, ensure_ascii=False, indent=1), encoding='utf-8')
print(f'{len(vectors)} 件を書き出した：{OUT}')
