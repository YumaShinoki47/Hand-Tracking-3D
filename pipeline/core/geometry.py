"""3 次元位置（spec/handframe.md 第 6 節）。simulator/core/geometry.js と対。

Z_pnp（第 6.3 節）は幾何的なベースラインと共用する。pipeline/eval は geometric_wrist_depth（第 6.6 節）を呼ぶこと。
"""
from __future__ import annotations

import numpy as np

from .model_input import normalized_landmarks
from .sqpnp import solve_sqpnp

PALM = (0, 5, 9, 13, 17)
HAND_LENGTH_PATH = (0, 9, 10, 11, 12)          # 手首 → 中指の付け根 → 第 2 関節 → 第 1 関節 → 指先
POPULATION_HAND_LENGTH_MM = 178.0              # B2（男女込みの母集団平均）
SEX_HAND_LENGTH_MM = {'male': 183.4, 'female': 169.3}   # B2′


def mean_hand_pose(hf: dict):
    """平均的な手としての姿勢（第 6.3 節）。

    戻り値：{'R': (3,3), 't': (3,), 'points': (21,3)}。points は R·worldLandmarks + t［mm］。
    worldLandmarks が null、解が無い、または手首の深度が 0 以下なら None。
    """
    wl = hf.get('worldLandmarks')
    if wl is None:
        return None
    obj = np.array([[p['x'], p['y'], p['z']] for p in wl], dtype=float)
    img = np.array(normalized_landmarks(hf), dtype=float)
    sol = solve_sqpnp(obj, img)
    if sol is None:
        return None
    R, t = sol
    pts = obj @ R.T + t
    if not pts[0, 2] > 0:
        return None
    return {'R': R, 't': t, 'points': pts}


def z_pnp(hf: dict):
    """平均的な手を仮定した手首の深度［mm］。求まらなければ None。"""
    pose = mean_hand_pose(hf)
    return None if pose is None else float(pose['points'][0, 2])


def hand_length_mp(hf: dict):
    """MediaPipe の手長 L_mp［mm］（第 6.6 節）。worldLandmarks の骨の長さの和 0→9→10→11→12。null なら None。"""
    wl = hf.get('worldLandmarks')
    if wl is None:
        return None
    total = 0.0
    for a, b in zip(HAND_LENGTH_PATH, HAND_LENGTH_PATH[1:]):
        dx = wl[b]['x'] - wl[a]['x']
        dy = wl[b]['y'] - wl[a]['y']
        dz = wl[b]['z'] - wl[a]['z']
        total += (dx * dx + dy * dy + dz * dz) ** 0.5
    return total


def geometric_wrist_depth(hf: dict, assumed_length_mm=None):
    """幾何的な手首深度（第 6.6 節）。Z_pnp × L / L_mp。assumed_length_mm が None なら Z_pnp（B2₀）。"""
    z = z_pnp(hf)
    if z is None or assumed_length_mm is None:
        return z
    return z * assumed_length_mm / hand_length_mp(hf)


def positions_3d(hf: dict, de: dict):
    """カメラ座標の 21 点（第 6.1・6.2 節）。

    戻り値：{'positions': [[X, Y, Z] または None] × 21, 'valid': [bool] × 21}［mm］。
    無効な点は None（NaN を使わない）。
    """
    xy = normalized_landmarks(hf)
    valid = list(de['valid'])
    if de.get('perLandmarkDepthMm') is not None:
        z = [float(v) for v in de['perLandmarkDepthMm']]
    else:
        pose = mean_hand_pose(hf)
        if pose is None:
            return {'positions': [None] * 21, 'valid': [False] * 21}
        s = de['wristDepthMm'] / pose['points'][0, 2]
        z = [float(s * pz) for pz in pose['points'][:, 2]]
    positions, ok = [], []
    for i in range(21):
        if valid[i] and z[i] > 0:
            positions.append([xy[i][0] * z[i], xy[i][1] * z[i], z[i]])
            ok.append(True)
        else:
            positions.append(None)
            ok.append(False)
    return {'positions': positions, 'valid': ok}


def palm_center_2d(hf: dict) -> list[float]:
    """手のひら中心（第 6.5 節）。landmarks の正規化座標（0〜1）の 5 点平均。"""
    lm = hf['landmarks']
    return [sum(lm[i]['x'] for i in PALM) / 5, sum(lm[i]['y'] for i in PALM) / 5]


def palm_center_3d(positions: list, valid: list):
    """手のひら中心（第 6.5 節）。5 点のうち 1 つでも無効なら None。"""
    if not all(valid[i] for i in PALM):
        return None
    return [sum(positions[i][c] for i in PALM) / 5 for c in range(3)]
