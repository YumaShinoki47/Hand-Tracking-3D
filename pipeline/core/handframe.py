"""HandFrame と DepthEstimate の検証（spec/handframe.md 第 3・4 節）。simulator/core/handFrame.js と対。"""
from __future__ import annotations

import math

N_LANDMARKS = 21
CALIB_WIDTH = 640
CALIB_HEIGHT = 480
DEPTH_SOURCES = ('model', 'geometric', 'constant', 'sensor')


class HandFrameError(ValueError):
    """仕様を満たさない HandFrame / DepthEstimate。生成を失敗させる。"""


def _finite(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def validate_hand_frame(hf: dict, calib_size=(CALIB_WIDTH, CALIB_HEIGHT)) -> list[str]:
    """失敗なら HandFrameError。通れば警告の一覧（空でもよい）を返す。"""
    if not _finite(hf.get('timestampMs')):
        raise HandFrameError('timestampMs が有限の数でない')
    if (hf.get('width'), hf.get('height')) != tuple(calib_size):
        raise HandFrameError(f"解像度 {hf.get('width')}×{hf.get('height')} が較正時の "
                             f'{calib_size[0]}×{calib_size[1]} と一致しない')
    k = hf.get('intrinsics')
    if not isinstance(k, dict) or not all(_finite(k.get(n)) for n in ('fx', 'fy', 'cx', 'cy')):
        raise HandFrameError('intrinsics の fx・fy・cx・cy が有限の数でない')
    if not (k['fx'] > 0 and k['fy'] > 0):
        raise HandFrameError('intrinsics の fx・fy が正でない')
    dist = k.get('dist')
    if not isinstance(dist, list) or len(dist) != 5 or not all(_finite(d) for d in dist):
        raise HandFrameError('intrinsics.dist が有限の数 5 つでない')
    if hf.get('handedness') not in ('Left', 'Right'):
        raise HandFrameError('handedness が "Left" / "Right" でない')
    if not (_finite(hf.get('handednessScore')) and 0 <= hf['handednessScore'] <= 1):
        raise HandFrameError('handednessScore が 0〜1 の数でない')
    lm = hf.get('landmarks')
    if not isinstance(lm, list) or len(lm) != N_LANDMARKS:
        raise HandFrameError('landmarks の長さが 21 でない')
    if not all(isinstance(p, dict) and _finite(p.get('x')) and _finite(p.get('y')) for p in lm):
        raise HandFrameError('landmarks に有限でない値がある')
    wl = hf.get('worldLandmarks')
    if wl is not None:
        if not isinstance(wl, list) or len(wl) != N_LANDMARKS:
            raise HandFrameError('worldLandmarks が null でも長さ 21 でもない')
        if not all(isinstance(p, dict) and all(_finite(p.get(c)) for c in 'xyz') for p in wl):
            raise HandFrameError('worldLandmarks に有限でない値がある')
    out = sum(1 for p in lm if not (0 <= p['x'] <= 1 and 0 <= p['y'] <= 1))
    return [f'landmarks の {out} 点が 0〜1 の範囲外'] if out else []


def validate_depth_estimate(de: dict, hf: dict) -> None:
    """失敗なら HandFrameError。"""
    if de.get('timestampMs') != hf.get('timestampMs'):
        raise HandFrameError('DepthEstimate の timestampMs が HandFrame と一致しない')
    if de.get('source') not in DEPTH_SOURCES:
        raise HandFrameError('source が不正')
    if not (_finite(de.get('wristDepthMm')) and de['wristDepthMm'] > 0):
        raise HandFrameError('wristDepthMm が正の有限の数でない')
    valid = de.get('valid')
    if not isinstance(valid, list) or len(valid) != N_LANDMARKS or not all(isinstance(v, bool) for v in valid):
        raise HandFrameError('valid が真偽値 21 個でない')
    per = de.get('perLandmarkDepthMm')
    if per is not None:
        if not isinstance(per, list) or len(per) != N_LANDMARKS or not all(_finite(z) for z in per):
            raise HandFrameError('perLandmarkDepthMm が null でも有限の数 21 個でもない')
