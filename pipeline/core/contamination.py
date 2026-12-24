"""コンタミネーション判定（spec/handframe.md 第 7 節）。simulator/core/contamination.js と対。"""
from __future__ import annotations

import math

from .geometry import palm_center_3d
from .model_input import undistort_point

RADIUS_MM = 45.0
LID_COVER_RADIUS_MM = 45.0     # 持たれた蓋が開口部を覆っているとみなす、軸からの水平距離（第 7.4 節）
DEFAULT_K = 3
DEFAULT_LOST_TIMEOUT_MS = 500.0


def inside_landmarks(positions: list, valid: list, container: dict) -> list[int]:
    """容器の汚染領域（開口部の鉛直上方の円柱、第 7.1 節）に入っている有効なランドマークの番号。"""
    out = []
    for i, p in enumerate(positions):
        if not valid[i] or p is None:
            continue
        dx = p[0] - container['Xc']
        dz = p[2] - container['Zc']
        if math.sqrt(dx * dx + dz * dz) <= RADIUS_MM and p[1] <= container['Yc']:
            out.append(i)
    return out


def lid_position_3d(lid: dict, hands: list, intrinsics: dict, width: int, height: int):
    """持たれた蓋の中心のカメラ座標 [X, Y, Z]（第 7.4 節）。求められなければ None。

    蓋の画像上の位置（lid['x'], lid['y']）を、持っている手（lid['heldBy']）の手のひら中心の深度で 3 次元に戻す。
    同じラベルの手が複数あれば、手のひら中心が蓋の位置に画像上で最も近い手を採る。
    """
    if lid['placement'] != 'held':
        return None
    xn, yn = undistort_point(lid['x'], lid['y'], intrinsics, width, height)
    best, best_d = None, math.inf
    for h in hands:
        if h['handedness'] != lid['heldBy']:
            continue
        pc = palm_center_3d(h['positions'], h['valid'])
        if pc is None:
            continue
        d = math.hypot(pc[0] / pc[2] - xn, pc[1] / pc[2] - yn)
        if d < best_d:
            best, best_d = pc, d
    if best is None:
        return None
    z = best[2]
    return [xn * z, yn * z, z]


def lid_closed(lid: dict, hands: list, container: dict, intrinsics: dict, width: int, height: int):
    """容器の開口部が蓋で覆われているか（第 7.4 節）。True / False、分からなければ None。

    lid：{'placement': 'on' | 'held' | 'placed', 'heldBy': 'Left' | 'Right' | None, 'x', 'y'}。
    'on'（容器に載っている）は True、'placed'（置き場所など、容器の外に置いてある）は False。
    'held' は、蓋の中心が開口部の軸から水平に LID_COVER_RADIUS_MM 以内、かつ開口部の高さ以上にあれば True。
    持っている手が見えない（手のひら中心の 3 次元位置が求まらない）ときは None。
    """
    if lid['placement'] == 'on':
        return True
    if lid['placement'] == 'placed':
        return False
    if lid['placement'] != 'held':
        raise ValueError(f"lid.placement が不正：{lid['placement']!r}")
    p = lid_position_3d(lid, hands, intrinsics, width, height)
    if p is None:
        return None
    return math.hypot(p[0] - container['Xc'], p[2] - container['Zc']) <= LID_COVER_RADIUS_MM and p[1] <= container['Yc']


class ContaminationCounter:
    """侵入イベントの計数（第 7.3・7.4 節）。容器ごとに独立、両手をまとめて扱う。

    update() を映像フレームごとに 1 回呼ぶ。hands はそのフレームの手（0〜2 個）：
        {'handedness': 'Left' | 'Right', 'positions': [[X,Y,Z] | None] × 21, 'valid': [bool] × 21}
    containers：{'id', 'Xc', 'Yc', 'Zc', 'lidClosed'} の一覧。lidClosed は True / False / None。
        None（蓋の状態が分からない。lid_closed() を参照）のときは、その容器の直前の値を保つ。
        最初から分からなければ閉じているとみなす（収録の開始時、蓋は容器に載っている）
    イベント：{'containerId', 'startMs', 'endMs', 'endReason'}。endReason は
        'exit'（連続 k フレームの領域外）/ 'lost'（見失いが lostTimeoutMs 続いた）/
        'lid'（蓋が閉じた）/ 'end'（finish() で打ち切った）
    """

    def __init__(self, k: int = DEFAULT_K, lost_timeout_ms: float = DEFAULT_LOST_TIMEOUT_MS):
        self.k = k
        self.lost_timeout_ms = lost_timeout_ms
        self._state: dict = {}
        self._lid: dict = {}

    def update(self, timestamp_ms: float, hands: list, containers: list) -> dict:
        present = {h['handedness'] for h in hands if any(h['valid'])}
        frame = {}
        started, ended = [], []
        for c in containers:
            cid = c['id']
            st = self._state.get(cid)
            lid = c.get('lidClosed') if c.get('lidClosed') is not None else self._lid.get(cid, True)
            self._lid[cid] = lid
            per_hand = [inside_landmarks(h['positions'], h['valid'], c) for h in hands]
            inside_labels = {h['handedness'] for h, ins in zip(hands, per_hand) if ins}
            inside_now = bool(inside_labels) and not lid
            frame[cid] = {'inside': inside_now, 'lidClosed': lid,
                          'insideLandmarks': per_hand if not lid else [[] for _ in hands]}

            if st is None:
                if inside_now:
                    st = {'startMs': timestamp_ms, 'labels': inside_labels, 'lastObservedMs': timestamp_ms,
                          'outsideRun': 0, 'firstOutsideMs': None}
                    self._state[cid] = st
                    started.append({'containerId': cid, 'startMs': timestamp_ms})
                continue

            if lid:
                ended.append(self._end(cid, timestamp_ms, 'lid'))
            elif inside_now:
                st.update(labels=inside_labels, lastObservedMs=timestamp_ms, outsideRun=0, firstOutsideMs=None)
            elif not st['labels'] <= present:
                # 直前の観測で領域内にあった手が見えない：観測なし。k の数に入れず、リセットもしない
                if timestamp_ms - st['lastObservedMs'] >= self.lost_timeout_ms:
                    ended.append(self._end(cid, st['lastObservedMs'], 'lost'))
            else:
                if st['outsideRun'] == 0:
                    st['firstOutsideMs'] = timestamp_ms
                st['outsideRun'] += 1
                st['lastObservedMs'] = timestamp_ms
                if st['outsideRun'] >= self.k:
                    ended.append(self._end(cid, st['firstOutsideMs'], 'exit'))
        return {'containers': frame, 'started': started, 'ended': ended}

    def finish(self) -> list[dict]:
        """収録の終わり。進行中のイベントを、最後に観測できたフレームの時刻で終える。"""
        return [self._end(cid, st['lastObservedMs'], 'end') for cid, st in list(self._state.items())]

    def _end(self, cid, end_ms, reason) -> dict:
        st = self._state.pop(cid)
        return {'containerId': cid, 'startMs': st['startMs'], 'endMs': end_ms, 'endReason': reason}
