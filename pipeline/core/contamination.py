"""コンタミネーション判定（spec/handframe.md 第 7 節）。simulator/core/contamination.js と対。"""
from __future__ import annotations

import math

RADIUS_MM = 45.0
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


class ContaminationCounter:
    """侵入イベントの計数（第 7.3・7.4 節）。容器ごとに独立、両手をまとめて扱う。

    update() を映像フレームごとに 1 回呼ぶ。hands はそのフレームの手（0〜2 個）：
        {'handedness': 'Left' | 'Right', 'positions': [[X,Y,Z] | None] × 21, 'valid': [bool] × 21}
    containers：{'id', 'Xc', 'Yc', 'Zc', 'lidClosed'} の一覧。
    イベント：{'containerId', 'startMs', 'endMs', 'endReason'}。endReason は
        'exit'（連続 k フレームの領域外）/ 'lost'（見失いが lostTimeoutMs 続いた）/
        'lid'（蓋が閉じた）/ 'end'（finish() で打ち切った）
    """

    def __init__(self, k: int = DEFAULT_K, lost_timeout_ms: float = DEFAULT_LOST_TIMEOUT_MS):
        self.k = k
        self.lost_timeout_ms = lost_timeout_ms
        self._state: dict = {}

    def update(self, timestamp_ms: float, hands: list, containers: list) -> dict:
        present = {h['handedness'] for h in hands if any(h['valid'])}
        frame = {}
        started, ended = [], []
        for c in containers:
            cid = c['id']
            st = self._state.get(cid)
            per_hand = [inside_landmarks(h['positions'], h['valid'], c) for h in hands]
            inside_labels = {h['handedness'] for h, ins in zip(hands, per_hand) if ins}
            inside_now = bool(inside_labels) and not c['lidClosed']
            frame[cid] = {'inside': inside_now, 'insideLandmarks': per_hand if not c['lidClosed'] else [[] for _ in hands]}

            if st is None:
                if inside_now:
                    st = {'startMs': timestamp_ms, 'labels': inside_labels, 'lastObservedMs': timestamp_ms,
                          'outsideRun': 0, 'firstOutsideMs': None}
                    self._state[cid] = st
                    started.append({'containerId': cid, 'startMs': timestamp_ms})
                continue

            if c['lidClosed']:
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
