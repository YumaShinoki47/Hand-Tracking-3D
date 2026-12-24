// コンタミネーション判定（spec/handframe.md 第 7 節）。pipeline/core/contamination.py と対。

import { palmCenter3d } from './geometry.js';
import { undistortPoint } from './modelInput.js';

export const RADIUS_MM = 45;
export const LID_COVER_RADIUS_MM = 45;   // 持たれた蓋が開口部を覆っているとみなす、軸からの水平距離（第 7.4 節）
export const DEFAULT_K = 3;
export const DEFAULT_LOST_TIMEOUT_MS = 500;

/** 容器の汚染領域（開口部の鉛直上方の円柱、第 7.1 節）に入っている有効なランドマークの番号。 */
export function insideLandmarks(positions, valid, container) {
  const out = [];
  positions.forEach((p, i) => {
    if (!valid[i] || p === null) return;
    const dx = p[0] - container.Xc;
    const dz = p[2] - container.Zc;
    if (Math.sqrt(dx * dx + dz * dz) <= RADIUS_MM && p[1] <= container.Yc) out.push(i);
  });
  return out;
}

/**
 * 持たれた蓋の中心のカメラ座標 [X, Y, Z]（第 7.4 節）。求められなければ null。
 *
 * 蓋の画像上の位置（lid.x, lid.y）を、持っている手（lid.heldBy）の手のひら中心の深度で 3 次元に戻す。
 * 同じラベルの手が複数あれば、手のひら中心が蓋の位置に画像上で最も近い手を採る。
 */
export function lidPosition3d(lid, hands, intrinsics, width, height) {
  if (lid.placement !== 'held') return null;
  const [xn, yn] = undistortPoint(lid.x, lid.y, intrinsics, width, height);
  let best = null, bestD = Infinity;
  for (const h of hands) {
    if (h.handedness !== lid.heldBy) continue;
    const pc = palmCenter3d(h.positions, h.valid);
    if (pc === null) continue;
    const d = Math.hypot(pc[0] / pc[2] - xn, pc[1] / pc[2] - yn);
    if (d < bestD) { best = pc; bestD = d; }
  }
  if (best === null) return null;
  const z = best[2];
  return [xn * z, yn * z, z];
}

/**
 * 容器の開口部が蓋で覆われているか（第 7.4 節）。true / false、分からなければ null。
 *
 * lid：{ placement: 'on' | 'held' | 'placed', heldBy: 'Left' | 'Right' | null, x, y }。
 * 'on'（容器に載っている）は true、'placed'（置き場所など、容器の外に置いてある）は false。
 * 'held' は、蓋の中心が開口部の軸から水平に LID_COVER_RADIUS_MM 以内、かつ開口部の高さ以上にあれば true。
 * 持っている手が見えない（手のひら中心の 3 次元位置が求まらない）ときは null。
 */
export function lidClosed(lid, hands, container, intrinsics, width, height) {
  if (lid.placement === 'on') return true;
  if (lid.placement === 'placed') return false;
  if (lid.placement !== 'held') throw new Error(`lid.placement が不正：${lid.placement}`);
  const p = lidPosition3d(lid, hands, intrinsics, width, height);
  if (p === null) return null;
  return Math.hypot(p[0] - container.Xc, p[2] - container.Zc) <= LID_COVER_RADIUS_MM && p[1] <= container.Yc;
}

/**
 * 侵入イベントの計数（第 7.3・7.4 節）。容器ごとに独立、両手をまとめて扱う。
 *
 * update() を映像フレームごとに 1 回呼ぶ。hands はそのフレームの手（0〜2 個）：
 *   { handedness: 'Left' | 'Right', positions: ([X,Y,Z] | null)[21], valid: boolean[21] }
 * containers：{ id, Xc, Yc, Zc, lidClosed } の配列。lidClosed は true / false / null。
 *   null（蓋の状態が分からない。lidClosed() を参照）のときは、その容器の直前の値を保つ。
 *   最初から分からなければ閉じているとみなす（収録の開始時、蓋は容器に載っている）
 * イベント：{ containerId, startMs, endMs, endReason }。endReason は
 *   'exit'（連続 k フレームの領域外）/ 'lost'（見失いが lostTimeoutMs 続いた）/
 *   'lid'（蓋が閉じた）/ 'end'（finish() で打ち切った）
 */
export class ContaminationCounter {
  constructor({ k = DEFAULT_K, lostTimeoutMs = DEFAULT_LOST_TIMEOUT_MS } = {}) {
    this.k = k;
    this.lostTimeoutMs = lostTimeoutMs;
    this.state = new Map();
    this.lid = new Map();
  }

  update(timestampMs, hands, containers) {
    const present = new Set(hands.filter(h => h.valid.some(v => v)).map(h => h.handedness));
    const frame = {};
    const started = [], ended = [];
    for (const c of containers) {
      const id = c.id;
      const st = this.state.get(id);
      const lid = c.lidClosed !== null && c.lidClosed !== undefined ? c.lidClosed : (this.lid.has(id) ? this.lid.get(id) : true);
      this.lid.set(id, lid);
      const perHand = hands.map(h => insideLandmarks(h.positions, h.valid, c));
      const insideLabels = new Set(hands.filter((h, j) => perHand[j].length > 0).map(h => h.handedness));
      const insideNow = insideLabels.size > 0 && !lid;
      frame[id] = { inside: insideNow, lidClosed: lid, insideLandmarks: lid ? hands.map(() => []) : perHand };

      if (st === undefined) {
        if (insideNow) {
          this.state.set(id, { startMs: timestampMs, labels: insideLabels, lastObservedMs: timestampMs, outsideRun: 0, firstOutsideMs: null });
          started.push({ containerId: id, startMs: timestampMs });
        }
        continue;
      }

      if (lid) {
        ended.push(this.end(id, timestampMs, 'lid'));
      } else if (insideNow) {
        Object.assign(st, { labels: insideLabels, lastObservedMs: timestampMs, outsideRun: 0, firstOutsideMs: null });
      } else if (![...st.labels].every(l => present.has(l))) {
        // 直前の観測で領域内にあった手が見えない：観測なし。k の数に入れず、リセットもしない
        if (timestampMs - st.lastObservedMs >= this.lostTimeoutMs) ended.push(this.end(id, st.lastObservedMs, 'lost'));
      } else {
        if (st.outsideRun === 0) st.firstOutsideMs = timestampMs;
        st.outsideRun += 1;
        st.lastObservedMs = timestampMs;
        if (st.outsideRun >= this.k) ended.push(this.end(id, st.firstOutsideMs, 'exit'));
      }
    }
    return { containers: frame, started, ended };
  }

  /** 収録の終わり。進行中のイベントを、最後に観測できたフレームの時刻で終える。 */
  finish() {
    return [...this.state.keys()].map(id => this.end(id, this.state.get(id).lastObservedMs, 'end'));
  }

  end(id, endMs, reason) {
    const st = this.state.get(id);
    this.state.delete(id);
    return { containerId: id, startMs: st.startMs, endMs, endReason: reason };
  }
}
