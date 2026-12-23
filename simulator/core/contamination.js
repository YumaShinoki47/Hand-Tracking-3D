// コンタミネーション判定（spec/handframe.md 第 7 節）。pipeline/core/contamination.py と対。

export const RADIUS_MM = 45;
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
 * 侵入イベントの計数（第 7.3・7.4 節）。容器ごとに独立、両手をまとめて扱う。
 *
 * update() を映像フレームごとに 1 回呼ぶ。hands はそのフレームの手（0〜2 個）：
 *   { handedness: 'Left' | 'Right', positions: ([X,Y,Z] | null)[21], valid: boolean[21] }
 * containers：{ id, Xc, Yc, Zc, lidClosed } の配列。
 * イベント：{ containerId, startMs, endMs, endReason }。endReason は
 *   'exit'（連続 k フレームの領域外）/ 'lost'（見失いが lostTimeoutMs 続いた）/
 *   'lid'（蓋が閉じた）/ 'end'（finish() で打ち切った）
 */
export class ContaminationCounter {
  constructor({ k = DEFAULT_K, lostTimeoutMs = DEFAULT_LOST_TIMEOUT_MS } = {}) {
    this.k = k;
    this.lostTimeoutMs = lostTimeoutMs;
    this.state = new Map();
  }

  update(timestampMs, hands, containers) {
    const present = new Set(hands.filter(h => h.valid.some(v => v)).map(h => h.handedness));
    const frame = {};
    const started = [], ended = [];
    for (const c of containers) {
      const id = c.id;
      const st = this.state.get(id);
      const perHand = hands.map(h => insideLandmarks(h.positions, h.valid, c));
      const insideLabels = new Set(hands.filter((h, j) => perHand[j].length > 0).map(h => h.handedness));
      const insideNow = insideLabels.size > 0 && !c.lidClosed;
      frame[id] = { inside: insideNow, insideLandmarks: c.lidClosed ? hands.map(() => []) : perHand };

      if (st === undefined) {
        if (insideNow) {
          this.state.set(id, { startMs: timestampMs, labels: insideLabels, lastObservedMs: timestampMs, outsideRun: 0, firstOutsideMs: null });
          started.push({ containerId: id, startMs: timestampMs });
        }
        continue;
      }

      if (c.lidClosed) {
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
