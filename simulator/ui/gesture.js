// 層 6：グー・パーの判定。environments/env-4/js/gestures.js から流用し、3 点を変えた。
//
// 1. worldLandmarks（mm、手中心の 3 次元）で判定する。env-4 は画像のランドマークに MediaPipe の z を足して
//    距離を測っていた。HandFrame は z を持たない（spec 第 3 節）ので、画像の x・y だけで測ると、手が
//    カメラに対して傾いたときに比が歪む。worldLandmarks なら向きに依らない。しきい値はすべて比なので、
//    単位（m → mm）にも手の大きさにも依らない。
// 2. ヒステリシスの履歴は手のラベル（"Left" / "Right"）ごとに持つ。env-4 は検出の順番（handIndex）で
//    持っていたが、順番はフレームごとに入れ替わる。
// 3. recognize() はフレームごとに手 1 つにつき 1 回だけ呼ぶ（呼ぶたびに履歴が進む）。env-4 は 1 フレームに
//    最大 3 回呼び、3 フレーム分のヒステリシスが実質 1 フレームになっていた。update() に 1 フレーム分を
//    まとめて渡す（ラベルごとに 1 つ。selectHandsByLabel で絞る）。
//
// 把持は深度に依存させない（simulator/CLAUDE.md）。worldLandmarks は MediaPipe の平均的な手の形で、
// 深度を含まない。DOM を触らない。テスト：simulator/tests/gesture.test.mjs

export const GESTURE = { NONE: 'NONE', OPEN: 'OPEN', FIST: 'FIST' };
/** グーの細分（ピペットの吸う・出す）。親指だけ伸ばしたグーが THUMB_UP */
export const FIST_SUBTYPE = { FULL: 'FULL', THUMB_UP: 'THUMB_UP' };

// env-4 の値そのまま（すべて比）
const FINGER_EXTEND_RATIO = 1.1;                 // 指先−手首 > PIP−手首 × 1.1 なら伸び
const THUMB_EXTEND_VS_INDEX_MCP = 1.18;
const THUMB_EXTEND_TIP_VS_MCP_WRIST = 1.06;
const THUMB_EXTEND_TIP_VS_IP_WRIST = 1.03;
export const HISTORY_SIZE = 3;

const FINGERS = { index: [8, 6, 5], middle: [12, 10, 9], ring: [16, 14, 13], pinky: [20, 18, 17] };
const PALM = [0, 5, 9, 13, 17];

const d3 = (a, b) => Math.hypot(b.x - a.x, b.y - a.y, b.z - a.z);

function isFingerExtended(w, [tip, pip]) {
  return d3(w[tip], w[0]) > d3(w[pip], w[0]) * FINGER_EXTEND_RATIO;
}

function isThumbExtended(w) {
  const tip = w[4], ip = w[3], mcp = w[2], indexMcp = w[5], wrist = w[0];
  const mcpToIndex = d3(mcp, indexMcp);
  if (mcpToIndex < 1e-6) return false;
  const openVsIndex = d3(tip, indexMcp) > mcpToIndex * THUMB_EXTEND_VS_INDEX_MCP;
  const tipW = d3(tip, wrist);
  const outward = tipW > d3(mcp, wrist) * THUMB_EXTEND_TIP_VS_MCP_WRIST && tipW > d3(ip, wrist) * THUMB_EXTEND_TIP_VS_IP_WRIST;
  return openVsIndex && outward;
}

/** 指ごとの伸び。worldLandmarks（21 点、{x, y, z}）を受け取る */
export function fingerStates(w) {
  const s = { thumb: isThumbExtended(w) };
  for (const [name, idx] of Object.entries(FINGERS)) s[name] = isFingerExtended(w, idx);
  s.extendedCount = ['thumb', 'index', 'middle', 'ring', 'pinky'].filter(k => s[k]).length;
  return s;
}

/** 1 フレームだけでの分類（ヒステリシスの前）。伸びた指が 1 本以下でグー、4 本以上でパー */
export function classify(states) {
  if (states.extendedCount <= 1) return GESTURE.FIST;
  if (states.extendedCount >= 4) return GESTURE.OPEN;
  return GESTURE.NONE;
}

/** 親指の先と手のひら中心の距離［mm、worldLandmarks］。ピペットの「吸う」（大きい＝伸びている） */
export function thumbExtentMm(w) {
  const c = { x: 0, y: 0, z: 0 };
  for (const i of PALM) { c.x += w[i].x / 5; c.y += w[i].y / 5; c.z += w[i].z / 5; }
  return d3(w[4], c);
}

/** 親指 IP 関節の曲がりの cos。1 がまっすぐ、小さいほど強く曲がる。ピペットの「出す」 */
export function thumbBendCos(w) {
  const a = w[2], b = w[3], c = w[4];
  const v1 = [b.x - a.x, b.y - a.y, b.z - a.z], v2 = [c.x - b.x, c.y - b.y, c.z - b.z];
  const l1 = Math.hypot(...v1), l2 = Math.hypot(...v2);
  if (l1 < 1e-6 || l2 < 1e-6) return null;
  return (v1[0] * v2[0] + v1[1] * v2[1] + v1[2] * v2[2]) / (l1 * l2);
}

export class GestureRecognizer {
  constructor(historySize = HISTORY_SIZE) {
    this.historySize = historySize;
    this.history = new Map();   // ラベル → 直近の分類
  }

  /**
   * 1 フレーム分の手をまとめて判定する。フレームごとに 1 回だけ呼ぶ。
   * このフレームに映っていないラベルの履歴は捨てる（戻ってきたら最初から数える）。
   * @param {Map<string, object>} handsByLabel ラベル → HandFrame（selectHandsByLabel の結果）
   * @returns {Map<string, {type: string, raw: string, fistSubType: string|null, thumbExtentMm: number|null, thumbBendCos: number|null}>}
   */
  update(handsByLabel) {
    const out = new Map();
    for (const label of [...this.history.keys()]) if (!handsByLabel.has(label)) this.history.delete(label);
    for (const [label, hf] of handsByLabel) {
      out.set(label, this._one(label, hf));
    }
    return out;
  }

  _one(label, hf) {
    const w = hf.worldLandmarks;
    if (w === null) {
      // worldLandmarks が無いと判定できない。履歴にも NONE を積む（2026-12-22 の実測では null は 0 %）
      this._push(label, GESTURE.NONE);
      return { type: this._stable(label, GESTURE.NONE), raw: GESTURE.NONE, fistSubType: null, thumbExtentMm: null, thumbBendCos: null };
    }
    const st = fingerStates(w);
    const raw = classify(st);
    this._push(label, raw);
    const type = this._stable(label, raw);
    let fistSubType = null;
    if (type === GESTURE.FIST) {
      fistSubType = (st.index || st.middle || st.ring || st.pinky) ? FIST_SUBTYPE.FULL
        : st.thumb ? FIST_SUBTYPE.THUMB_UP : FIST_SUBTYPE.FULL;
    }
    return { type, raw, fistSubType, thumbExtentMm: thumbExtentMm(w), thumbBendCos: thumbBendCos(w) };
  }

  _push(label, type) {
    if (!this.history.has(label)) this.history.set(label, []);
    const h = this.history.get(label);
    h.push(type);
    if (h.length > this.historySize) h.shift();
  }

  /** 直近 historySize フレームの多数決。過半に届かなければそのフレームの分類 */
  _stable(label, raw) {
    const h = this.history.get(label);
    const counts = new Map();
    for (const t of h) counts.set(t, (counts.get(t) || 0) + 1);
    let best = raw, bestN = 0;
    for (const [t, n] of counts) if (n > bestN) { best = t; bestN = n; }
    return bestN >= Math.ceil(this.historySize / 2) ? best : raw;
  }

  reset() { this.history.clear(); }
}

/**
 * 1 フレームの HandFrame をラベルごとに 1 つに絞る。
 *
 * MediaPipe は同じフレームで 2 つの手に同じラベルを付けることがある（spec 第 3 節）。そのときは、
 * 前のフレームのそのラベルの手のひら中心（画像上）に最も近い手を採る。前が無ければ左右判定の信頼度が
 * 高いほうを採る。採らなかった手は操作に使わない（描画はする）。
 *
 * @param {object[]} frames HandFrame の配列
 * @param {Map<string, number[]>} prevPalms ラベル → 前のフレームの手のひら中心 [x, y]（正規化座標）
 * @param {(hf: object) => number[]} palmOf HandFrame → 手のひら中心 [x, y]
 * @returns {Map<string, object>}
 */
export function selectHandsByLabel(frames, prevPalms, palmOf) {
  const out = new Map();
  for (const label of ['Left', 'Right']) {
    const cands = frames.filter(f => f.handedness === label);
    if (!cands.length) continue;
    let best = cands[0];
    if (cands.length > 1) {
      const prev = prevPalms.get(label);
      if (prev) {
        const d = f => { const p = palmOf(f); return Math.hypot(p[0] - prev[0], p[1] - prev[1]); };
        best = cands.reduce((a, b) => (d(b) < d(a) ? b : a));
      } else {
        best = cands.reduce((a, b) => (b.handednessScore > a.handednessScore ? b : a));
      }
    }
    out.set(label, best);
  }
  return out;
}
