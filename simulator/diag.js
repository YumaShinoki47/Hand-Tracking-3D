// 診断。処理時間・止まり・親指の量を表示し、CSV に書き出す。判定の規則は変えない。
//
//   D：横の欄に診断の値を出す
//   T：記録の開始・停止。止めると CSV をダウンロードする（1 フレーム・1 手で 1 行。手が無いフレームも 1 行）
//   1 / 2 / 3 / 0：いまの姿勢の印（1 親指を立てる、2 普通に握る、3 押す、0 印なし）。CSV の posture 列に入る
//
// 2026-12-24 の 1 回目の記録で、押し子を「親指が上か下か」の 2 状態に改めた（ui/pipette.js）。
// 2 回目以降は、手の大きさ（手首 → 中指の付け根、手長 L_mp）も書く（しきい値をセッションごとに手の大きさへ合わせる。
// ui/pipette.js）。DOM を触る（ダウンロード）ので app.js と同じ層に置く。


export const POSTURES = { 0: '', 1: '立てる', 2: '握る', 3: '押す' };
const WINDOW_MS = 2000;

const dist = (a, b) => Math.hypot(a.x - b.x, a.y - b.y, a.z - b.z);

/** 手の大きさと向き（worldLandmarks、mm）。null なら null */
export function handFeatures(w) {
  if (!w) return null;
  const a = [w[5].x - w[0].x, w[5].y - w[0].y, w[5].z - w[0].z], b = [w[17].x - w[0].x, w[17].y - w[0].y, w[17].z - w[0].z];
  const n = [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
  const ln = Math.hypot(...n) || 1;
  return {
    palmLength: dist(w[0], w[9]),
    handLength: dist(w[0], w[9]) + dist(w[9], w[10]) + dist(w[10], w[11]) + dist(w[11], w[12]),
    palmNz: n[2] / ln,
  };
}

const COLS = ['perf_ms', 'media_ms', 'presented', 'skipped', 'gap_ms', 'visibility', 'detect_ms', 'draw_ms', 'frame_ms', 'posture',
  'label', 'raw', 'type', 'subtype', 'held', 'thumb_index_mm', 'palm_len_mm', 'hand_len_mm', 'palm_nz',
  'plunger', 'flow', 'tip_over', 'pipette_liquid'];

export class Diagnostics {
  constructor() {
    this.show = false;
    this.posture = 0;
    this.logging = false;
    this.rows = [];
    this.recent = [];          // { perf, detect, draw, frame, skipped }
    this.prevPresented = null;
    this.prevMedia = null;
    this.last = new Map();     // ラベル → 直近の値（表示用）
    this.plunger = null;       // 押し子（いまのしきい値の表示用）
  }

  /** キーを処理したら true */
  key(k) {
    if (k === 'd' || k === 'D') { this.show = !this.show; return true; }
    if (k === 't' || k === 'T') { this.logging ? this.stop() : this.start(); return true; }
    if (k in POSTURES) { this.posture = Number(k); return true; }
    return false;
  }

  start() { this.rows = []; this.logging = true; }

  stop() {
    this.logging = false;
    if (!this.rows.length) return;
    const fmt = v => (v === null || v === undefined ? '' : typeof v === 'number' ? (Number.isInteger(v) ? String(v) : v.toFixed(4)) : String(v));
    const text = [COLS.join(','), ...this.rows.map(r => COLS.map(c => fmt(r[c])).join(','))].join('\n') + '\n';
    const a = document.createElement('a');
    a.href = URL.createObjectURL(new Blob([text], { type: 'text/csv' }));
    a.download = `diag_${new Date().toISOString().replace(/[:.]/g, '-')}.csv`;
    a.click();
    this.rows = [];
  }

  /**
   * 1 フレーム分を記録する（描画の後に呼ぶ）。
   * @param {object} f { perf, md, detectMs, drawMs, frameMs, byLabel: Map, gestures: Map, ws }
   */
  frame(f) {
    const skipped = this.prevPresented === null ? 0 : Math.max(0, f.md.presentedFrames - this.prevPresented - 1);
    const gap = this.prevMedia === null ? null : (f.md.mediaTime - this.prevMedia) * 1000;
    this.prevPresented = f.md.presentedFrames;
    this.prevMedia = f.md.mediaTime;
    this.recent.push({ perf: f.perf, detect: f.detectMs, draw: f.drawMs, frame: f.frameMs, skipped });
    while (this.recent.length && f.perf - this.recent[0].perf > WINDOW_MS) this.recent.shift();

    const p = f.ws.pipette;
    this.plunger = f.ws.plunger;
    const base = {
      perf_ms: f.perf, media_ms: f.md.mediaTime * 1000, presented: f.md.presentedFrames, skipped, gap_ms: gap,
      visibility: document.visibilityState, detect_ms: f.detectMs, draw_ms: f.drawMs, frame_ms: f.frameMs, posture: this.posture,
      plunger: p.plunger, flow: p.flow, tip_over: p.tipOver, pipette_liquid: p.liquid,
    };
    const rows = [];
    this.last.clear();
    for (const [label, hf] of f.byLabel) {
      const g = f.gestures.get(label);
      const hfe = handFeatures(hf.worldLandmarks);
      const h = f.ws.held.get(label);
      const row = {
        ...base, label, raw: g.raw, type: g.type, subtype: g.fistSubType,
        held: h ? (h.kind === 'pipette' ? 'pipette' : `lid${h.id}`) : '',
        thumb_index_mm: g.thumbIndexMm,
        palm_len_mm: hfe && hfe.palmLength, hand_len_mm: hfe && hfe.handLength, palm_nz: hfe && hfe.palmNz,
      };
      rows.push(row);
      this.last.set(label, row);
    }
    if (this.logging) this.rows.push(...(rows.length ? rows : [{ ...base, label: '' }]));
  }

  /** 横の欄に足す行 [名前, 値, 赤くするか] */
  statusRows() {
    if (!this.show) return [];
    const q = (key, p) => {
      const a = this.recent.map(r => r[key]).filter(v => v !== null).sort((x, y) => x - y);
      return a.length ? a[Math.min(a.length - 1, Math.floor(p * a.length))] : null;
    };
    const ms = key => { const a = q(key, 0.5), b = q(key, 0.95); return a === null ? '—' : `${a.toFixed(1)} / ${b.toFixed(1)}`; };
    const skipped = this.recent.reduce((s, r) => s + r.skipped, 0);
    const f = (v, d = 0) => (v === null || v === undefined ? '—' : v.toFixed(d));
    const out = [
      ['— 診断（D で隠す）—', '', false],
      ['推論 ms（中央値 / p95）', ms('detect'), false],
      ['描画 ms（中央値 / p95）', ms('draw'), false],
      ['1 フレーム ms（中央値 / p95）', ms('frame'), q('frame', 0.95) !== null && q('frame', 0.95) > 33],
      ['飛ばしたフレーム（直近 2 秒）', String(skipped), skipped > 0],
    ];
    for (const label of ['Right', 'Left']) {
      const r = this.last.get(label);
      const name = label === 'Right' ? '右手' : '左手';
      if (!r) { out.push([name, '映っていない', false]); continue; }
      out.push([`${name} 親指→人差し指 mm（離す > ${f(this.plunger.upAboveMm, 1)}、押す < ${f(this.plunger.downBelowMm, 1)}）`, f(r.thumb_index_mm), false]);
      out.push([`${name} 手のひらの長さ / 手長 mm`, `${f(r.palm_len_mm)} / ${f(r.hand_len_mm)}`, false]);
      if (r.held === 'pipette') out.push([`${name} 押し子`, r.plunger === 'up' ? '離している' : '押している', false]);
    }
    out.push(['姿勢の印（1 立てる / 2 握る / 3 押す / 0）', POSTURES[this.posture] || 'なし', false]);
    out.push(['記録（T で開始・停止）', this.logging ? `記録中 ${this.rows.length} 行` : '停止', this.logging]);
    return out;
  }
}
