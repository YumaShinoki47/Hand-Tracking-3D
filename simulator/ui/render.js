// 層 7：描画。映像の上に仮想の容器・蓋・ピペットと手を重ね、横の欄に工程と状態を出す。
//
// - 鏡像化はここだけで行う。映像は CSS（scaleX(-1)）で反転し、キャンバスには座標を反転して描く
//   （キャンバスごと反転すると文字が裏返る）。受け取る座標はすべて鏡像化する前のもの
// - 平滑化もここだけで行う（simulator/CLAUDE.md「平滑化」）。手の骨格と、持たれた物の表示位置に EMA を掛ける。
//   記録や判定に使う値（Workspace の状態、HandFrame）は生のまま
// - DOM を触ってよいのはこの層と app.js だけ

import { STEP_TEXT } from './protocol.js';
import { CAPACITY } from './pipette.js';

/** 表示の平滑化。1 に近いほど即時に追従する */
const DISPLAY_ALPHA = 0.5;
const CONNECTIONS = [[0, 1], [1, 2], [2, 3], [3, 4], [0, 5], [5, 6], [6, 7], [7, 8], [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16], [13, 17], [17, 18], [18, 19], [19, 20], [0, 17]];
const COLOR = {
  Left: '#2E7DD7', Right: '#D9531E', other: 'rgba(200,200,200,0.6)',
  container: { A: '#3B8C5A', B: '#7A4FB0' }, lid: '#C9CED6', lidEdge: '#59606B',
  liquid: '#4FA3E0', suck: '#2E7DD7', dispense: '#E08A1E', zone: 'rgba(255,255,255,0.9)',
};

const ema = (prev, cur) => (prev ? prev.map((v, i) => DISPLAY_ALPHA * cur[i] + (1 - DISPLAY_ALPHA) * v) : cur.slice());

export class Renderer {
  /**
   * @param {HTMLCanvasElement} canvas 映像に重ねるキャンバス
   * @param {object} panel 横の欄の要素 { steps, instruction, warning, alert, status }
   * @param {object} scene ui/scene.js の buildScene の結果
   */
  constructor(canvas, panel, scene) {
    this.canvas = canvas;
    this.ctx = canvas.getContext('2d');
    this.panel = panel;
    this.scene = scene;
    this.showLandmarks = true;
    this.showZones = false;
    this.smoothHands = new Map();   // ラベル → 21 点（正規化座標）
    this.smoothObjects = new Map(); // 物 → [x, y]
    this._panelKey = '';
    this._buildSteps();
  }

  /** キャンバスの内部解像度を表示の大きさに合わせる（ウィンドウの大きさが変わったとき） */
  resize() {
    const r = this.canvas.getBoundingClientRect();
    const dpr = window.devicePixelRatio || 1;
    this.canvas.width = Math.round(r.width * dpr);
    this.canvas.height = Math.round(r.height * dpr);
    this.k = this.canvas.width / this.scene.width;   // 映像の 1 画素がキャンバスの何画素か
  }

  /** 正規化座標（鏡像化前）→ キャンバスの座標（鏡像化後） */
  _m(p) { return [(1 - p[0]) * this.canvas.width, p[1] * this.canvas.height]; }

  _poly(points, close = true) {
    const c = this.ctx;
    c.beginPath();
    points.forEach((p, i) => { const [x, y] = this._m(p); i ? c.lineTo(x, y) : c.moveTo(x, y); });
    if (close) c.closePath();
  }

  _ellipse(zone, center = zone.center) {
    const [x, y] = this._m(center);
    this.ctx.beginPath();
    this.ctx.ellipse(x, y, zone.rx * this.k, zone.ry * this.k, 0, 0, 2 * Math.PI);
  }

  _text(s, p, { size = 14, color = '#fff', align = 'center', base = 'middle', bold = false } = {}) {
    const c = this.ctx;
    const [x, y] = Array.isArray(p) ? p : [p.x, p.y];
    c.font = `${bold ? 'bold ' : ''}${Math.round(size * this.k)}px "Yu Gothic UI", "Meiryo", sans-serif`;
    c.textAlign = align; c.textBaseline = base;
    c.lineWidth = 3 * this.k; c.strokeStyle = 'rgba(0,0,0,0.7)';
    c.strokeText(s, x, y);
    c.fillStyle = color; c.fillText(s, x, y);
  }

  /** 正規化座標の点から dy 画素（映像の画素）ずらした位置に文字を置く */
  _label(s, p, dy = 0, opts = {}) {
    const [x, y] = this._m(p);
    this._text(s, [x, y + dy * this.k], opts);
  }

  /** 多角形の上端（キャンバスの y が最小の点） */
  _top(points) {
    return points.reduce((a, b) => (b[1] < a[1] ? b : a));
  }

  _smooth(key, p) {
    const s = ema(this.smoothObjects.get(key), p);
    this.smoothObjects.set(key, s);
    return s;
  }

  /**
   * 1 フレームを描く。
   * @param {object} v
   *   hands：[{ hf, selected: boolean, gesture: object|null, hover: string|null }]
   *   ws：Workspace、step：deriveStep の結果、done：1 周を終えたか、status：状態表示の配列、
   *   alert：止まったことなどの警告（空文字なら出さない）、wave：収録の冒頭の手振りの区間か（A6。印を出す）、
   *   recording：収録中か（R の意味が「次の試行」になる）
   */
  draw(v) {
    const c = this.ctx;
    c.clearRect(0, 0, this.canvas.width, this.canvas.height);
    this._drawRests(v.ws);
    // 奥の容器から描く（手前の容器が奥の容器を隠す）
    for (const box of [...this.scene.containers].sort((a, b) => b.Zc - a.Zc)) this._drawContainer(box, v.ws);
    this._drawPipette(v.ws);
    for (const id of Object.keys(v.ws.lids)) if (v.ws.lids[id].placement === 'held') this._drawLid(id, v.ws);
    if (this.showZones) this._drawZones(v.ws);
    if (v.wave) this._drawWave();      // 容器の上に描く（印は容器の並びの間にあり、後ろに描くと隠れる）
    this._drawHands(v.hands, v.ws);
    this._drawPanel(v);
  }

  /** 手振りの印（シートの印の真上で、右手を上下に振る） */
  _drawWave() {
    const c = this.ctx;
    const [x, y] = this._m(this.scene.waveMark.center);
    c.save();
    c.strokeStyle = '#f2b84b'; c.lineWidth = 3 * this.k;
    c.beginPath(); c.arc(x, y, 14 * this.k, 0, 2 * Math.PI); c.stroke();
    c.beginPath(); c.moveTo(x, y - 60 * this.k); c.lineTo(x, y - 160 * this.k); c.stroke();
    for (const yy of [y - 60 * this.k, y - 160 * this.k]) {
      const d = yy < y - 100 * this.k ? -1 : 1;
      c.beginPath(); c.moveTo(x - 10 * this.k, yy - d * 12 * this.k); c.lineTo(x, yy); c.lineTo(x + 10 * this.k, yy - d * 12 * this.k); c.stroke();
    }
    c.restore();
    this._text('手振り：この上で右手を上下に', [x, y + 26 * this.k], { size: 13, color: '#f2b84b', bold: true });
  }

  _drawRests(ws) {
    const c = this.ctx;
    c.save();
    c.setLineDash([6 * this.k, 5 * this.k]);
    c.lineWidth = 2 * this.k;
    for (const [id, r] of Object.entries(this.scene.lidRests)) {
      c.strokeStyle = 'rgba(255,255,255,0.7)';
      this._poly(r.rim); c.stroke();
      const lid = ws.lids[id];
      if (!(lid.placement === 'placed' && lid.atRest)) this._label(`蓋 ${id} 置き場`, r.center, 0, { size: 11, color: 'rgba(255,255,255,0.85)' });
    }
    const pr = this.scene.pipette.rest;
    if (!ws.pipette.atRest) {
      const [x, y] = this._m(pr.grip);
      c.beginPath(); c.arc(x, y, 10 * this.k, 0, 2 * Math.PI); c.stroke();
      this._text('ピペット置き場', [x, y + 20 * this.k], { size: 11, color: 'rgba(255,255,255,0.85)' });
    }
    c.restore();
    for (const id of Object.keys(ws.lids)) {
      const lid = ws.lids[id];
      if (lid.placement === 'placed') this._drawLid(id, ws);
    }
  }

  _drawContainer(box, ws) {
    const c = this.ctx;
    const col = COLOR.container[box.id] || '#888';
    // 胴：開口部の左右の端から机の高さまで（画面の外に出る部分は切れる）
    const ext = pts => {
      const xs = pts.map(p => this._m(p));
      return [xs.reduce((a, b) => (b[0] < a[0] ? b : a)), xs.reduce((a, b) => (b[0] > a[0] ? b : a))];
    };
    const [tl, tr] = ext(box.rim), [bl, br] = ext(box.base);
    c.beginPath(); c.moveTo(...tl); c.lineTo(...bl); c.lineTo(...br); c.lineTo(...tr); c.closePath();
    c.fillStyle = col + '88'; c.fill();
    c.strokeStyle = col; c.lineWidth = 2 * this.k; c.stroke();
    // 開口部
    this._poly(box.rim); c.fillStyle = '#1b1f24cc'; c.fill();
    c.strokeStyle = col; c.lineWidth = 3 * this.k; c.stroke();
    // 液の量
    const frac = (ws.liquid[box.id] ?? 0) / CAPACITY;
    if (frac > 0) {
      const [cx, cy] = this._m(box.center);
      c.beginPath(); c.ellipse(cx, cy, box.tip.rx * this.k * 0.8 * Math.sqrt(frac), box.tip.rx * this.k * 0.22 * Math.sqrt(frac), 0, 0, 2 * Math.PI);
      c.fillStyle = COLOR.liquid + 'cc'; c.fill();
    }
    this._label(`容器 ${box.id}`, [box.center[0], this._top(box.rim)[1]], -12, { size: 15, bold: true, color: '#fff' });
    if (ws.lids[box.id].placement === 'on') this._drawLid(box.id, ws);
  }

  /** 蓋。容器の開口部と同じ形を、蓋のある位置へずらして描く */
  _drawLid(id, ws) {
    const c = this.ctx;
    const lid = ws.lids[id];
    const box = this.scene.containers.find(b => b.id === id);
    let at = box.center;
    if (lid.placement === 'held') at = this._smooth(`lid${id}`, [lid.x, lid.y]);
    else if (lid.placement === 'placed') { at = [lid.x, lid.y]; this.smoothObjects.delete(`lid${id}`); }
    else this.smoothObjects.delete(`lid${id}`);
    const dx = at[0] - box.center[0], dy = at[1] - box.center[1];
    const rim = box.rim.map(p => [p[0] + dx, p[1] + dy]);
    this._poly(rim);
    c.fillStyle = lid.placement === 'held' ? COLOR.lid + 'ee' : COLOR.lid;
    c.fill();
    c.strokeStyle = lid.placement === 'held' ? (COLOR[lid.heldBy] || COLOR.lidEdge) : COLOR.lidEdge;
    c.lineWidth = (lid.placement === 'held' ? 3 : 2) * this.k;
    c.stroke();
    this._label(`蓋 ${id}`, at, 0, { size: 12, color: '#222' });
  }

  _drawPipette(ws) {
    const c = this.ctx;
    const p = ws.pipette;
    const grip = p.heldBy ? this._smooth('pipette', [p.x, p.y]) : [p.x, p.y];
    if (!p.heldBy) this.smoothObjects.delete('pipette');
    // 持っているときは先を持つ手の向きに、置いてあるときは立てて描く（スタンドに立てた形。先は下）。
    // 置いてあるピペットを持ったときの向きで描くと、先が容器 A の口に重なって見える
    let tip;
    if (p.heldBy) {
      const tipRaw = ws.pipetteTip();
      tip = [tipRaw[0] + grip[0] - p.x, tipRaw[1] + grip[1] - p.y];
    } else {
      const [ox, oy] = this.scene.pipette.tipOffsetPx;
      tip = [grip[0], grip[1] + 0.8 * Math.hypot(ox, oy) / this.scene.height];
    }
    const [gx, gy] = this._m(grip), [tx, ty] = this._m(tip);
    c.lineCap = 'round';
    c.strokeStyle = '#E9EEF4'; c.lineWidth = 12 * this.k;
    c.beginPath(); c.moveTo(gx, gy); c.lineTo(tx, ty); c.stroke();
    const frac = p.liquid / CAPACITY;
    if (frac > 0) {
      c.strokeStyle = COLOR.liquid; c.lineWidth = 7 * this.k;
      c.beginPath(); c.moveTo(tx, ty); c.lineTo(tx + (gx - tx) * frac * 0.85, ty + (gy - ty) * frac * 0.85); c.stroke();
    }
    c.strokeStyle = p.flow === 'suck' ? COLOR.suck : p.flow === 'dispense' ? COLOR.dispense : '#59606B';
    c.lineWidth = 2.5 * this.k;
    c.beginPath(); c.moveTo(gx, gy); c.lineTo(tx, ty); c.stroke();
    // 押し子（握る位置）と先端
    c.fillStyle = p.heldBy ? (COLOR[p.heldBy] || '#888') : '#59606B';
    c.beginPath(); c.arc(gx, gy, 9 * this.k, 0, 2 * Math.PI); c.fill();
    c.fillStyle = p.tipOver ? '#FFD54A' : '#fff';
    c.beginPath(); c.arc(tx, ty, 4.5 * this.k, 0, 2 * Math.PI); c.fill();
    // 押し子の状態（親指が上＝離している、下＝押している）と、液が動いていればその向き
    if (p.heldBy && p.plunger) {
      const label = p.flow === 'suck' ? '吸っている' : p.flow === 'dispense' ? '出している' : p.plunger === 'up' ? '押し子：離す' : '押し子：押す';
      const color = p.flow === 'suck' ? '#9fd0ff' : p.flow === 'dispense' ? '#ffc27a' : 'rgba(255,255,255,0.8)';
      this._text(label, [gx, gy - 22 * this.k], { size: p.flow ? 13 : 11, bold: !!p.flow, color });
    }
  }

  _drawZones(ws) {
    const c = this.ctx;
    c.save();
    c.lineWidth = 1 * this.k; c.setLineDash([3 * this.k, 3 * this.k]);
    c.strokeStyle = 'rgba(255,255,0,0.8)';
    for (const b of this.scene.containers) { this._ellipse(b.grab); c.stroke(); }
    for (const r of Object.values(this.scene.lidRests)) { this._ellipse(r.grab); c.stroke(); }
    this._ellipse(this.scene.pipette.rest.grab); c.stroke();
    c.strokeStyle = 'rgba(0,255,255,0.8)';
    for (const b of this.scene.containers) { this._ellipse(b.tip); c.stroke(); }
    c.restore();
  }

  _drawHands(hands, ws) {
    const c = this.ctx;
    const seen = new Set();
    for (const h of hands) {
      const label = h.hf.handedness;
      const pts = h.hf.landmarks.map(p => [p.x, p.y]);
      let draw = pts;
      if (h.selected) {
        const prev = this.smoothHands.get(label);
        draw = prev ? pts.map((p, i) => ema(prev[i], p)) : pts;
        this.smoothHands.set(label, draw);
        seen.add(label);
      }
      const col = h.selected ? (COLOR[label] || '#fff') : COLOR.other;
      if (this.showLandmarks) {
        c.strokeStyle = col; c.lineWidth = 2.5 * this.k;
        c.beginPath();
        for (const [a, b] of CONNECTIONS) { const [x1, y1] = this._m(draw[a]), [x2, y2] = this._m(draw[b]); c.moveTo(x1, y1); c.lineTo(x2, y2); }
        c.stroke();
        c.fillStyle = '#fff';
        for (const p of draw) { const [x, y] = this._m(p); c.beginPath(); c.arc(x, y, 2.5 * this.k, 0, 2 * Math.PI); c.fill(); }
      }
      if (!h.selected) continue;
      // 掴める物に手が重なっていれば、その範囲を示す（把持のフィードバック）
      if (h.hover) {
        const zone = this._hoverZone(h.hover, ws);
        if (zone) {
          c.save(); c.strokeStyle = COLOR.zone; c.lineWidth = 2 * this.k; c.setLineDash([4 * this.k, 4 * this.k]);
          this._ellipse(zone); c.stroke(); c.restore();
        }
      }
      const palm = [0, 5, 9, 13, 17].reduce((a, i) => [a[0] + draw[i][0] / 5, a[1] + draw[i][1] / 5], [0, 0]);
      const [px, py] = this._m(palm);
      const g = h.gesture ? h.gesture.type : 'NONE';
      c.fillStyle = col;
      c.beginPath(); c.arc(px, py, (g === 'FIST' ? 9 : 6) * this.k, 0, 2 * Math.PI); c.fill();
      const name = label === 'Left' ? '左手' : '右手';
      this._text(`${name} ${g === 'FIST' ? 'グー' : g === 'OPEN' ? 'パー' : ''}`, [px, py + 20 * this.k], { size: 12, color: col, bold: true });
    }
    for (const label of [...this.smoothHands.keys()]) if (!seen.has(label)) this.smoothHands.delete(label);
  }

  _hoverZone(object, ws) {
    const sc = this.scene;
    if (object === 'pipette') return ws.pipette.atRest ? sc.pipette.rest.grab : { ...sc.pipette.rest.grab, center: [ws.pipette.x, ws.pipette.y] };
    const id = object.slice(3);
    const lid = ws.lids[id];
    const box = sc.containers.find(b => b.id === id);
    if (lid.placement === 'on') return box.grab;
    return lid.atRest ? sc.lidRests[id].grab : { ...box.grab, center: [lid.x, lid.y] };
  }

  // ------------------------------------------------------------ 横の欄（DOM）

  _buildSteps() {
    const ol = this.panel.steps;
    ol.innerHTML = '';
    this.stepItems = {};
    for (const n of [1, 2, 3, 4, 5, 6]) {
      const li = document.createElement('li');
      const t = STEP_TEXT[n];
      li.textContent = typeof t === 'string' ? t : `${t.dispense}、${t.return}`;
      ol.appendChild(li);
      this.stepItems[n] = li;
    }
  }

  _drawPanel(v) {
    const { step, done } = v;
    const key = `${step.step}|${step.phase}|${step.unexpected}|${done}|${!!v.wave}|${!!v.recording}`;
    if (key !== this._panelKey) {
      this._panelKey = key;
      for (const [n, li] of Object.entries(this.stepItems)) {
        const k = Number(n);
        li.className = v.wave ? '' : done ? 'done' : step.step === k ? 'current' : (typeof step.step === 'number' && k < step.step ? 'done' : '');
      }
      let text;
      if (v.wave) text = '手振り：右手だけを、印の上で上下に振る（左手は下ろす）';
      else if (done) text = v.recording ? '完了しました。R キーで次の試行へ（収録は続いています）' : '完了しました。R キーで最初からやり直せます';
      else if (step.step === 'error') text = STEP_TEXT.error;
      else if (step.step === 5) text = STEP_TEXT[5][step.phase];
      else text = STEP_TEXT[step.step];
      this.panel.instruction.textContent = done || v.wave ? text : `${step.step === 'error' ? '' : `工程 ${step.step}：`}${text}`;
      this.panel.instruction.className = step.step === 'error' ? 'error' : '';
      this.panel.warning.textContent = !v.wave && step.unexpected && step.step !== 'error' ? '手順から外れています（記録には残ります）。上の指示に従って続けてください' : '';
    }
    if (this.panel.alert.textContent !== v.alert) {
      this.panel.alert.textContent = v.alert;
      this.panel.alert.hidden = !v.alert;
    }
    this.panel.status.innerHTML = v.status.map(([k, val, bad]) => `<div class="${bad ? 'bad' : ''}"><span>${k}</span><b>${val}</b></div>`).join('');
  }
}
