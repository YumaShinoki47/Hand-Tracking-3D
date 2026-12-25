// 層 6：蓋・ピペットの把持と追従。
//
// 把持は「ジェスチャ」と「手のひら中心の画像上の位置」だけで判定し、深度を使わない（simulator/CLAUDE.md
// 「把持の判定は深度に依存させない」）。収録時にはまだ深度のモデルが無いため。
//
// - グー：手のひら中心が掴める範囲（scene.js の grab）に入っている物を掴む。複数あれば範囲の中心に最も近い物
//   （楕円で測る）。
//   片手で持てるのは 1 つ。ほかの手が持っている物は掴めない
// - パー：離す。蓋は自分の容器の範囲で離せば容器に載り（on）、自分の置き場所の範囲で離せば置き場所に置かれる。
//   それ以外ではその場に置かれる（placed）。ピペットも置き場所の範囲で離せば置き場所に戻る
// - 持っている手が画面から消えても、物は持たれたまま最後の位置に留まる。手が戻れば続きから動く
//   （正解のイベントの計算では、持っている手が見えない間は「分からない」になる。spec 第 7.4 節）
// - 手は "Left" / "Right" のラベルで識別する（state.jsonl の heldBy と同じ）
//
// 持たれた蓋の中心は手のひら中心に置く。spec 第 7.4 節は、この画像上の位置を持っている手の手のひら中心の
// 深度で 3 次元に戻して「覆っているか」を判定する。
//
// DOM を触らない。テスト：simulator/tests/objects.test.mjs

import { GESTURE } from './gesture.js';
import { inZone, zoneDistance } from './scene.js';
import { Plunger, transfer, CAPACITY, EPS, SOURCE, TARGET } from './pipette.js';

/** 容器 A の最初の液量。B は 0。総量 CAPACITY を保つ */
export const INITIAL_LIQUID = { A: CAPACITY, B: 0 };

export class Workspace {
  /** @param {ReturnType<import('./scene.js').buildScene>} scene */
  constructor(scene) {
    this.scene = scene;
    this.W = scene.width; this.H = scene.height;
    this.plunger = new Plunger();
    this.reset();
  }

  reset() {
    this.lids = {};
    this.liquid = {};
    for (const c of this.scene.containers) {
      this.lids[c.id] = { placement: 'on', heldBy: null, x: null, y: null, atRest: false };
      this.liquid[c.id] = INITIAL_LIQUID[c.id] ?? 0;
    }
    const g = this.scene.pipette.rest.grip;
    this.pipette = { heldBy: null, x: g[0], y: g[1], atRest: true, liquid: 0, plunger: null, flow: null, tipOver: null };
    this.held = new Map();      // ラベル → { kind: 'lid', id } | { kind: 'pipette' }
    this.plunger.reset();
  }

  /**
   * 1 フレーム分進める。
   * @param {Map<string, {type: string, fistSubType: string|null, thumbIndexMm: number|null}>} gestures ラベル → 判定
   * @param {Map<string, number[]>} palms ラベル → 手のひら中心 [x, y]（正規化座標、鏡像化しない）。映っている手だけ
   * @param {number} dt 前のフレームからの秒数（液の流量に使う）
   * @returns {{label: string, action: 'grab'|'release', object: string, to?: string}[]} このフレームの出来事
   */
  update(gestures, palms, dt) {
    const events = [];
    for (const [label, palm] of palms) {
      const g = gestures.get(label);
      if (!g) continue;
      const h = this.held.get(label);
      if (h) {
        this._follow(h, palm);
        if (g.type === GESTURE.OPEN) events.push(this._release(label, h, palm));
      } else if (g.type === GESTURE.FIST) {
        const target = this.grabTarget(palm);
        if (target) events.push(this._grab(label, target, palm));
      }
    }
    this._pipetteStep(gestures, palms, dt);
    return events;
  }

  // ------------------------------------------------------------ 掴む・離す

  /** 掴める物の範囲。持たれていない物だけ */
  _zones() {
    const out = [];
    const sc = this.scene;
    for (const c of sc.containers) {
      const lid = this.lids[c.id];
      if (lid.placement === 'on') out.push({ object: `lid${c.id}`, zone: c.grab });
      else if (lid.placement === 'placed') {
        const rest = sc.lidRests[c.id];
        out.push({ object: `lid${c.id}`, zone: lid.atRest ? rest.grab : { ...c.grab, center: [lid.x, lid.y] } });
      }
    }
    const p = this.pipette;
    if (p.heldBy === null) {
      const r = sc.pipette.rest;
      out.push({ object: 'pipette', zone: p.atRest ? r.grab : { ...r.grab, center: [p.x, p.y] } });
    }
    return out;
  }

  /** 手のひらがいまグーになったら掴む物（"lidA" など）。無ければ null。描画のフィードバックにも使う */
  grabTarget(palm) {
    let best = null, bestD = Infinity;
    for (const z of this._zones()) {
      const d = zoneDistance(palm, z.zone, this.W, this.H);
      if (d <= 1 && d < bestD) { best = z.object; bestD = d; }
    }
    return best;
  }

  _grab(label, object, palm) {
    if (object === 'pipette') {
      this.held.set(label, { kind: 'pipette' });
      this.plunger.reset();
      Object.assign(this.pipette, { heldBy: label, atRest: false, plunger: this.plunger.state });
    } else {
      const id = object.slice(3);
      this.held.set(label, { kind: 'lid', id });
      Object.assign(this.lids[id], { placement: 'held', heldBy: label, atRest: false });
    }
    this._follow(this.held.get(label), palm);
    return { label, action: 'grab', object };
  }

  _follow(h, palm) {
    if (h.kind === 'pipette') { this.pipette.x = palm[0]; this.pipette.y = palm[1]; }
    else { this.lids[h.id].x = palm[0]; this.lids[h.id].y = palm[1]; }
  }

  _release(label, h, palm) {
    this.held.delete(label);
    const sc = this.scene;
    if (h.kind === 'pipette') {
      const r = sc.pipette.rest;
      const atRest = inZone(palm, r.grab, this.W, this.H);
      const pos = atRest ? r.grip : palm;
      Object.assign(this.pipette, { heldBy: null, atRest, x: pos[0], y: pos[1], plunger: null, flow: null, tipOver: null });
      this.plunger.reset();
      return { label, action: 'release', object: 'pipette', to: atRest ? 'rest' : 'free' };
    }
    const c = sc.containers.find(k => k.id === h.id);
    const rest = sc.lidRests[h.id];
    const lid = this.lids[h.id];
    if (inZone(palm, c.grab, this.W, this.H)) {
      Object.assign(lid, { placement: 'on', heldBy: null, x: null, y: null, atRest: false });
      return { label, action: 'release', object: `lid${h.id}`, to: 'on' };
    }
    const atRest = inZone(palm, rest.grab, this.W, this.H);
    const pos = atRest ? rest.center : palm;
    Object.assign(lid, { placement: 'placed', heldBy: null, x: pos[0], y: pos[1], atRest });
    return { label, action: 'release', object: `lid${h.id}`, to: atRest ? 'rest' : 'free' };
  }

  // ------------------------------------------------------------ ピペット

  /** ピペットの先の位置（正規化座標）。右手で持てば +x 側、左手なら −x 側。置いてあるときは右手の向き */
  pipetteTip() {
    const [dx, dy] = this.scene.pipette.tipOffsetPx;
    const s = this.pipette.heldBy === 'Left' ? -1 : 1;
    return [this.pipette.x + s * dx / this.W, this.pipette.y + dy / this.H];
  }

  _pipetteStep(gestures, palms, dt) {
    const p = this.pipette;
    p.flow = null; p.tipOver = null;
    if (p.heldBy === null) { p.plunger = null; return; }
    if (!palms.has(p.heldBy)) return;      // 持っている手が見えない間は押し子の状態を保ち、液も動かさない
    const g = gestures.get(p.heldBy);
    p.plunger = this.plunger.update(g.thumbIndexMm);
    const tip = this.pipetteTip();
    const c = this.scene.containers.find(k => inZone(tip, k.tip, this.W, this.H));
    if (!c) return;
    p.tipOver = c.id;
    // 押し子は持っている間（グー）だけ効く。蓋が載っている容器には届かない。
    // そのフレームの判定（ヒステリシスを通す前）もグーであること：手を開きかけたフレームは、ヒステリシスで
    // まだグーのままだが親指は下がっていて、離す瞬間に 1 % 出ていた（2026-12-25 の試験収録）
    if (g.type !== GESTURE.FIST || g.raw !== GESTURE.FIST || this.lids[c.id].placement === 'on') return;
    const box = { liquid: this.liquid[c.id] };
    p.flow = transfer(p, box, p.plunger, dt, { canSuck: c.id === SOURCE, canDispense: c.id === TARGET });
    this.liquid[c.id] = box.liquid;
  }

  // ------------------------------------------------------------ 状態

  /** ui/protocol.js の deriveStep に渡す状態 */
  protocolInput() {
    return {
      lidAOpen: this.lids.A.placement !== 'on',
      lidBOpen: this.lids.B.placement !== 'on',
      liquid: this.pipette.liquid > EPS,
      pipetteHeld: this.pipette.heldBy !== null,
    };
  }

  /** state.jsonl の containers（spec 第 9.4 節）。生の状態だけを書く */
  containersState() {
    return this.scene.containers.map(c => {
      const lid = this.lids[c.id];
      const held = lid.placement === 'held';
      return {
        id: c.id, Xc: c.Xc, Yc: c.Yc, Zc: c.Zc,
        lid: {
          placement: lid.placement,
          heldBy: held ? lid.heldBy : null,
          x: lid.placement === 'on' ? null : lid.x,
          y: lid.placement === 'on' ? null : lid.y,
        },
      };
    });
  }
}
