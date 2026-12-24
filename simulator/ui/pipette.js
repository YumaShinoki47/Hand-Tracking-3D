// 層 6：ピペットの液量の物理。environments/env-4/js/main.js の animate() に直書きされていたもの（約 60 行、
// ネスト 5 段）を取り出した。値は env-4 のまま（m を mm に直しただけ）。
//
// 吸う：親指の先と手のひら中心の距離（worldLandmarks）が SUCK_EXTENT_MM より大きい（親指を伸ばす＝押し子を離す）
// 出す：親指 IP 関節の曲がりの cos が DISPENSE_BEND_COS 未満（親指を曲げる＝押し子を押す）。吸うが優先
// どちらも EMA で平滑化する。平滑化は ui/ でだけ行う（simulator/CLAUDE.md「平滑化」）。
//
// DOM を触らない。

export const CAPACITY = 100;
export const FILL_S = 3;              // 空 → 満タン［秒］
export const DRAIN_S = 3;             // 満タン → 空［秒］
export const SUCK_EXTENT_MM = 70;     // env-4 は 0.07 m
export const DISPENSE_BEND_COS = 0.5; // 約 60° 以上の屈曲
export const EMA_ALPHA = 0.35;
/** これより少ない液は無いものとみなす（浮動小数の端数で「液あり」が残らないように） */
export const EPS = 1e-6;

/** 押し子の状態。持ち替えるたびに reset() する */
export class PlungerFilter {
  constructor() { this.reset(); }
  reset() { this.extent = null; this.bend = null; }

  /** @returns {'suck' | 'dispense' | null} */
  update(extentMm, bendCos) {
    if (extentMm !== null && extentMm !== undefined) {
      this.extent = this.extent === null ? extentMm : EMA_ALPHA * extentMm + (1 - EMA_ALPHA) * this.extent;
    }
    if (bendCos !== null && bendCos !== undefined) {
      this.bend = this.bend === null ? bendCos : EMA_ALPHA * bendCos + (1 - EMA_ALPHA) * this.bend;
    }
    if (this.extent !== null && this.extent > SUCK_EXTENT_MM) return 'suck';
    if (this.bend !== null && this.bend < DISPENSE_BEND_COS) return 'dispense';
    return null;
  }
}

/**
 * dt 秒の間に、ピペットと容器の間で液を動かす。容器は開いていること（呼ぶ側が確かめる）。
 * 液の総量は保存される。
 * @param {{liquid: number}} pipette
 * @param {{liquid: number}} container
 * @param {'suck' | 'dispense'} mode
 * @returns {number} ピペットの液の増分（吸えば正、出せば負）
 */
export function transfer(pipette, container, mode, dt) {
  let delta = 0;
  if (mode === 'suck') {
    delta = Math.min((CAPACITY / FILL_S) * dt, CAPACITY - pipette.liquid, container.liquid);
  } else if (mode === 'dispense') {
    delta = -Math.min((CAPACITY / DRAIN_S) * dt, pipette.liquid);
  }
  if (delta === 0) return 0;
  pipette.liquid += delta;
  container.liquid -= delta;
  if (pipette.liquid < EPS) { container.liquid += pipette.liquid; pipette.liquid = 0; }
  if (container.liquid < EPS) { pipette.liquid += container.liquid; container.liquid = 0; }
  return delta;
}
