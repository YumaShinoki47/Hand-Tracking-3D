// 層 6：ピペットの押し子と液量の物理。
//
// 押し子は「親指が上がっているか、下がっているか」の 2 状態（2026-12-24、実測で決めた）：
//   上がっている＝押し子を離している → 先が液のある容器の上なら吸う
//   下がっている＝押し子を押している → 先が容器の上なら出す（普通に握った状態もこちら）
//
// **吸うのは A（液の元）からだけ、出すのは B（移し先）へだけ**（2026-12-25、試験収録の結果で改めた）。
// 本物のピペットなら、A の上で親指を下げれば A に戻り、B の上で親指を上げれば B から吸い戻す。試験収録では
// これが邪魔をした：ピペットを離す瞬間に A へ 1 % 出る、出し終えた B の上で親指を上げて 20 % 吸い戻す、
// A に 1.06 残って試行が「完了」にならない。収録の目的は手の動きを集めることで、ピペットの手技を教えることでは
// ないので、液は A → B の一方向にだけ動かす。
//
// 量は親指の先から人差し指の第 2 関節（PIP）までの距離（worldLandmarks、mm）。2026-12-24 の診断の記録
// （data/spike/diag_2026-12-24T07-06-30-340Z.csv、1 名、ピペットを持った姿勢で約 100 秒）で、
//   親指を立てる：50〜65 mm（手のひらを横に向けたときが 50 mm で最も小さい）
//   普通に握る・押す：27 mm 以下（区間の移り変わりを除く）
// 「普通に握る」と「押す」はどの量でも見分けられなかった（AUC 0.45〜0.59）。env-4 の判定（吸う：親指の先と
// 手のひら中心の距離 > 70 mm、出す：IP 関節の曲がり cos < 0.5）では、握っているだけで 35 % が「吸う」、
// 押しても 18 % しか「出す」にならなかった。
// しきい値の間（35〜42 mm）は前の状態を保つ（ヒステリシス）。手の大きさで割った比にするかは、ほかの被験者の
// データで決める（simulator/CLAUDE.md）。
//
// DOM を触らない。

export const CAPACITY = 100;
export const FILL_S = 3;              // 空 → 満タン［秒］
export const DRAIN_S = 3;             // 満タン → 空［秒］
/** これを超えたら親指が上がった（押し子を離した）とみなす［mm］ */
export const THUMB_UP_ABOVE_MM = 42;
/** これを下回ったら親指が下がった（押し子を押した）とみなす［mm］ */
export const THUMB_DOWN_BELOW_MM = 35;
/** これより少ない液は無いものとみなす（浮動小数の端数で「液あり」が残らないように） */
export const EPS = 1e-6;
/** 液の元（吸える容器）と移し先（出せる容器） */
export const SOURCE = 'A';
export const TARGET = 'B';

/** 押し子の状態。持ち替えるたびに reset() する。掴んだ直後はグーなので「押している」から始める */
export class Plunger {
  constructor() { this.reset(); }
  reset() { this.state = 'down'; }

  /**
   * @param {number|null} thumbIndexMm 親指の先から人差し指の PIP までの距離。null なら状態を保つ
   * @returns {'up' | 'down'}
   */
  update(thumbIndexMm) {
    if (thumbIndexMm !== null && thumbIndexMm !== undefined) {
      if (thumbIndexMm > THUMB_UP_ABOVE_MM) this.state = 'up';
      else if (thumbIndexMm < THUMB_DOWN_BELOW_MM) this.state = 'down';
    }
    return this.state;
  }
}

/**
 * dt 秒の間に、ピペットと容器の間で液を動かす。容器は開いていること（呼ぶ側が確かめる）。
 * 液の総量は保存される。
 * @param {{liquid: number}} pipette
 * @param {{liquid: number}} container
 * @param {'up' | 'down'} plunger up なら吸う、down なら出す
 * @param {{canSuck?: boolean, canDispense?: boolean}} [allow] この容器から吸えるか・へ出せるか（SOURCE・TARGET）
 * @returns {'suck' | 'dispense' | null} 実際に液が動いた向き
 */
export function transfer(pipette, container, plunger, dt, { canSuck = true, canDispense = true } = {}) {
  let delta = 0;
  if (plunger === 'up' && canSuck) {
    delta = Math.min((CAPACITY / FILL_S) * dt, CAPACITY - pipette.liquid, container.liquid);
  } else if (plunger === 'down' && canDispense) {
    delta = -Math.min((CAPACITY / DRAIN_S) * dt, pipette.liquid);
  }
  if (!(Math.abs(delta) > 0)) return null;
  pipette.liquid += delta;
  container.liquid -= delta;
  if (pipette.liquid < EPS) { container.liquid += pipette.liquid; pipette.liquid = 0; }
  if (container.liquid < EPS) { pipette.liquid += container.liquid; container.liquid = 0; }
  return delta > 0 ? 'suck' : 'dispense';
}
