// 層 6：ピペットの押し子と液量の物理。
//
// 押し子は「親指が上がっているか、下がっているか」の 2 状態（2026-12-24、実測で決めた）：
//   上がっている＝押し子を離している → 先が液のある容器の上なら吸う
//   下がっている＝押し子を押している → 先が容器の上なら出す（普通に握った状態もこちら）
//
// **吸うのは A（液の元）からだけ、出すのは B（移し先）へだけ**（2026-12-25、試験収録の結果で改めた）。
// 本物のピペットなら、A の上で親指を下げれば A に戻り、B の上で親指を上げれば B から吸い戻す。試験収録では
// これが邪魔をした：ピペットを離す瞬間に A へ 1 % 出る、出し終えた B の上で親指を上げて 20 % 吸い戻す、
// A に 1.06 残って試行が「完了」にならない。このシステムの訓練対象は無菌操作（開いた容器の上に手をかざさない）で、
// 押し子の手技（吸い戻し・戻し入れ）は別の技能なので、液は A → B の一方向にだけ動かす。
// 残った 1.06 は 1 フレーム分の流量（100 / 3 × 31.9 ms）で、浮動小数の端数ではない（端数は EPS が片づける）。
//
// 量は親指の先から人差し指の第 2 関節（PIP）までの距離（worldLandmarks、mm）。2026-12-24 の診断の記録
// （data/spike/diag_2026-12-24T07-06-30-340Z.csv、1 名、ピペットを持った姿勢で約 100 秒）で、
//   親指を立てる：50〜65 mm（手のひらを横に向けたときが 50 mm で最も小さい）
//   普通に握る・押す：27 mm 以下（区間の移り変わりを除く）
// 「普通に握る」と「押す」はどの量でも見分けられなかった（AUC 0.45〜0.59）。env-4 の判定（吸う：親指の先と
// 手のひら中心の距離 > 70 mm、出す：IP 関節の曲がり cos < 0.5）では、握っているだけで 35 % が「吸う」、
// 押しても 18 % しか「出す」にならなかった。
// しきい値の間（35〜42 mm）は前の状態を保つ（ヒステリシス）。
//
// **しきい値はセッションごとに 1 回だけ、手の大きさに合わせる**（2026-12-25、指示元の指摘）。42 / 35 mm は実験者
// 1 名（手振りの区間の L_mp 184.9 mm）で決めた値で、手の小さい被験者では親指を立てても 42 mm に届かないおそれが
// ある（手長 160 mm の比例計算で 43〜55 mm）。手振りの区間の L_mp の中央値 ÷ 184.9 を両方のしきい値に掛ける。
// フレームごとに割る方式は採らない：L_mp はフレームごとに約 6 % 揺れ、立てる・下げるの分かれ方が悪くなった
// （分離の指標 3.2 → 2.5、2026-12-24）。
//
// DOM を触らない。

export const CAPACITY = 100;
export const FILL_S = 3;              // 空 → 満タン［秒］
export const DRAIN_S = 3;             // 満タン → 空［秒］
/** これを超えたら親指が上がった（押し子を離した）とみなす［mm］。手の大きさが基準と同じときの値 */
export const THUMB_UP_ABOVE_MM = 42;
/** これを下回ったら親指が下がった（押し子を押した）とみなす［mm］。手の大きさが基準と同じときの値 */
export const THUMB_DOWN_BELOW_MM = 35;
/** 上の 2 つを決めた手の大きさ：MediaPipe の手長 L_mp（spec 第 6.6 節）の、手振りの区間の中央値［mm］。
 *  ノギスの実測（188 mm）ではない。しきい値も L_mp も worldLandmarks の大きさで測っているので、同じものさしで比べる */
export const REFERENCE_HAND_LENGTH_MM = 184.9;
/** 手の大きさを決めるのに要る最小の標本数（30 fps で 3 秒） */
export const MIN_HAND_LENGTH_SAMPLES = 90;
/** これより少ない液は無いものとみなす（浮動小数の端数で「液あり」が残らないように） */
export const EPS = 1e-6;
/** 液の元（吸える容器）と移し先（出せる容器） */
export const SOURCE = 'A';
export const TARGET = 'B';

/** 押し子の状態。持ち替えるたびに reset() する。掴んだ直後はグーなので「押している」から始める */
export class Plunger {
  constructor() { this.calibrate([]); this.reset(); }
  /** 状態だけを戻す。しきい値は変えない（試行をまたいで同じ） */
  reset() { this.state = 'down'; }

  /**
   * しきい値を手の大きさに合わせる。セッションで 1 回、手振りの区間の終わりに呼ぶ。
   * @param {number[]} handLengthsMm 右手だけが映っていたフレームの L_mp。MIN_HAND_LENGTH_SAMPLES 個に届かなければ
   *   合わせない（倍率 1、handLengthMm は null）
   */
  calibrate(handLengthsMm) {
    const v = handLengthsMm.filter(x => Number.isFinite(x) && x > 0).sort((a, b) => a - b);
    const n = v.length;
    this.handLengthSamples = n;
    this.handLengthMm = n < MIN_HAND_LENGTH_SAMPLES ? null : n % 2 ? v[(n - 1) / 2] : (v[n / 2 - 1] + v[n / 2]) / 2;
    this.scale = this.handLengthMm === null ? 1 : this.handLengthMm / REFERENCE_HAND_LENGTH_MM;
    this.upAboveMm = THUMB_UP_ABOVE_MM * this.scale;
    this.downBelowMm = THUMB_DOWN_BELOW_MM * this.scale;
  }

  /**
   * @param {number|null} thumbIndexMm 親指の先から人差し指の PIP までの距離。null なら状態を保つ
   * @returns {'up' | 'down'}
   */
  update(thumbIndexMm) {
    if (thumbIndexMm !== null && thumbIndexMm !== undefined) {
      if (thumbIndexMm > this.upAboveMm) this.state = 'up';
      else if (thumbIndexMm < this.downBelowMm) this.state = 'down';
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
