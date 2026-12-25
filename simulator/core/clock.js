// フレームの時刻（spec/handframe.md 第 3 節「時刻」）。
//
//   timestampMs = performance.timeOrigin + mediaTime × 1000 + C
//
// C はセッションの定数［ms］。ウォームアップ区間で「返却時刻（performance.now()）− mediaTime × 1000」の
// 中央値をとって決め、セッション中は変えない。更新し続けると、返却時刻の揺れ（標準偏差 5.5 ms）を持ち込み直す。
//
// **撮像時刻ではない。** C を返却時刻から決めるので、撮像から返却までの遅れの分だけ後ろにずれる（一定。試験収録で
// 約 30 ms）。D405 と突き合わせるときは、A6 の推定値 L を足す（pipeline/sync/offset.py）。
//
// DOM を触らない。performance も受け取った値だけを使う（Node でテストできるように）。
// この関数は spec が定める HandFrame の生成手続きの一部だが、Python 側は時刻を作らない（記録を読むだけ）ので 1 実装。

/** 中央値を求めるのに要る最小の標本数。30 fps で 1 秒。 */
export const MIN_CLOCK_SAMPLES = 30;

export class MediaClock {
  /** @param {number} timeOriginMs performance.timeOrigin */
  constructor(timeOriginMs) {
    this.timeOriginMs = timeOriginMs;
    this.samples = [];
    this.offsetMs = null;   // C。freeze() で決まる
  }

  /**
   * ウォームアップ中、映像フレームごとに呼ぶ。
   * @param {number} perfNowMs コールバックの中で読んだ performance.now()
   * @param {number} mediaTimeS rVFC の metadata.mediaTime（秒）
   */
  addSample(perfNowMs, mediaTimeS) {
    if (this.offsetMs !== null) throw new Error('C は決定済み。セッション中は変えない');
    if (!Number.isFinite(perfNowMs) || !Number.isFinite(mediaTimeS)) return;
    this.samples.push(perfNowMs - mediaTimeS * 1000);
  }

  get frozen() { return this.offsetMs !== null; }

  /** C を決める。標本が足りなければ投げる。@returns {number} C［ms］ */
  freeze() {
    if (this.offsetMs !== null) return this.offsetMs;
    if (this.samples.length < MIN_CLOCK_SAMPLES) {
      throw new Error(`C を決める標本が ${this.samples.length} 個しかない（${MIN_CLOCK_SAMPLES} 個以上要る）`);
    }
    const s = [...this.samples].sort((a, b) => a - b);
    const n = s.length;
    this.offsetMs = n % 2 ? s[(n - 1) / 2] : (s[n / 2 - 1] + s[n / 2]) / 2;
    return this.offsetMs;
  }

  /** フレームの時刻（エポックミリ秒、A6 の補正前）。C が決まる前に呼ぶと投げる。 */
  timestampMs(mediaTimeS) {
    if (this.offsetMs === null) throw new Error('C が決まっていない（ウォームアップの後に呼ぶ）');
    return this.timeOriginMs + mediaTimeS * 1000 + this.offsetMs;
  }

  /** 返却時刻（エポックミリ秒）。診断用（frame_times.csv）。 */
  returnTimeMs(perfNowMs) {
    return this.timeOriginMs + perfNowMs;
  }
}
