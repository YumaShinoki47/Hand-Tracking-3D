// HandFrame と DepthEstimate の検証（spec/handframe.md 第 3・4 節）。pipeline/core/handframe.py と対。
// HandFrame を MediaPipe の結果から組み立てる関数は、収録モードを作る段（stage 2）でここに足す。

export const N_LANDMARKS = 21;
export const CALIB_WIDTH = 640;
export const CALIB_HEIGHT = 480;
export const DEPTH_SOURCES = ['model', 'geometric', 'constant', 'sensor'];

/** 仕様を満たさない HandFrame / DepthEstimate。生成を失敗させる。 */
export class HandFrameError extends Error {
  constructor(message) { super(message); this.name = 'HandFrameError'; }
}

const finite = v => typeof v === 'number' && Number.isFinite(v);

/**
 * 失敗なら HandFrameError を投げる。通れば警告の配列（空でもよい）を返す。
 * @param {object} hf
 * @param {[number, number]} calibSize 較正時の解像度
 */
export function validateHandFrame(hf, calibSize = [CALIB_WIDTH, CALIB_HEIGHT]) {
  if (!finite(hf.timestampMs)) throw new HandFrameError('timestampMs が有限の数でない');
  if (hf.width !== calibSize[0] || hf.height !== calibSize[1]) {
    throw new HandFrameError(`解像度 ${hf.width}×${hf.height} が較正時の ${calibSize[0]}×${calibSize[1]} と一致しない`);
  }
  const k = hf.intrinsics;
  if (!k || !['fx', 'fy', 'cx', 'cy'].every(n => finite(k[n]))) throw new HandFrameError('intrinsics の fx・fy・cx・cy が有限の数でない');
  if (!(k.fx > 0 && k.fy > 0)) throw new HandFrameError('intrinsics の fx・fy が正でない');
  if (!Array.isArray(k.dist) || k.dist.length !== 5 || !k.dist.every(finite)) throw new HandFrameError('intrinsics.dist が有限の数 5 つでない');
  if (hf.handedness !== 'Left' && hf.handedness !== 'Right') throw new HandFrameError('handedness が "Left" / "Right" でない');
  if (!(finite(hf.handednessScore) && hf.handednessScore >= 0 && hf.handednessScore <= 1)) throw new HandFrameError('handednessScore が 0〜1 の数でない');
  const lm = hf.landmarks;
  if (!Array.isArray(lm) || lm.length !== N_LANDMARKS) throw new HandFrameError('landmarks の長さが 21 でない');
  if (!lm.every(p => p && finite(p.x) && finite(p.y))) throw new HandFrameError('landmarks に有限でない値がある');
  const wl = hf.worldLandmarks;
  if (wl !== null) {
    if (!Array.isArray(wl) || wl.length !== N_LANDMARKS) throw new HandFrameError('worldLandmarks が null でも長さ 21 でもない');
    if (!wl.every(p => p && finite(p.x) && finite(p.y) && finite(p.z))) throw new HandFrameError('worldLandmarks に有限でない値がある');
  }
  const out = lm.filter(p => !(p.x >= 0 && p.x <= 1 && p.y >= 0 && p.y <= 1)).length;
  return out ? [`landmarks の ${out} 点が 0〜1 の範囲外`] : [];
}

/** 失敗なら HandFrameError を投げる。 */
export function validateDepthEstimate(de, hf) {
  if (de.timestampMs !== hf.timestampMs) throw new HandFrameError('DepthEstimate の timestampMs が HandFrame と一致しない');
  if (!DEPTH_SOURCES.includes(de.source)) throw new HandFrameError('source が不正');
  if (!(finite(de.wristDepthMm) && de.wristDepthMm > 0)) throw new HandFrameError('wristDepthMm が正の有限の数でない');
  if (!Array.isArray(de.valid) || de.valid.length !== N_LANDMARKS || !de.valid.every(v => typeof v === 'boolean')) {
    throw new HandFrameError('valid が真偽値 21 個でない');
  }
  const per = de.perLandmarkDepthMm;
  if (per !== null && (!Array.isArray(per) || per.length !== N_LANDMARKS || !per.every(finite))) {
    throw new HandFrameError('perLandmarkDepthMm が null でも有限の数 21 個でもない');
  }
}
