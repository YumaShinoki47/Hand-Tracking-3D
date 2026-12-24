// 層 1：取得。内蔵カメラを開き、解像度・露出・ホワイトバランスを固定して、実際の値を読み戻す。
//
// navigator.mediaDevices だけを使い、DOM（document・window・video 要素）は触らない。
// video 要素につなぐのは app.js の仕事。理由と実測は simulator/CLAUDE.md「カメラの設定」。

export const WIDTH = 640;
export const HEIGHT = 480;
/** 30 fps を保てる最も長い段。このカメラは 2 の累乗秒の段に切り上げる（330 を要求すると 625 になる） */
export const EXPOSURE_TIME = 312.5;
/** 読み戻した exposureTime の上限（単位 100 µs）。1/30 秒 = 333 */
export const MAX_EXPOSURE_TIME = 333;

export class CameraError extends Error {
  constructor(message) { super(message); this.name = 'CameraError'; }
}

/**
 * 較正したカメラを、ラベルで選んで 640 × 480（exact）で開く。
 *
 * ラベルで選ぶ理由：収録中は D405 もカメラとして見えている。既定のカメラに任せると D405 のカラーを
 * 開くことがあり、内部パラメータがまったく当てはまらないまま黙って動く。
 *
 * @param {string} labelMatch ラベルに含まれるべき文字列（例 '30c9:0030'）
 * @returns {Promise<{stream: MediaStream, track: MediaStreamTrack, label: string, settings: object}>}
 */
export async function openCamera(labelMatch) {
  const md = navigator.mediaDevices;
  let devices = (await md.enumerateDevices()).filter(d => d.kind === 'videoinput');
  if (devices.length && devices.every(d => !d.label)) {
    // ラベルは許可を得るまで空。一度開いて許可を得てから数え直す
    const s = await md.getUserMedia({ video: true, audio: false });
    s.getTracks().forEach(t => t.stop());
    devices = (await md.enumerateDevices()).filter(d => d.kind === 'videoinput');
  }
  const dev = devices.find(d => d.label.includes(labelMatch));
  if (!dev) {
    const names = devices.map(d => `「${d.label || '（名前なし）'}」`).join('、') || 'なし';
    throw new CameraError(`較正したカメラ（${labelMatch}）が見つからない。見えているカメラ：${names}`);
  }
  let stream;
  try {
    stream = await md.getUserMedia({
      video: { deviceId: { exact: dev.deviceId }, width: { exact: WIDTH }, height: { exact: HEIGHT }, frameRate: { ideal: 30 } },
      audio: false,
    });
  } catch (e) {
    throw new CameraError(`カメラを ${WIDTH}×${HEIGHT} で開けない（${e.name}：${e.message}）。ほかのアプリが使っていないか確かめる`);
  }
  const track = stream.getVideoTracks()[0];
  const settings = track.getSettings();
  if (settings.width !== WIDTH || settings.height !== HEIGHT) {
    stream.getTracks().forEach(t => t.stop());
    throw new CameraError(`解像度が ${settings.width}×${settings.height}。較正は ${WIDTH}×${HEIGHT}`);
  }
  return { stream, track, label: dev.label, settings };
}

/**
 * 露出を手動で固定し、読み戻して確かめる。30 fps を保てなければ投げる。
 * @returns {Promise<{exposureMode: string, exposureTime: number}>} 読み戻した値
 */
export async function lockExposure(track, exposureTime = EXPOSURE_TIME) {
  const caps = track.getCapabilities ? track.getCapabilities() : {};
  if (!Array.isArray(caps.exposureMode) || !caps.exposureMode.includes('manual') || !caps.exposureTime) {
    throw new CameraError('このカメラは露出を手動にできない。自動露出は暗いと fps を落とすので、このまま進めない');
  }
  await track.applyConstraints({ advanced: [{ exposureMode: 'manual', exposureTime }] });
  const s = track.getSettings();
  if (s.exposureMode !== 'manual' || !(s.exposureTime <= MAX_EXPOSURE_TIME)) {
    throw new CameraError(`露出を固定できなかった（読み戻し：${s.exposureMode} / ${s.exposureTime}、要求 ${exposureTime}、上限 ${MAX_EXPOSURE_TIME}）`);
  }
  return { exposureMode: s.exposureMode, exposureTime: s.exposureTime };
}

/**
 * ホワイトバランスを固定する。kelvin が null なら、いま自動で選ばれている色温度で固定する。
 * 固定できなければ投げずに locked: false を返す（fps には効かないので止めない。meta.json に残す）。
 * @returns {Promise<{locked: boolean, whiteBalanceMode: string|null, colorTemperature: number|null}>}
 */
export async function lockWhiteBalance(track, kelvin = null) {
  const caps = track.getCapabilities ? track.getCapabilities() : {};
  const before = track.getSettings();
  if (!Array.isArray(caps.whiteBalanceMode) || !caps.whiteBalanceMode.includes('manual') || !caps.colorTemperature) {
    return { locked: false, whiteBalanceMode: before.whiteBalanceMode ?? null, colorTemperature: before.colorTemperature ?? null };
  }
  const k = kelvin ?? before.colorTemperature;
  if (!Number.isFinite(k)) {
    return { locked: false, whiteBalanceMode: before.whiteBalanceMode ?? null, colorTemperature: null };
  }
  await track.applyConstraints({ advanced: [{ whiteBalanceMode: 'manual', colorTemperature: k }] });
  const s = track.getSettings();
  return { locked: s.whiteBalanceMode === 'manual', whiteBalanceMode: s.whiteBalanceMode ?? null, colorTemperature: s.colorTemperature ?? null };
}
