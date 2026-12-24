// シミュレータのループ。各層を順に呼ぶだけで、判定や状態を持たない（simulator/CLAUDE.md「層の分け方」）。
//
//   層 1 取得  core/camera.js        カメラを開き、解像度・露出・ホワイトバランスを固定
//   層 2 入力  core/handFrame.js     MediaPipe の結果 → HandFrame（時刻は core/clock.js の撮影時刻）
//   層 6 状態  ui/gesture.js → ui/objects.js → ui/protocol.js
//   層 7 描画  ui/render.js
//
// 層 3〜5（深度・3 次元・コンタミネーション判定）はまだつながない。収録時には学習済みのモデルが無く、
// 被験者には工程と把持のフィードバックだけを返す（simulator/CLAUDE.md「収録時の深度」）。

import { openCamera, lockExposure, lockWhiteBalance, CameraError, WIDTH, HEIGHT } from './core/camera.js';
import { MediaClock, MIN_CLOCK_SAMPLES } from './core/clock.js';
import { handFramesFromResult, intrinsicsFromCalib } from './core/handFrame.js';
import { palmCenter2d } from './core/geometry.js';
import { buildScene, layoutHash } from './ui/scene.js';
import { GestureRecognizer, selectHandsByLabel } from './ui/gesture.js';
import { Workspace } from './ui/objects.js';
import { deriveStep } from './ui/protocol.js';
import { CAPACITY } from './ui/pipette.js';
import { Renderer } from './ui/render.js';
import { Diagnostics } from './diag.js';

const CONFIG = {
  /** 較正したカメラ（A1）。ラベルで選ぶ。収録中は D405 もカメラとして見えるため */
  cameraLabel: '30c9:0030',
  calibUrl: new URL('../calib/webcam_intrinsics.json', import.meta.url),
  layoutUrl: new URL('../layout/layout.json', import.meta.url),
  tasksVision: 'https://esm.sh/@mediapipe/tasks-vision@0.10.32',
  wasm: 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.32/wasm',
  model: 'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task',
  /** ウォームアップ［秒］。MediaPipe の GPU 初期化と、時刻の定数 C・fps・明るさの測定を兼ねる */
  warmupS: 4,
  /** ウォームアップの最初の何秒を fps の計算から外すか（GPU の初期化で遅いフレームがある） */
  warmupSkipS: 1,
  /** これだけ待っても C を決める標本（MIN_CLOCK_SAMPLES）がそろわなければ止める［秒］ */
  warmupTimeoutS: 20,
  /** fps と明るさの基準（simulator/CLAUDE.md「手順」）。下回ったら警告する。収録を止めるのは収録モード */
  minFps: 29,
  minBrightness: 50,
  /** 実効 fps を測る窓［秒］ */
  fpsWindowS: 2,
  /** フレームの間がこれを超えたら「止まった」とみなす［ms］。通常は 32〜48 ms、MediaPipe が間に合わず飛ばしても 80 ms 程度 */
  stallMs: 250,
  /** 止まったことの警告を出しておく時間［ms］ */
  stallAlertMs: 10000,
};

const $ = id => document.getElementById(id);
const video = $('video');
const message = $('message');

function fail(text) {
  message.className = 'error';
  message.textContent = text;
  message.hidden = false;
}
function say(text) {
  message.className = '';
  message.textContent = text;
  message.hidden = false;
}

/** 映像の平均輝度（0〜255）。縮小して読む */
const lumaCanvas = new OffscreenCanvas(64, 48);
const lumaCtx = lumaCanvas.getContext('2d', { willReadFrequently: true });
function brightness() {
  lumaCtx.drawImage(video, 0, 0, 64, 48);
  const d = lumaCtx.getImageData(0, 0, 64, 48).data;
  let y = 0;
  for (let i = 0; i < d.length; i += 4) y += 0.299 * d[i] + 0.587 * d[i + 1] + 0.114 * d[i + 2];
  return y / (d.length / 4);
}

/** mediaTime（秒）の列 → 実効 fps */
function fpsOf(times) {
  if (times.length < 2) return null;
  const span = times[times.length - 1] - times[0];
  return span > 0 ? (times.length - 1) / span : null;
}

async function main() {
  // ---------------------------------------------------------------- 較正と配置
  say('較正と配置を読み込んでいます…');
  const intrinsics = intrinsicsFromCalib(await (await fetch(CONFIG.calibUrl)).json());
  const layoutBytes = await (await fetch(CONFIG.layoutUrl)).arrayBuffer();
  const layout = JSON.parse(new TextDecoder().decode(layoutBytes));
  const hash = await layoutHash(layoutBytes, crypto.subtle);
  const scene = buildScene(layout, intrinsics, WIDTH, HEIGHT);

  // ---------------------------------------------------------------- 層 1：カメラ
  say('カメラを開いています…');
  const cam = await openCamera(CONFIG.cameraLabel);
  video.srcObject = cam.stream;
  await video.play();
  const exposure = await lockExposure(cam.track);
  const wb = await lockWhiteBalance(cam.track, null);

  say('MediaPipe を読み込んでいます…');
  const { FilesetResolver, HandLandmarker } = await import(CONFIG.tasksVision);
  const vision = await FilesetResolver.forVisionTasks(CONFIG.wasm);
  const landmarker = await HandLandmarker.createFromOptions(vision, {
    baseOptions: { modelAssetPath: CONFIG.model, delegate: 'GPU' },
    runningMode: 'VIDEO', numHands: 2,
    minHandDetectionConfidence: 0.5, minHandPresenceConfidence: 0.5, minTrackingConfidence: 0.5,
  });

  // ---------------------------------------------------------------- 層 6・7
  const clock = new MediaClock(performance.timeOrigin);
  const gestures = new GestureRecognizer();
  const ws = new Workspace(scene);
  const renderer = new Renderer($('overlay'), {
    steps: $('steps'), instruction: $('instruction'), warning: $('warning'), alert: $('alert'), status: $('status'),
  }, scene);
  renderer.resize();
  const diag = new Diagnostics();
  window.addEventListener('resize', () => renderer.resize());
  window.addEventListener('keydown', e => {
    if (diag.key(e.key)) return;
    if (e.key === 'r' || e.key === 'R') { ws.reset(); gestures.reset(); }
    if (e.key === 'l' || e.key === 'L') renderer.showLandmarks = !renderer.showLandmarks;
    if (e.key === 'z' || e.key === 'Z') renderer.showZones = !renderer.showZones;
  });

  const s = {
    phase: 'warmup', t0Media: null, warmupTimes: [], warmupFps: null, recentTimes: [],
    luma: null, lumaAt: -Infinity, lastTs: -1, prevMedia: null, prevPalms: new Map(),
    detectErrors: 0, rejected: 0, unexpectedEntries: 0, wasUnexpected: false,
    // 止まり：フレームの間が stallMs を超えた回。ページが隠れる（ほかのウィンドウが Chrome を覆う、最小化する）と
    // Chrome は映像のコールバックを止め、その間の HandFrame は丸ごと欠ける（2026-12-24、3〜7.6 秒の空白が 4 回）。
    // 収録モードでは meta.json に残す
    prevMediaAll: null, stalls: [], hiddenCount: 0, hiddenSinceLastFrame: false, alert: null,
  };
  document.addEventListener('visibilitychange', () => {
    if (document.visibilityState === 'hidden') { s.hiddenCount += 1; s.hiddenSinceLastFrame = true; }
  });

  function status() {
    const fps = fpsOf(s.recentTimes);
    const ms = exposure.exposureTime / 10;
    return [
      ['実効 fps', fps === null ? '—' : fps.toFixed(1), fps !== null && fps < CONFIG.minFps],
      ['明るさ', s.luma === null ? '—' : s.luma.toFixed(0), s.luma !== null && s.luma < CONFIG.minBrightness],
      ['露出', `${exposure.exposureTime}（${ms.toFixed(1)} ms）固定`, false],
      ['ホワイトバランス', wb.locked ? `${wb.colorTemperature} K 固定` : `固定できず（${wb.whiteBalanceMode ?? '—'}）`, !wb.locked],
      ['時刻の定数 C', clock.frozen ? `${clock.offsetMs.toFixed(1)} ms` : '—', false],
      ['ウォームアップの fps', s.warmupFps === null ? '—' : s.warmupFps.toFixed(1), s.warmupFps !== null && s.warmupFps < CONFIG.minFps],
      ['配置', hash, false],
      ['カメラ', cam.label, false],
      ['想定外の状態に入った回数', String(s.unexpectedEntries), s.unexpectedEntries > 0],
      ['検出の失敗 / 捨てた手', `${s.detectErrors} / ${s.rejected}`, s.detectErrors + s.rejected > 0],
      ['止まった回数（合計）', `${s.stalls.length} 回（${(s.stalls.reduce((a, x) => a + x.gapMs, 0) / 1000).toFixed(1)} 秒）`, s.stalls.length > 0],
      ['ページが隠れた回数', String(s.hiddenCount), s.hiddenCount > 0],
      ...diag.statusRows(),
    ];
  }

  // ---------------------------------------------------------------- 1 フレーム
  function onFrame(now, md) {
    try { frame(md); } catch (e) { fail(`止まりました：${e.message}`); throw e; }
    video.requestVideoFrameCallback(onFrame);
  }

  function frame(md) {
    const perfNow = performance.now();   // 返却時刻（C を決めるのに使う。HandFrame の時刻には入れない）
    const mediaTime = md.mediaTime;
    s.recentTimes.push(mediaTime);
    while (s.recentTimes.length > 2 && mediaTime - s.recentTimes[0] > CONFIG.fpsWindowS) s.recentTimes.shift();
    if (perfNow - s.lumaAt > 1000) { s.luma = brightness(); s.lumaAt = perfNow; }
    if (s.prevMediaAll !== null && (mediaTime - s.prevMediaAll) * 1000 > CONFIG.stallMs) {
      const gapMs = (mediaTime - s.prevMediaAll) * 1000;
      s.stalls.push({ atEpochMs: performance.timeOrigin + perfNow, gapMs, hidden: s.hiddenSinceLastFrame, phase: s.phase });
      s.alert = {
        until: perfNow + CONFIG.stallAlertMs,
        text: `${(gapMs / 1000).toFixed(1)} 秒間、映像の処理が止まっていました`
          + (s.hiddenSinceLastFrame ? '（ページが隠れていました）' : '')
          + '。Chrome をほかのウィンドウで覆わず、前面に出したままにしてください',
      };
    }
    s.prevMediaAll = mediaTime;
    s.hiddenSinceLastFrame = false;

    // MediaPipe は単調に増える時刻を要求する（この値は記録しない）
    let ts = Math.round(perfNow);
    if (ts <= s.lastTs) ts = s.lastTs + 1;
    s.lastTs = ts;
    let result = null;
    const tDetect = performance.now();
    try { result = landmarker.detectForVideo(video, ts); } catch (e) { s.detectErrors += 1; }
    const detectMs = performance.now() - tDetect;

    if (s.phase === 'warmup') {
      if (s.t0Media === null) s.t0Media = mediaTime;
      const t = mediaTime - s.t0Media;
      clock.addSample(perfNow, mediaTime);
      if (t >= CONFIG.warmupSkipS) s.warmupTimes.push(mediaTime);
      say(`準備しています（${Math.max(0, CONFIG.warmupS - t).toFixed(0)} 秒）…`);
      // 遅い環境では 4 秒で標本がそろわない。そろうまで続け、そろわないまま長引けば止める
      if (clock.samples.length < MIN_CLOCK_SAMPLES) {
        if (t >= CONFIG.warmupTimeoutS) {
          throw new Error(`${t.toFixed(0)} 秒でフレームが ${clock.samples.length} 枚しか来ない（${(clock.samples.length / t).toFixed(1)} fps）。`
            + 'カメラか MediaPipe が遅すぎる');
        }
        return;
      }
      if (t >= CONFIG.warmupS) {
        clock.freeze();
        s.warmupFps = fpsOf(s.warmupTimes);
        s.phase = 'run';
        message.hidden = true;
      }
      return;
    }

    // 層 2：HandFrame（撮影時刻）
    const built = result ? handFramesFromResult(result, clock.timestampMs(mediaTime), intrinsics, video.videoWidth, video.videoHeight)
      : { frames: [], rejected: [] };
    s.rejected += built.rejected.length;
    const frames = built.frames;

    // 層 6：ジェスチャ → 把持 → 工程
    const byLabel = selectHandsByLabel(frames, s.prevPalms, palmCenter2d);
    const palms = new Map([...byLabel].map(([label, hf]) => [label, palmCenter2d(hf)]));
    s.prevPalms = palms;
    const g = gestures.update(byLabel);
    const dt = s.prevMedia === null ? 0 : Math.min(0.1, Math.max(0, mediaTime - s.prevMedia));
    s.prevMedia = mediaTime;
    ws.update(g, palms, dt);
    const step = deriveStep(ws.protocolInput());
    if (step.unexpected && !s.wasUnexpected) s.unexpectedEntries += 1;
    s.wasUnexpected = step.unexpected;
    const done = step.step === 1 && !step.unexpected && ws.liquid.B >= CAPACITY - 1e-6;

    // 層 7：描画
    const selected = new Set(byLabel.values());
    const tDraw = performance.now();
    renderer.draw({
      hands: frames.map(hf => ({
        hf, selected: selected.has(hf),
        gesture: selected.has(hf) ? g.get(hf.handedness) : null,
        hover: selected.has(hf) && !ws.held.has(hf.handedness) ? ws.grabTarget(palms.get(hf.handedness)) : null,
      })),
      ws, step, done, status: status(),
      alert: s.alert && perfNow < s.alert.until ? s.alert.text : '',
    });
    const tEnd = performance.now();
    diag.frame({ perf: perfNow, md, detectMs, drawMs: tEnd - tDraw, frameMs: tEnd - perfNow, byLabel, gestures: g, ws });
  }

  video.requestVideoFrameCallback(onFrame);
}

if (!('requestVideoFrameCallback' in HTMLVideoElement.prototype)) {
  fail('このブラウザには requestVideoFrameCallback がありません。Chrome で開いてください。');
} else {
  main().catch(e => {
    console.error(e);
    fail(e instanceof CameraError ? e.message : `起動できませんでした：${e.message}`);
  });
}
