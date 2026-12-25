// シミュレータのループ。各層を順に呼ぶだけで、判定や状態を持たない（simulator/CLAUDE.md「層の分け方」）。
//
//   層 1 取得  core/camera.js        カメラを開き、解像度・露出・ホワイトバランスを固定
//   層 2 入力  core/handFrame.js     MediaPipe の結果 → HandFrame（時刻は core/clock.js のフレームの時刻）
//   層 6 状態  ui/gesture.js → ui/objects.js → ui/protocol.js
//   層 7 描画  ui/render.js、収録 ui/recorder.js（書き出し）・ui/recordPanel.js（横の欄）
//
// 層 3〜5（深度・3 次元・コンタミネーション判定）はまだつながない。収録時には学習済みのモデルが無く、
// 被験者には工程と把持のフィードバックだけを返す（simulator/CLAUDE.md「収録時の深度」）。
//
// 収録モードは URL に ?record を付けて開く（例：http://localhost:8080/simulator/?record&subject=pilot）。

import { openCamera, lockExposure, lockWhiteBalance, CameraError, WIDTH, HEIGHT } from './core/camera.js';
import { MediaClock, MIN_CLOCK_SAMPLES } from './core/clock.js';
import { handFramesFromResult, intrinsicsFromCalib } from './core/handFrame.js';
import { handLengthMp, palmCenter2d } from './core/geometry.js';
import { buildScene, layoutHash } from './ui/scene.js';
import { GestureRecognizer, selectHandsByLabel } from './ui/gesture.js';
import { Workspace } from './ui/objects.js';
import { deriveStep } from './ui/protocol.js';
import { CAPACITY, REFERENCE_HAND_LENGTH_MM } from './ui/pipette.js';
import { Renderer } from './ui/render.js';
import {
  FILES, FRAME_TIMES_COLUMNS, WAVE_S, FLUSH_MS, GATE,
  RateMeter, WarningLog, SessionWriter, gateChecks, sessionName, stateRecord, frameTimesRow,
} from './ui/recorder.js';
import { RecordPanel } from './ui/recordPanel.js';
import { Diagnostics } from './diag.js';

const CONFIG = {
  /** 較正したカメラ（A1）。ラベルで選ぶ。収録中は D405 もカメラとして見えるため */
  cameraLabel: '30c9:0030',
  calibUrl: new URL('../calib/webcam_intrinsics.json', import.meta.url),
  layoutUrl: new URL('../layout/layout.json', import.meta.url),
  tasksVision: 'https://esm.sh/@mediapipe/tasks-vision@0.10.32',
  wasm: 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.32/wasm',
  model: 'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task',
  /** MediaPipe の設定。meta.json にも残す */
  landmarker: { numHands: 2, minHandDetectionConfidence: 0.5, minHandPresenceConfidence: 0.5, minTrackingConfidence: 0.5 },
  /** ウォームアップ［秒］。MediaPipe の GPU 初期化と、時刻の定数 C・fps・明るさの測定を兼ねる */
  warmupS: 4,
  /** ウォームアップの最初の何秒を fps の計算から外すか（GPU の初期化で遅いフレームがある） */
  warmupSkipS: 1,
  /** これだけ待っても C を決める標本（MIN_CLOCK_SAMPLES）がそろわなければ止める［秒］ */
  warmupTimeoutS: 20,
  /** fps を測る窓［秒］。fps・明るさの基準は ui/recorder.js の GATE（開始の関門と収録中の警告に共通） */
  rateWindowS: 5,
  /** フレームの間がこれを超えたら「止まった」とみなす［ms］。通常は 32〜48 ms、MediaPipe が間に合わず飛ばしても 80 ms 程度 */
  stallMs: 250,
  /** 止まったことの警告を出しておく時間［ms］ */
  stallAlertMs: 10000,
  /** 確認用の動画（simulator/CLAUDE.md「保存の方法」：10 分で約 190 MB） */
  video: { mimeType: 'video/webm;codecs=vp9', videoBitsPerSecond: 2_500_000, timesliceMs: 1000 },
};

const params = new URLSearchParams(location.search);
const RECORD_MODE = params.has('record');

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

const mmss = sec => `${Math.floor(sec / 60)}:${String(Math.floor(sec % 60)).padStart(2, '0')}`;

async function main() {
  // ---------------------------------------------------------------- 較正と配置
  say('較正と配置を読み込んでいます…');
  const calib = await (await fetch(CONFIG.calibUrl)).json();
  const intrinsics = intrinsicsFromCalib(calib);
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
    runningMode: 'VIDEO', ...CONFIG.landmarker,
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

  const s = {
    phase: 'warmup', t0Media: null, warmupTimes: [], warmupFps: null, warmupLuma: null,
    rate: new RateMeter(CONFIG.rateWindowS),
    luma: null, lumaAt: -Infinity, lastTs: -1, prevMedia: null, prevPalms: new Map(),
    detectErrors: 0, rejected: 0, unexpectedEntries: 0, wasUnexpected: false,
    // 止まり：フレームの間が stallMs を超えた回。ページが隠れる（ほかのウィンドウが Chrome を覆う、最小化する）と
    // Chrome は映像のコールバックを止め、その間の HandFrame は丸ごと欠ける（2026-12-24、3〜7.6 秒の空白が 4 回）
    prevMediaAll: null, stalls: [], hiddenCount: 0, hiddenSinceLastFrame: false, alert: null,
    /** 収録中のセッション（収録モードで開始したあと）。null なら記録しない */
    rec: null,
  };

  // ---------------------------------------------------------------- 収録モード
  const panel = RECORD_MODE ? new RecordPanel(document, {
    subject: params.get('subject') ?? '',
    onStart: subject => startSession(subject).catch(e => {
      panel.setBusy(false);
      if (e && e.name === 'AbortError') return;    // フォルダを選ばずに閉じた
      console.error(e);
      s.alert = { until: performance.now() + CONFIG.stallAlertMs, text: `収録を始められませんでした：${e.message}` };
    }),
    onStop: () => stopSession().catch(e => {
      console.error(e);
      panel.setBusy(false);
      s.alert = { until: Infinity, text: `収録の終了で失敗しました：${e.message}。parts/ に途中までが残っています` };
    }),
  }) : null;

  /** 収録の開始。ボタンを押した直後に呼ばれる（フォルダを選ぶ画面はユーザーの操作の中でしか開けない） */
  async function startSession(subject) {
    if (s.rec) return;
    panel.setBusy(true);
    const gatesAtStart = currentGates();
    if (!gatesAtStart.every(c => c.ok)) throw new Error('開始の条件を満たしていない');
    const parent = await window.showDirectoryPicker({ id: 'hand-tracking-raw', mode: 'readwrite' });
    const name = sessionName(subject, new Date());
    const writer = await SessionWriter.create(parent, name);
    writer.text(FILES.frameTimes, FRAME_TIMES_COLUMNS.join(','));

    const rec = {
      subject, name, parentName: parent.name, writer, status: 'recording',
      phase: 'wave', wavePrevMedia: null, waveRightOnlyS: 0, waveHandLengths: [], frame: 0, trial: 0, trials: [],
      wallStartEpochMs: Date.now(), wallEndEpochMs: null,
      firstTs: null, lastTs: null, waveStartMs: null, waveEndMs: null,
      handFrames: 0, rejected: 0, detectErrors: 0, unexpectedEntries: 0,
      stallsFrom: s.stalls.length, hiddenFrom: s.hiddenCount,
      warnings: new WarningLog(),
      gatesAtStart: gatesAtStart.map(({ key, value, ok }) => ({ key, value, ok })),
      video: { mimeType: null, videoBitsPerSecond: CONFIG.video.videoBitsPerSecond, startEpochMs: null, chunks: 0, error: null },
      recorder: null, timer: null,
    };

    // 確認用の動画
    const mime = MediaRecorder.isTypeSupported(CONFIG.video.mimeType) ? CONFIG.video.mimeType : 'video/webm';
    rec.video.mimeType = mime;
    const mr = new MediaRecorder(cam.stream, { mimeType: mime, videoBitsPerSecond: CONFIG.video.videoBitsPerSecond });
    mr.ondataavailable = e => { if (e.data && e.data.size) { writer.blob(FILES.video, e.data); rec.video.chunks += 1; } };
    mr.onstart = () => { rec.video.startEpochMs = performance.timeOrigin + performance.now(); };
    mr.onerror = e => { rec.video.error = String(e.error?.message ?? e.error ?? 'error'); };
    mr.start(CONFIG.video.timesliceMs);
    rec.recorder = mr;

    ws.reset(); gestures.reset();
    ws.plunger.calibrate([]);      // 手振りが終わるまでは基準のしきい値
    s.wasUnexpected = false;
    s.rec = rec;
    rec.timer = setInterval(() => { writer.flush(meta()); }, FLUSH_MS);
    await writer.flush(meta());
    panel.setBusy(false);
    panel.showRunning();
  }

  /** 収録の終了。parts/ を 1 つずつのファイルにまとめ、meta.json を書き直す */
  async function stopSession() {
    const rec = s.rec;
    if (!rec || rec.phase === 'finishing' || rec.phase === 'finished') return;
    if (!window.confirm('収録を終えますか？（D405 側は、このあとターミナル B で Enter → q + Enter）')) return;
    panel.setBusy(true);
    rec.phase = 'finishing';
    message.hidden = true;
    clearInterval(rec.timer);
    endTrial('session_end');
    for (const kind of rec.warnings.active()) rec.warnings.update(kind, false, rec.lastTs, null);
    await new Promise(res => {
      if (rec.recorder.state === 'inactive') { res(); return; }
      rec.recorder.onstop = () => res();
      rec.recorder.stop();
    });
    rec.wallEndEpochMs = Date.now();
    const result = await rec.writer.finish(ok => { rec.status = ok ? 'complete' : 'incomplete'; return meta(); });
    rec.phase = 'finished';
    panel.setBusy(false);
    const dur = rec.lastTs !== null ? (rec.lastTs - rec.firstTs) / 1000 : 0;
    const stalls = recStalls(rec);
    const nWarn = rec.warnings.list().length;
    panel.showFinished([
      [result.ok ? '保存しました' : '保存に失敗したファイルがあります。parts/ を残しました', !result.ok],
      [`${rec.parentName}/${rec.name}`, false],
      [`${mmss(dur)}・映像 ${rec.frame} フレーム・手 ${rec.handFrames} 件`, false],
      [`試行 ${rec.trials.length}（完了 ${rec.trials.filter(t => t.completedMs !== null).length}）`, false],
      [`止まった回数 ${stalls.length}・基準を割った区間 ${nWarn}`, stalls.length + nWarn > 0],
      ...result.errors.map(e => [e, true]),
      ['次の収録は、ページを読み込み直してから', false],
    ]);
  }

  /**
   * 収録中（手振り・工程）に起きた止まりだけ。終了の処理（最後のまとめの書き出し）でもページは 0.3〜1.1 秒止まるが、
   * 記録の空白ではないので数えない（2026-12-25 の試験収録で 2 件入っていた）
   */
  function recStalls(rec) {
    return s.stalls.slice(rec.stallsFrom).filter(x => x.phase.startsWith('record:'));
  }

  /** いまの試行を閉じる。reason：'completed_reset'（完了して R）・'reset'（途中で R）・'session_end' */
  function endTrial(reason) {
    const rec = s.rec;
    const t = rec && rec.trials[rec.trials.length - 1];
    if (!t || t.endMs !== null) return;
    t.endMs = rec.lastTs; t.endReason = reason;
  }

  function startTrial(atMs) {
    const rec = s.rec;
    rec.trial += 1;
    rec.trials.push({ n: rec.trial, startMs: atMs, completedMs: null, endMs: null, endReason: null, unexpectedEntries: 0 });
    ws.reset(); gestures.reset();
    s.wasUnexpected = false;
  }

  function currentGates() {
    return gateChecks({
      cameraFps: s.rate.cameraFps, processedRatio: s.rate.processedRatio, luma: s.luma, spanS: s.rate.spanS, clockFrozen: clock.frozen,
    });
  }

  /** meta.json。途中の書き出しのたびに書き直す（落ちても、その時点までの情報が残る） */
  function meta() {
    const rec = s.rec;
    return {
      format: 'simulator-session', formatVersion: 1,
      status: rec.status,
      subjectId: rec.subject, session: rec.name,
      files: FILES,
      wallStartEpochMs: rec.wallStartEpochMs, wallEndEpochMs: rec.wallEndEpochMs,
      // 以下の時刻（…Ms）はすべてフレームの時刻（timestampMs と同じ時間軸、エポックミリ秒、A6 の補正前）
      firstTimestampMs: rec.firstTs, lastTimestampMs: rec.lastTs,
      // 手振りの区間は「右手だけが映っている時間」が WAVE_S 秒たまるまで（startMs〜endMs はそれより長い）
      wave: { seconds: WAVE_S, rightOnlySeconds: rec.waveRightOnlyS, startMs: rec.waveStartMs, endMs: rec.waveEndMs, hand: 'Right' },
      trials: rec.trials,
      clock: { offsetMs: clock.offsetMs, samples: clock.samples.length, timeOrigin: performance.timeOrigin },
      camera: {
        label: cam.label, width: video.videoWidth, height: video.videoHeight,
        exposure, whiteBalance: wb, warmupFps: s.warmupFps, warmupBrightness: s.warmupLuma,
      },
      gate: { thresholds: GATE, atStart: rec.gatesAtStart },
      intrinsics, calib: { file: 'calib/webcam_intrinsics.json', content: calib },
      layout: { file: 'layout/layout.json', hash, content: layout },
      mediapipe: { tasksVision: CONFIG.tasksVision, model: CONFIG.model, delegate: 'GPU', ...CONFIG.landmarker },
      // 押し子のしきい値（このセッションで使った値）。手振りの区間の L_mp の中央値に合わせてある。handLengthMm が
      // null なら、まだ手振りの途中か標本が足りず、基準のまま
      pipette: {
        thumbUpAboveMm: ws.plunger.upAboveMm, thumbDownBelowMm: ws.plunger.downBelowMm,
        handLengthMm: ws.plunger.handLengthMm, handLengthSamples: ws.plunger.handLengthSamples,
        referenceHandLengthMm: REFERENCE_HAND_LENGTH_MM, scale: ws.plunger.scale, capacity: CAPACITY,
      },
      counts: {
        videoFrames: rec.frame, handFrames: rec.handFrames, rejectedHands: rec.rejected, detectErrors: rec.detectErrors,
        unexpectedEntries: rec.unexpectedEntries,
      },
      stalls: recStalls(rec), hiddenCount: s.hiddenCount - rec.hiddenFrom,
      warnings: rec.warnings.list(),
      video: { ...rec.video, bytes: rec.writer.bytes(FILES.video) },
      writer: { flushes: rec.writer.flushes, errors: [...rec.writer.errors] },
      userAgent: navigator.userAgent,
    };
  }

  window.addEventListener('beforeunload', e => {
    if (s.rec && s.rec.phase !== 'finished') { e.preventDefault(); e.returnValue = ''; }
  });

  window.addEventListener('resize', () => renderer.resize());
  window.addEventListener('keydown', e => {
    if (e.target instanceof HTMLInputElement) return;   // 被験者 ID の入力中
    if (diag.key(e.key)) return;
    if (e.key === 'r' || e.key === 'R') {
      if (s.rec) {
        // 収録中：R は次の試行。手振りの間と終了の処理中は効かない
        if (s.rec.phase !== 'task') return;
        const t = s.rec.trials[s.rec.trials.length - 1];
        endTrial(t && t.completedMs !== null ? 'completed_reset' : 'reset');
        startTrial(s.rec.lastTs);
      } else { ws.reset(); gestures.reset(); }
    }
    if (e.key === 'l' || e.key === 'L') renderer.showLandmarks = !renderer.showLandmarks;
    if (e.key === 'z' || e.key === 'Z') renderer.showZones = !renderer.showZones;
  });
  document.addEventListener('visibilitychange', () => {
    if (document.visibilityState === 'hidden') { s.hiddenCount += 1; s.hiddenSinceLastFrame = true; }
  });

  function status() {
    const camFps = s.rate.cameraFps, ratio = s.rate.processedRatio;
    const ms = exposure.exposureTime / 10;
    return [
      ['カメラの fps', camFps === null ? '—' : camFps.toFixed(1), camFps !== null && camFps < GATE.minCameraFps],
      ['処理できた割合', ratio === null ? '—' : `${(ratio * 100).toFixed(0)} %`, ratio !== null && ratio < GATE.minProcessedRatio],
      ['明るさ', s.luma === null ? '—' : s.luma.toFixed(0), s.luma !== null && s.luma < GATE.minBrightness],
      ['露出', `${exposure.exposureTime}（${ms.toFixed(1)} ms）固定`, false],
      ['ホワイトバランス', wb.locked ? `${wb.colorTemperature} K 固定` : `固定できず（${wb.whiteBalanceMode ?? '—'}）`, !wb.locked],
      ['時刻の定数 C', clock.frozen ? `${clock.offsetMs.toFixed(1)} ms` : '—', false],
      ['ウォームアップの fps', s.warmupFps === null ? '—' : s.warmupFps.toFixed(1), s.warmupFps !== null && s.warmupFps < GATE.minCameraFps],
      ['押し子のしきい値', `${ws.plunger.downBelowMm.toFixed(1)} / ${ws.plunger.upAboveMm.toFixed(1)} mm`
        + (ws.plunger.handLengthMm === null ? '（基準）' : `（手長 ${ws.plunger.handLengthMm.toFixed(0)} mm に合わせた）`), false],
      ['配置', hash, false],
      ['カメラ', cam.label, false],
      ['想定外の状態に入った回数', String(s.unexpectedEntries), s.unexpectedEntries > 0],
      ['検出の失敗 / 捨てた手', `${s.detectErrors} / ${s.rejected}`, s.detectErrors + s.rejected > 0],
      ['止まった回数（合計）', `${s.stalls.length} 回（${(s.stalls.reduce((a, x) => a + x.gapMs, 0) / 1000).toFixed(1)} 秒）`, s.stalls.length > 0],
      ['ページが隠れた回数', String(s.hiddenCount), s.hiddenCount > 0],
      ...diag.statusRows(),
    ];
  }

  const WARN_TEXT = {
    cameraFps: `カメラの fps が ${GATE.minCameraFps} を下回っています（照明・露出）`,
    processed: `処理が追いついていません（${Math.round(GATE.minProcessedRatio * 100)} % 未満。ほかのアプリを閉じる）`,
    brightness: `暗すぎます（明るさ ${GATE.minBrightness} 未満）`,
  };

  function recordState() {
    const rec = s.rec;
    const elapsed = rec.firstTs === null ? 0 : (rec.lastTs - rec.firstTs) / 1000;
    const stalls = recStalls(rec);
    const lines = [
      [rec.phase === 'finishing' ? '保存しています…' : `● 収録中 ${mmss(elapsed)}`, false],
      [rec.phase === 'wave' ? '手振り（A6）' : `試行 ${rec.trial}（完了 ${rec.trials.filter(t => t.completedMs !== null).length}）`, false],
      [`映像 ${rec.frame} フレーム・手 ${rec.handFrames} 件`, false],
      [`保存先 ${rec.parentName}/${rec.name}`, false],
      [`途中の書き出し ${rec.writer.flushes} 回`, false],
    ];
    for (const k of rec.warnings.active()) lines.push([`⚠ ${WARN_TEXT[k]}`, true]);
    if (stalls.length) lines.push([`⚠ 止まった回数 ${stalls.length}`, true]);
    if (rec.writer.errors.length) lines.push([`⚠ 書き出しの失敗 ${rec.writer.errors.length}：${rec.writer.errors.at(-1)}`, true]);
    if (rec.video.error) lines.push([`⚠ 動画：${rec.video.error}`, true]);
    if (s.hiddenCount > rec.hiddenFrom) lines.push([`⚠ ページが隠れた回数 ${s.hiddenCount - rec.hiddenFrom}`, true]);
    return lines;
  }

  // ---------------------------------------------------------------- 1 フレーム
  function onFrame(now, md) {
    try { frame(md); } catch (e) { fail(`止まりました：${e.message}`); throw e; }
    video.requestVideoFrameCallback(onFrame);
  }

  function frame(md) {
    const perfNow = performance.now();   // 返却時刻（C を決めるのに使う。HandFrame の時刻には入れない）
    const mediaTime = md.mediaTime;
    s.rate.push(mediaTime, md.presentedFrames);
    if (perfNow - s.lumaAt > 1000) { s.luma = brightness(); s.lumaAt = perfNow; }
    const rec = s.rec;
    const recording = rec !== null && (rec.phase === 'wave' || rec.phase === 'task');
    if (s.prevMediaAll !== null && (mediaTime - s.prevMediaAll) * 1000 > CONFIG.stallMs) {
      const gapMs = (mediaTime - s.prevMediaAll) * 1000;
      s.stalls.push({
        atEpochMs: performance.timeOrigin + perfNow, gapMs, hidden: s.hiddenSinceLastFrame,
        phase: recording ? `record:${rec.phase}` : s.phase,
        // フレームの時刻の時間軸で、止まる直前と直後のフレーム（記録のどこに空白があるか）
        fromMs: clock.frozen ? clock.timestampMs(s.prevMediaAll) : null, toMs: clock.frozen ? clock.timestampMs(mediaTime) : null,
      });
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
    let detectFailed = false;
    const tDetect = performance.now();
    try { result = landmarker.detectForVideo(video, ts); } catch (e) { s.detectErrors += 1; detectFailed = true; }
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
        s.warmupLuma = s.luma;
        s.phase = 'run';
        message.hidden = true;
      }
      return;
    }

    // 層 2：HandFrame
    const timestampMs = clock.timestampMs(mediaTime);
    const built = result ? handFramesFromResult(result, timestampMs, intrinsics, video.videoWidth, video.videoHeight)
      : { frames: [], rejected: [] };
    s.rejected += built.rejected.length;
    const frames = built.frames;

    // 収録：手振りの区間。右手だけが映っている時間が WAVE_S 秒たまったら工程に移る。
    // 経過時間で数えると、開始ボタンから手を構えるまで（約 2 秒）と左手が映った間の分だけ、A6 に使える手振りが
    // 減っていた（2026-12-25 の試験収録で 10 秒のうち約 3 秒）
    if (recording && rec.phase === 'wave') {
      if (rec.waveStartMs === null) rec.waveStartMs = timestampMs;
      const rightOnly = frames.length === 1 && frames[0].handedness === 'Right';
      if (rec.wavePrevMedia !== null && rightOnly) rec.waveRightOnlyS += Math.min(0.1, Math.max(0, mediaTime - rec.wavePrevMedia));
      rec.wavePrevMedia = mediaTime;
      if (rightOnly && frames[0].worldLandmarks !== null) rec.waveHandLengths.push(handLengthMp(frames[0]));
      if (rec.waveRightOnlyS >= WAVE_S) {
        ws.plunger.calibrate(rec.waveHandLengths);
        rec.waveEndMs = timestampMs;
        rec.phase = 'task';
        message.hidden = true;
        startTrial(timestampMs);
      } else {
        const why = frames.length === 0 ? '手が映っていません'
          : rightOnly ? '' : frames.some(hf => hf.handedness === 'Left') ? '左手が映っています。左手は下ろしてください' : '手が 2 本映っています';
        say(`右手だけを、シートの「手振り」の印の上で上下に振ってください（左手は下ろす）。`
          + `右手だけが映っている時間 ${Math.floor(rec.waveRightOnlyS)} / ${WAVE_S} 秒${why ? `　― ${why}` : ''}`);
      }
    }
    const waving = recording && rec.phase === 'wave';

    // 層 6：ジェスチャ → 把持 → 工程（手振りの間は物を動かさない）
    const byLabel = selectHandsByLabel(frames, s.prevPalms, palmCenter2d);
    const palms = new Map([...byLabel].map(([label, hf]) => [label, palmCenter2d(hf)]));
    s.prevPalms = palms;
    const g = gestures.update(byLabel);
    const dt = s.prevMedia === null ? 0 : Math.min(0.1, Math.max(0, mediaTime - s.prevMedia));
    s.prevMedia = mediaTime;
    const events = waving ? [] : ws.update(g, palms, dt);
    const step = deriveStep(ws.protocolInput());
    const newUnexpected = !waving && step.unexpected && !s.wasUnexpected;
    if (newUnexpected) s.unexpectedEntries += 1;
    s.wasUnexpected = !waving && step.unexpected;
    const done = !waving && step.step === 1 && !step.unexpected && ws.liquid.B >= CAPACITY - 1e-6;
    const selected = new Set(byLabel.values());

    // 収録：書き出し
    if (recording) {
      if (rec.firstTs === null) rec.firstTs = timestampMs;
      rec.lastTs = timestampMs;
      if (detectFailed) rec.detectErrors += 1;
      rec.rejected += built.rejected.length;
      const trial = rec.trials[rec.trials.length - 1];
      if (newUnexpected) { rec.unexpectedEntries += 1; if (trial) trial.unexpectedEntries += 1; }
      if (rec.phase === 'task' && done && trial && trial.completedMs === null) trial.completedMs = timestampMs;
      const w = rec.writer;
      for (const hf of frames) w.text(FILES.handframes, JSON.stringify(hf));
      rec.handFrames += frames.length;
      w.text(FILES.state, JSON.stringify(stateRecord({
        frame: rec.frame, timestampMs, phase: rec.phase, trial: rec.trial, ws, step, done, events,
        hands: frames.map(hf => {
          const sel = selected.has(hf);
          return { label: hf.handedness, selected: sel, palm: palmCenter2d(hf), gesture: sel ? g.get(hf.handedness) ?? null : null };
        }),
      })));
      w.text(FILES.frameTimes, frameTimesRow({
        frame: rec.frame, timestampMs, md, returnEpochMs: clock.returnTimeMs(perfNow), timeOrigin: performance.timeOrigin, nHands: frames.length,
      }));
      rec.frame += 1;
      // 基準を割った区間（fps は窓が埋まってから）
      if (s.rate.spanS >= GATE.minSpanS) {
        const cf = s.rate.cameraFps, pr = s.rate.processedRatio;
        rec.warnings.update('cameraFps', cf !== null && cf < GATE.minCameraFps, timestampMs, cf);
        rec.warnings.update('processed', pr !== null && pr < GATE.minProcessedRatio, timestampMs, pr);
      }
      rec.warnings.update('brightness', s.luma !== null && s.luma < GATE.minBrightness, timestampMs, s.luma);
    }

    // 層 7：描画
    const tDraw = performance.now();
    renderer.draw({
      hands: frames.map(hf => ({
        hf, selected: selected.has(hf),
        gesture: selected.has(hf) ? g.get(hf.handedness) : null,
        hover: !waving && selected.has(hf) && !ws.held.has(hf.handedness) ? ws.grabTarget(palms.get(hf.handedness)) : null,
      })),
      ws, step, done, status: status(), wave: waving, recording,
      alert: s.alert && perfNow < s.alert.until ? s.alert.text : '',
    });
    if (panel) {
      if (rec === null) panel.showGates(currentGates());
      else if (rec.phase !== 'finished') panel.showState(recordState());
    }
    const tEnd = performance.now();
    diag.frame({ perf: perfNow, md, detectMs, drawMs: tEnd - tDraw, frameMs: tEnd - perfNow, byLabel, gestures: g, ws });
  }

  video.requestVideoFrameCallback(onFrame);
}

if (!('requestVideoFrameCallback' in HTMLVideoElement.prototype)) {
  fail('このブラウザには requestVideoFrameCallback がありません。Chrome で開いてください。');
} else if (RECORD_MODE && !('showDirectoryPicker' in window)) {
  fail('このブラウザでは保存先のフォルダを選べません（File System Access API が無い）。Chrome で開いてください。');
} else {
  main().catch(e => {
    console.error(e);
    fail(e instanceof CameraError ? e.message : `起動できませんでした：${e.message}`);
  });
}
