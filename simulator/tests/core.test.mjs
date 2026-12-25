// core の、テストベクタの外にある部分（時刻の定数 C、MediaPipe の結果からの HandFrame の組み立て）。
// リポジトリの根で：node simulator/tests/core.test.mjs

import { readFileSync } from 'node:fs';
import { check, near, finish } from './check.mjs';
import { MediaClock, MIN_CLOCK_SAMPLES } from '../core/clock.js';
import { handFramesFromResult, intrinsicsFromCalib, validateHandFrame, HandFrameError } from '../core/handFrame.js';

// ---------------------------------------------------------------- 時刻
{
  const origin = 1_766_000_000_000;
  const clock = new MediaClock(origin);
  // 返却時刻 = mediaTime + 10400 ms + 揺れ。揺れは中央値 0 の非対称な外れ値を含む
  const jitter = i => (i % 10 === 0 ? 30 : i % 7 === 0 ? -16 : (i % 3) - 1);
  for (let i = 0; i < 90; i++) clock.addSample(5000 + i * 33.333 + 10400 + jitter(i), (5000 + i * 33.333) / 1000);
  let threw = false;
  try { clock.timestampMs(1); } catch { threw = true; }
  check('C を決める前に timestampMs を呼ぶと投げる', threw);
  const C = clock.freeze();
  check('C は外れ値に引かれず中央値になる', near(C, 10400, 1.0), `C = ${C.toFixed(3)}`);
  check('フレームの時刻 = timeOrigin + mediaTime×1000 + C', near(clock.timestampMs(6.0), origin + 6000 + C, 1e-6));
  threw = false;
  try { clock.addSample(1, 1); } catch { threw = true; }
  check('C を決めた後は標本を足せない（セッション中は変えない）', threw);
  const short = new MediaClock(origin);
  for (let i = 0; i < MIN_CLOCK_SAMPLES - 1; i++) short.addSample(i, i / 1000);
  threw = false;
  try { short.freeze(); } catch { threw = true; }
  check(`標本が ${MIN_CLOCK_SAMPLES} 個未満なら C を決めない`, threw);
}

// ---------------------------------------------------------------- HandFrame の組み立て
{
  const cal = JSON.parse(readFileSync(new URL('../../calib/webcam_intrinsics.json', import.meta.url)));
  const K = intrinsicsFromCalib(cal);
  check('較正の JSON から intrinsics を読む', near(K.fx, 506.919, 1e-3) && near(K.cy, 243.143, 1e-3) && K.dist.length === 5);
  let threw = false;
  try { intrinsicsFromCalib({ ...cal, image_width: 1280, image_height: 720 }); } catch (e) { threw = e instanceof HandFrameError; }
  check('較正の解像度が 640×480 でなければ投げる', threw);

  const lm = Array.from({ length: 21 }, (_, i) => ({ x: 0.3 + i * 0.01, y: 0.4 + i * 0.005, z: -0.05 }));
  const wl = Array.from({ length: 21 }, (_, i) => ({ x: i * 0.001, y: -i * 0.002, z: 0.0005 }));
  const result = {
    landmarks: [lm, lm.map(p => ({ ...p, x: p.x + 0.2 })), lm.map(p => ({ ...p, x: NaN }))],
    worldLandmarks: [wl, [], wl],
    handedness: [[{ categoryName: 'Right', score: 0.97 }], [{ categoryName: 'Left', score: 0.9 }], [{ categoryName: 'Left', score: 0.8 }]],
  };
  const { frames, warnings, rejected } = handFramesFromResult(result, 1234.5, K, 640, 480);
  check('有効な手 2 つを HandFrame にし、NaN の手は捨てる', frames.length === 2 && rejected.length === 1, rejected.join(' / '));
  const [r, l] = frames;
  check('handedness は入れ替えない', r.handedness === 'Right' && l.handedness === 'Left');
  check('同じフレームの手は同じ timestampMs', r.timestampMs === 1234.5 && l.timestampMs === 1234.5);
  check('landmarks は x・y だけ（MediaPipe の z を捨てる）', !('z' in r.landmarks[0]) && r.landmarks[3].x === lm[3].x);
  check('worldLandmarks は m → mm', near(r.worldLandmarks[5].x, 5, 1e-9) && near(r.worldLandmarks[5].y, -10, 1e-9) && near(r.worldLandmarks[5].z, 0.5, 1e-9));
  check('worldLandmarks が空なら null', l.worldLandmarks === null);
  check('intrinsics は手ごとに複製する（記録を自己記述にする）', r.intrinsics !== K && r.intrinsics.dist !== K.dist && r.intrinsics.fx === K.fx);
  check('組み立てた HandFrame は検証を通る', validateHandFrame(r).length === 0 && warnings.length === 0);
  const edge = handFramesFromResult({ landmarks: [lm.map((p, i) => ({ ...p, x: i === 0 ? 1.02 : p.x }))], worldLandmarks: [wl], handedness: [[{ categoryName: 'Right', score: 0.9 }]] }, 0, K, 640, 480);
  check('画面外に外挿された点は捨てず、警告にする', edge.frames.length === 1 && edge.warnings.length === 1, edge.warnings[0]);
  check('手が無い結果は空', handFramesFromResult({ landmarks: [], worldLandmarks: [], handedness: [] }, 0, K, 640, 480).frames.length === 0);
}

finish('core（時刻・組み立て）');
