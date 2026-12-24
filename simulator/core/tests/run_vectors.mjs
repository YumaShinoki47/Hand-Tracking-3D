// spec/vectors/ のテストベクタを simulator/core（JavaScript 実装）に通す。
//
//     node simulator/core/tests/run_vectors.mjs      （リポジトリの根で。依存なし）
//
// pipeline/core/tests/run_vectors.py と同じ判定をする。1 つでも食い違えば終了コード 1。
// core/ 自体はブラウザでも動く（DOM も Node の API も使わない）。ファイルを読むのはこの試験だけ。

import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { validateHandFrame, validateDepthEstimate, HandFrameError } from '../handFrame.js';
import { normalizedLandmarks, modelInput } from '../modelInput.js';
import { zPnp, positions3d, palmCenter2d, palmCenter3d, handLengthMp, geometricWristDepth } from '../geometry.js';
import { insideLandmarks, lidClosed, lidPosition3d, ContaminationCounter } from '../contamination.js';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..', '..', '..');

class Mismatch extends Error {}

// 数・null・入れ子の配列を比べる。差の最大を返す。
function close(name, got, want, tol) {
  if (want === null || got === null || got === undefined) {
    if (got !== want) throw new Mismatch(`${name}: 期待 ${JSON.stringify(want)}、実際 ${JSON.stringify(got)}`);
    return 0;
  }
  if (Array.isArray(want)) {
    if (!Array.isArray(got) || got.length !== want.length) throw new Mismatch(`${name}: 長さが違う`);
    return Math.max(0, ...want.map((w, i) => close(`${name}[${i}]`, got[i], w, tol)));
  }
  const d = Math.abs(got - want);
  if (!(d <= tol)) throw new Mismatch(`${name}: 期待 ${want}、実際 ${got}（差 ${d.toExponential(3)}、許容 ${tol}）`);
  return d;
}

function runFrame(v) {
  const hf = v.input.handFrame, de = v.input.depthEstimate ?? null, exp = v.expected, tol = v.tolerance ?? {};
  let ok = true, warnings = [];
  try {
    warnings = validateHandFrame(hf);
    if (de !== null) validateDepthEstimate(de, hf);
  } catch (e) {
    if (!(e instanceof HandFrameError)) throw e;
    ok = false;
  }
  if (ok !== exp.validation.ok) throw new Mismatch(`検証：期待 ok=${exp.validation.ok}、実際 ok=${ok}`);
  if (!ok) return {};
  if ((warnings.length > 0) !== (exp.validation.warningCount > 0)) throw new Mismatch('警告の有無が違う');
  const diffs = {};
  if ('normalized' in exp) diffs.normalized = close('normalized', normalizedLandmarks(hf), exp.normalized, tol.normalized);
  if ('modelInput' in exp) diffs.modelInput = close('modelInput', modelInput(hf), exp.modelInput, tol.modelInput);
  if ('zPnp' in exp) diffs.zPnp = close('zPnp', zPnp(hf), exp.zPnp, tol.zPnpMm);
  if ('handLengthMp' in exp) diffs.handLengthMp = close('handLengthMp', handLengthMp(hf), exp.handLengthMp, tol.positionsMm);
  if ('geometricWristDepth' in exp) {
    diffs.geometricWristDepth = Math.max(...Object.entries(exp.geometricWristDepth).map(([k, want]) =>
      close(`geometricWristDepth[${k}]`, geometricWristDepth(hf, k === 'none' ? null : Number(k)), want, tol.zPnpMm)));
  }
  if ('positions3d' in exp) {
    const got = positions3d(hf, de);
    if (JSON.stringify(got.valid) !== JSON.stringify(exp.positions3d.valid)) throw new Mismatch('positions3d.valid が違う');
    diffs.positions3d = close('positions3d', got.positions, exp.positions3d.positions, tol.positionsMm);
    if ('palmCenter3d' in exp) diffs.palmCenter3d = close('palmCenter3d', palmCenter3d(got.positions, got.valid), exp.palmCenter3d, tol.positionsMm);
  }
  if ('palmCenter2d' in exp) diffs.palmCenter2d = close('palmCenter2d', palmCenter2d(hf), exp.palmCenter2d, tol.palm2d);
  return diffs;
}

function runRegion(v) {
  const { positions, valid, container } = v.input;
  const got = insideLandmarks(positions, valid, container);
  if (JSON.stringify(got) !== JSON.stringify(v.expected.insideLandmarks)) {
    throw new Mismatch(`insideLandmarks：期待 ${JSON.stringify(v.expected.insideLandmarks)}、実際 ${JSON.stringify(got)}`);
  }
  return {};
}

function runLid(v) {
  const i = v.input, e = v.expected;
  const d = close('lidPosition3d', lidPosition3d(i.lid, i.hands, i.intrinsics, i.width, i.height), e.lidPosition3d, v.tolerance.positionsMm);
  const got = lidClosed(i.lid, i.hands, i.container, i.intrinsics, i.width, i.height);
  if (got !== e.lidClosed) throw new Mismatch(`lidClosed：期待 ${e.lidClosed}、実際 ${got}`);
  return { lidPosition3d: d };
}

function runSequence(v) {
  const c = new ContaminationCounter({ k: v.params.k, lostTimeoutMs: v.params.lostTimeoutMs });
  const inside = [], events = [];
  for (const f of v.frames) {
    const r = c.update(f.timestampMs, f.hands, f.containers);
    inside.push(Object.fromEntries(Object.entries(r.containers).map(([id, s]) => [id, s.inside])));
    events.push(...r.ended);
  }
  events.push(...c.finish());
  for (let i = 0; i < inside.length; i++) {
    if (JSON.stringify(inside[i]) !== JSON.stringify(v.expected.inside[i])) {
      throw new Mismatch(`フレーム ${i} の侵入：期待 ${JSON.stringify(v.expected.inside[i])}、実際 ${JSON.stringify(inside[i])}`);
    }
  }
  if (JSON.stringify(events) !== JSON.stringify(v.expected.events)) {
    throw new Mismatch(`イベント：期待 ${JSON.stringify(v.expected.events)}、実際 ${JSON.stringify(events)}`);
  }
  return {};
}

const dir = path.join(ROOT, 'spec', 'vectors');
const files = fs.readdirSync(dir).filter(f => /^\d{3}-.*\.json$/.test(f)).sort();
let failed = 0;
for (const f of files) {
  const v = JSON.parse(fs.readFileSync(path.join(dir, f), 'utf8'));
  try {
    const diffs = { frame: runFrame, region: runRegion, lid: runLid, sequence: runSequence }[v.kind](v);
    const worst = Object.entries(diffs).filter(([, d]) => d > 0).map(([k, d]) => `${k} ${d.toExponential(1)}`).join('、');
    console.log(`  ok    ${v.id}` + (worst ? `（最大の差：${worst}）` : ''));
  } catch (e) {
    // 実装が例外を投げた場合も失敗として数える（Mismatch 以外は例外の種類を添える）
    failed++;
    console.log(`  FAIL  ${v.id}：${e instanceof Mismatch ? '' : `${e.name}: `}${e.message}`);
  }
}
console.log(`\nJavaScript：${files.length - failed} / ${files.length} 件が通った`);
process.exit(failed || files.length === 0 ? 1 : 0);
