"""spec/vectors/ のテストベクタを pipeline/core（Python 実装）に通す。

    python pipeline/core/tests/run_vectors.py      （リポジトリの根で。依存は numpy だけ）

simulator/core/tests/run_vectors.mjs と同じ判定をする。1 つでも食い違えば終了コード 1。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'pipeline'))
from core import (ContaminationCounter, HandFrameError, geometric_wrist_depth, hand_length_mp,  # noqa: E402
                  inside_landmarks, lid_closed, lid_position_3d, model_input,
                  normalized_landmarks, palm_center_2d, palm_center_3d, positions_3d,
                  validate_depth_estimate, validate_hand_frame, z_pnp)


class Mismatch(Exception):
    pass


SCHEMA = json.loads((ROOT / 'spec' / 'handframe.schema.json').read_text(encoding='utf-8'))
_TYPES = {'object': dict, 'array': list, 'string': str, 'boolean': bool, 'null': type(None)}


def schema_errors(x, s, path='$'):
    """spec/handframe.schema.json が使う範囲だけの JSON Schema 検査（$ref・type・enum・required・properties・
    additionalProperties・items・minItems・maxItems・minimum・maximum・exclusiveMinimum・oneOf）。
    jsonschema に依存しないために持つ。使う語を増やしたら、ここも増やすこと。"""
    if '$ref' in s:
        node = SCHEMA
        for part in s['$ref'].lstrip('#/').split('/'):
            node = node[part]
        return schema_errors(x, node, path)
    if 'oneOf' in s:
        n = sum(1 for sub in s['oneOf'] if not schema_errors(x, sub, path))
        return [] if n == 1 else [f'{path}: oneOf に {n} 個が合う']
    errs = []
    t = s.get('type')
    if t == 'number':
        ok = isinstance(x, (int, float)) and not isinstance(x, bool)
    elif t == 'integer':
        ok = isinstance(x, int) and not isinstance(x, bool) or (isinstance(x, float) and x.is_integer())
    elif t:
        ok = isinstance(x, _TYPES[t])
    else:
        ok = True
    if not ok:
        return [f'{path}: 型が {t} でない']
    if 'enum' in s and x not in s['enum']:
        errs.append(f'{path}: {x!r} は {s["enum"]} のどれでもない')
    if isinstance(x, (int, float)) and not isinstance(x, bool):
        if 'minimum' in s and not x >= s['minimum']:
            errs.append(f'{path}: {x} < {s["minimum"]}')
        if 'maximum' in s and not x <= s['maximum']:
            errs.append(f'{path}: {x} > {s["maximum"]}')
        if 'exclusiveMinimum' in s and not x > s['exclusiveMinimum']:
            errs.append(f'{path}: {x} ≤ {s["exclusiveMinimum"]}')
    if isinstance(x, dict):
        for k in s.get('required', []):
            if k not in x:
                errs.append(f'{path}: {k} が無い')
        props = s.get('properties', {})
        for k, val in x.items():
            if k in props:
                errs += schema_errors(val, props[k], f'{path}.{k}')
            elif s.get('additionalProperties') is False:
                errs.append(f'{path}: 余分なキー {k}')
    if isinstance(x, list):
        if 'minItems' in s and len(x) < s['minItems']:
            errs.append(f'{path}: 要素が {len(x)} 個（最小 {s["minItems"]}）')
        if 'maxItems' in s and len(x) > s['maxItems']:
            errs.append(f'{path}: 要素が {len(x)} 個（最大 {s["maxItems"]}）')
        if 'items' in s:
            for i, item in enumerate(x):
                errs += schema_errors(item, s['items'], f'{path}[{i}]')
    return errs


def close(name, got, want, tol):
    """数・null・入れ子の配列を比べる。差の最大を返す。"""
    if want is None or got is None:
        if got is not None or want is not None:
            raise Mismatch(f'{name}: 期待 {want!r}、実際 {got!r}')
        return 0.0
    if isinstance(want, (list, tuple)):
        if not isinstance(got, (list, tuple)) or len(got) != len(want):
            raise Mismatch(f'{name}: 長さが違う')
        return max([close(f'{name}[{i}]', g, w, tol) for i, (g, w) in enumerate(zip(got, want))] or [0.0])
    d = abs(float(got) - float(want))
    if not d <= tol:
        raise Mismatch(f'{name}: 期待 {want!r}、実際 {got!r}（差 {d:.3e}、許容 {tol:.0e}）')
    return d


def run_frame(v):
    hf, de, exp, tol = v['input']['handFrame'], v['input'].get('depthEstimate'), v['expected'], v.get('tolerance', {})
    errs = schema_errors(hf, SCHEMA) + ([] if de is None else schema_errors(de, {'$ref': '#/$defs/depthEstimate'}))
    if (not errs) != exp['schemaValid']:
        raise Mismatch(f"スキーマ：期待 {'通る' if exp['schemaValid'] else '通らない'}、実際 {errs[:3] or '通った'}")
    try:
        warnings = validate_hand_frame(hf)
        if de is not None:
            validate_depth_estimate(de, hf)
        ok = True
    except HandFrameError:
        ok = False
    if ok != exp['validation']['ok']:
        raise Mismatch(f"検証：期待 ok={exp['validation']['ok']}、実際 ok={ok}")
    if not ok:
        return {}
    if len(warnings) != (1 if exp['validation']['warningCount'] else 0):
        raise Mismatch('警告の有無が違う')
    diffs = {}
    if 'normalized' in exp:
        diffs['normalized'] = close('normalized', [list(p) for p in normalized_landmarks(hf)], exp['normalized'], tol['normalized'])
    if 'modelInput' in exp:
        diffs['modelInput'] = close('modelInput', model_input(hf), exp['modelInput'], tol['modelInput'])
    if 'zPnp' in exp:
        diffs['zPnp'] = close('zPnp', z_pnp(hf), exp['zPnp'], tol['zPnpMm'])
    if 'handLengthMp' in exp:
        diffs['handLengthMp'] = close('handLengthMp', hand_length_mp(hf), exp['handLengthMp'], tol['positionsMm'])
    if 'geometricWristDepth' in exp:
        diffs['geometricWristDepth'] = max(
            close(f'geometricWristDepth[{k}]', geometric_wrist_depth(hf, None if k == 'none' else float(k)), want, tol['zPnpMm'])
            for k, want in exp['geometricWristDepth'].items())
    if 'positions3d' in exp:
        got = positions_3d(hf, de)
        if got['valid'] != exp['positions3d']['valid']:
            raise Mismatch('positions3d.valid が違う')
        diffs['positions3d'] = close('positions3d', got['positions'], exp['positions3d']['positions'], tol['positionsMm'])
        if 'palmCenter3d' in exp:
            diffs['palmCenter3d'] = close('palmCenter3d', palm_center_3d(got['positions'], got['valid']), exp['palmCenter3d'], tol['positionsMm'])
    if 'palmCenter2d' in exp:
        diffs['palmCenter2d'] = close('palmCenter2d', palm_center_2d(hf), exp['palmCenter2d'], tol['palm2d'])
    return diffs


def run_region(v):
    i = v['input']
    got = inside_landmarks(i['positions'], i['valid'], i['container'])
    if got != v['expected']['insideLandmarks']:
        raise Mismatch(f"insideLandmarks：期待 {v['expected']['insideLandmarks']}、実際 {got}")
    return {}


def run_lid(v):
    i, e = v['input'], v['expected']
    errs = schema_errors(i['lid'], {'$ref': '#/$defs/lidState'})
    errs += schema_errors(dict(i['container'], lid=i['lid']), {'$ref': '#/$defs/containerState'})
    if errs:
        raise Mismatch(f'スキーマ：{errs[:3]}')
    args = (i['intrinsics'], i['width'], i['height'])
    d = close('lidPosition3d', lid_position_3d(i['lid'], i['hands'], *args), e['lidPosition3d'], v['tolerance']['positionsMm'])
    got = lid_closed(i['lid'], i['hands'], i['container'], *args)
    if got is not e['lidClosed']:
        raise Mismatch(f"lidClosed：期待 {e['lidClosed']}、実際 {got}")
    return {'lidPosition3d': d}


def run_sequence(v):
    c = ContaminationCounter(k=v['params']['k'], lost_timeout_ms=v['params']['lostTimeoutMs'])
    inside, events = [], []
    for f in v['frames']:
        r = c.update(f['timestampMs'], f['hands'], f['containers'])
        inside.append({cid: r['containers'][cid]['inside'] for cid in r['containers']})
        events += r['ended']
    events += c.finish()
    if inside != v['expected']['inside']:
        bad = next(i for i, (a, b) in enumerate(zip(inside, v['expected']['inside'])) if a != b)
        raise Mismatch(f"フレーム {bad} の侵入：期待 {v['expected']['inside'][bad]}、実際 {inside[bad]}")
    if events != v['expected']['events']:
        raise Mismatch(f"イベント：期待 {v['expected']['events']}、実際 {events}")
    return {}


def main():
    files = sorted((ROOT / 'spec' / 'vectors').glob('[0-9][0-9][0-9]-*.json'))
    failed = 0
    for f in files:
        v = json.loads(f.read_text(encoding='utf-8'))
        try:
            diffs = {'frame': run_frame, 'region': run_region, 'lid': run_lid, 'sequence': run_sequence}[v['kind']](v)
            worst = '、'.join(f'{k} {d:.1e}' for k, d in diffs.items() if d > 0)
            print(f"  ok    {v['id']}" + (f'（最大の差：{worst}）' if worst else ''))
        except Exception as e:  # noqa: BLE001  実装が例外を投げた場合も失敗として数える
            failed += 1
            kind = '' if isinstance(e, Mismatch) else f'{type(e).__name__}: '
            print(f"  FAIL  {v['id']}：{kind}{e}")
    print(f'\nPython：{len(files) - failed} / {len(files)} 件が通った')
    return 1 if failed or not files else 0


if __name__ == '__main__':
    sys.exit(main())
