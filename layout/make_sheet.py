"""作業域の配置（layout.json）を検査し、机に敷くシート（A3 横、実寸）を作る。

    python layout/make_sheet.py            （リポジトリの根で）検査して、通れば sheet_A3.pdf と sheet_preview.png を書く
    python layout/make_sheet.py --check    検査だけ

検査（1 つでも通らなければシートを作らない）：
- 置き場所・作業中の手の位置が、扱っていない容器の開口部の軸から「開口部の半径 + 拳の半幅」以上離れている
  （正しい操作で侵入イベントが出ないため。spec/handframe.md 第 7 節）
- 手（拳の半幅を含む）が内蔵カメラの画面に収まる（A1 の内部パラメータ）
- 2 つの容器の開口部が画像の上で重ならない（把持は 2 次元で判定するため）
- すべての置き場所が作業域（workAreaZ）の深さにある
- 印がシートの印刷できる範囲に収まる

シートは机の上の平面（X と Z）を 1:1 で描く。紙の上端が PC 側、下端が被験者側。紙の左が被験者の左（+X）。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PAGE_W, PAGE_H = 420.0, 297.0          # A3 横、mm
PAGE_MARGIN = 8.0                       # 印刷できない縁の余裕
EDGE_LINE_FROM_TOP = 12.0               # PC の手前の縁に合わせる線の位置（紙の上端から）
WAVE_PALM_ABOVE_DESK = (170.0, 320.0)   # 手振りの手のひら中心の高さ（机から）。手順書と揃える。
                                        # 40 cm で手全体（指先・手首）が画面に入るのは 14.6〜33.8 cm。上下に約 2 cm の余裕
WAVE_HAND_EXTENT = (110.0, 60.0)        # 手のひら中心から上（指先）・下（手首）への広がり
FONT_CANDIDATES = ['C:/Windows/Fonts/BIZ-UDGothicR.ttc', 'C:/Windows/Fonts/YuGothR.ttc', 'C:/Windows/Fonts/meiryo.ttc']


def load():
    raw = (HERE / 'layout.json').read_bytes()
    layout = json.loads(raw.decode('utf-8'))
    cal = json.loads((ROOT / 'calib' / 'webcam_intrinsics.json').read_text(encoding='utf-8'))
    K = cal['K']
    cam = {'fx': K[0][0], 'fy': K[1][1], 'cx': K[0][2], 'cy': K[1][2], 'W': cal['image_width'], 'H': cal['image_height']}
    # 改行を LF に揃えてから計算する。git の autocrlf で CRLF になってもシートのハッシュと一致させるため
    # （シミュレータの simulator/ui/scene.js の layoutHash と同じ規則）
    return layout, cam, hashlib.sha256(raw.replace(b'\r\n', b'\n')).hexdigest()[:12]


def tip_offset_x(layout, z):
    """ピペットの先端の、手からの X 方向のずれ［mm］。画像の上で一定の画素数なので、深さに比例する。"""
    t = layout['pipette']['tipOffset']
    return t['X'] * z / t['atZ']


def hand_places(layout):
    """作業中に手が来る位置。(名前, X, Z, その位置で扱っている容器の id または None)。"""
    places = []
    for c in layout['containers']:
        places.append((f"容器 {c['id']} の蓋を開け閉めする手", c['X'], c['Z'], c['id']))
        places.append((f"蓋 {c['id']} の置き場所", c['lidRest']['X'], c['lidRest']['Z'], None))
    p = layout['pipette']['rest']
    places.append(('ピペットの置き場所', p['X'], p['Z'], None))
    for c, verb in zip(layout['containers'], ('吸う', '出す')):
        places.append((f"容器 {c['id']} で{verb}ときの右手（先端が開口部の上）", c['X'] - tip_offset_x(layout, c['Z']), c['Z'], None))
    return places


def check(layout, cam):
    """(合否, 文) の一覧。"""
    out = []
    a = layout['assumptions']
    R, fist, m = layout['openingRadius'], a['fistHalfWidth'], a['imageMarginPx']
    need = R + fist
    z0, z1 = layout['workAreaZ']
    ytop = layout['tabletopY']

    # 1. 容器の軸からの距離
    for name, x, z, own in hand_places(layout):
        for c in layout['containers']:
            if c['id'] == own:
                continue
            d = math.hypot(x - c['X'], z - c['Z'])
            out.append((d >= need, f'{name} → 容器 {c["id"]} の軸：{d:.0f} mm（{need:.0f} mm 以上）'))

    # 2. 画面に収まるか（左右は拳の半幅、上下は開口部の高さから上 120 mm まで）
    def u_of(x, z):
        return cam['cx'] + cam['fx'] * x / z

    def v_of(y, z):
        return cam['cy'] + cam['fy'] * y / z
    for name, x, z, _ in hand_places(layout):
        ul, ur = u_of(x + fist, z), u_of(x - fist, z)
        lo, hi = min(ul, ur), max(ul, ur)
        vt, vb = v_of(ytop - 120.0, z), v_of(ytop, z)
        ok = lo >= m and hi <= cam['W'] - m and vt >= m and vb <= cam['H'] - m
        out.append((ok, f'{name}：画面の u {lo:.0f}〜{hi:.0f} px、v {vt:.0f}〜{vb:.0f} px（{m:.0f}〜{cam["W"] - m:.0f}、{m:.0f}〜{cam["H"] - m:.0f}）'))
    w = layout['waveMark']
    for h in WAVE_PALM_ABOVE_DESK:
        y = layout['deskY'] - h
        vt, vb = v_of(y - WAVE_HAND_EXTENT[0], w['Z']), v_of(y + WAVE_HAND_EXTENT[1], w['Z'])
        lo, hi = u_of(w['X'] - fist, w['Z']), u_of(w['X'] + fist, w['Z'])
        ok = vt >= m and vb <= cam['H'] - m and lo >= m and hi <= cam['W'] - m
        out.append((ok, f'手振り（手のひらが机から {h / 10:.0f} cm）：画面の v {vt:.0f}〜{vb:.0f} px（{m:.0f}〜{cam["H"] - m:.0f}）'))

    # 3. 容器どうしが画像の上で重ならない
    cs = layout['containers']
    for i in range(len(cs)):
        for j in range(i + 1, len(cs)):
            p, q = cs[i], cs[j]
            d = math.hypot(u_of(p['X'], p['Z']) - u_of(q['X'], q['Z']), v_of(ytop, p['Z']) - v_of(ytop, q['Z']))
            need_px = R * cam['fx'] / p['Z'] + R * cam['fx'] / q['Z'] + m
            out.append((d >= need_px, f'容器 {p["id"]} と {q["id"]} の画像上の中心の距離：{d:.0f} px（{need_px:.0f} px 以上）'))

    # 6. 掴める範囲（楕円）が、同じ工程で同時に掴める物どうし・離す先どうしで画像の上で重ならない
    for ok, msg in zone_checks(layout, cam):
        out.append((ok, msg))

    # 4. 作業域の深さ
    pts = [(f'容器 {c["id"]}', c['Z']) for c in cs] + [(f'蓋 {c["id"]} の置き場所', c['lidRest']['Z']) for c in cs]
    pts += [('ピペットの置き場所', layout['pipette']['rest']['Z']), ('手振りの印', w['Z'])]
    for name, z in pts:
        out.append((z0 <= z <= z1, f'{name}：深さ {z / 10:.1f} cm（作業域 {z0 / 10:.0f}〜{z1 / 10:.0f} cm）'))

    # 5. シートに収まる
    for name, x, z in marks(layout):
        px, py = to_page(layout, x, z)
        ok = PAGE_MARGIN <= px <= PAGE_W - PAGE_MARGIN and PAGE_MARGIN <= py <= PAGE_H - PAGE_MARGIN
        out.append((ok, f'{name}：印は紙の上で ({px:.0f}, {py:.0f}) mm'))
    return out


def zones(layout, cam):
    """掴める範囲と先の範囲。名前 → (u, v, 横の半径, 縦の半径)［画素］。シミュレータの simulator/ui/scene.js と同じ形。"""
    zs = layout['zones']
    ytop = layout['tabletopY']
    lift, hw, hh = zs['gripLiftMm'], zs['halfWidthMm'], zs['halfHeightMm']

    def grab(x, z):
        return (cam['cx'] + cam['fx'] * x / z, cam['cy'] + cam['fy'] * (ytop - lift) / z, hw * cam['fx'] / z, hh * cam['fy'] / z)
    out = {}
    for c in layout['containers']:
        out[f'容器 {c["id"]}'] = grab(c['X'], c['Z'])
        out[f'蓋 {c["id"]} の置き場所'] = grab(c['lidRest']['X'], c['lidRest']['Z'])
        R = layout['openingRadius']
        out[f'容器 {c["id"]} の先の範囲'] = (cam['cx'] + cam['fx'] * c['X'] / c['Z'], cam['cy'] + cam['fy'] * ytop / c['Z'],
                                          R * cam['fx'] / c['Z'], hh * cam['fy'] / c['Z'])
    p = layout['pipette']['rest']
    out['ピペットの置き場所'] = grab(p['X'], p['Z'])
    return out


# 同時に掴める候補になる組（6 工程を正しくたどるとき）と、離すときに見分ける組
#   工程 1：容器 A・容器 B・ピペット　　工程 2：蓋 A の置き場所・容器 B・ピペット　　工程 3：蓋 A の置き場所・容器 B
#   工程 4：容器 A・容器 B　　工程 5〜6：容器 A・蓋 B の置き場所・ピペット
#   蓋を離すときは自分の容器と自分の置き場所を見分ける
ZONE_PAIRS = [
    ('容器 A', '容器 B'), ('容器 A', 'ピペットの置き場所'), ('容器 B', 'ピペットの置き場所'),
    ('蓋 A の置き場所', '容器 B'), ('蓋 A の置き場所', 'ピペットの置き場所'),
    ('容器 A', '蓋 B の置き場所'), ('蓋 B の置き場所', 'ピペットの置き場所'),
    ('容器 A', '蓋 A の置き場所'), ('容器 B', '蓋 B の置き場所'),
    ('容器 A の先の範囲', '容器 B の先の範囲'),
]


def zone_checks(layout, cam):
    """楕円どうしが重ならないか。縦横の比がどの楕円も同じ（深さで一様に縮む）ので、和の楕円で厳密に判定できる。"""
    z = zones(layout, cam)
    m = layout['assumptions']['imageMarginPx']
    out = []
    for a, b in ZONE_PAIRS:
        (ua, va, rxa, rya), (ub, vb, rxb, ryb) = z[a], z[b]
        k = math.hypot((ua - ub) / (rxa + rxb + m), (va - vb) / (rya + ryb + m))
        out.append((k >= 1.0, f'{a} と {b}：画像の上で重ならない（離れ具合 {k:.2f}、1 以上）'))
    return out


def marks(layout):
    out = [(f'容器 {c["id"]}', c['X'], c['Z']) for c in layout['containers']]
    out += [(f'蓋 {c["id"]} の置き場所', c['lidRest']['X'], c['lidRest']['Z']) for c in layout['containers']]
    out += [('ピペットの置き場所', layout['pipette']['rest']['X'], layout['pipette']['rest']['Z']),
            ('手振り', layout['waveMark']['X'], layout['waveMark']['Z'])]
    return out


def to_page(layout, x, z):
    """カメラ座標の机の上の点 → 紙の座標（mm、左上が原点、下向きが +）。紙の左が +X（被験者の左）。"""
    return PAGE_W / 2 - x, EDGE_LINE_FROM_TOP + (z - layout['laptopFrontEdgeZ'])


def draw(layout, digest, out_dir):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties
    from matplotlib.patches import Circle

    matplotlib.rcParams['pdf.fonttype'] = 42
    font = next((FontProperties(fname=f) for f in FONT_CANDIDATES if Path(f).exists()), FontProperties())
    fig = plt.figure(figsize=(PAGE_W / 25.4, PAGE_H / 25.4))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, PAGE_W)
    ax.set_ylim(PAGE_H, 0)
    ax.set_aspect('equal')
    ax.axis('off')

    def P(x, z):
        return to_page(layout, x, z)

    def text(x, y, s, size=9, **kw):
        ax.text(x, y, s, fontproperties=font, fontsize=size, **kw)

    R = layout['openingRadius']
    # PC の手前の縁、左右の中央
    ax.plot([0, PAGE_W], [EDGE_LINE_FROM_TOP] * 2, color='black', lw=2.0)
    text(PAGE_MARGIN + 2, EDGE_LINE_FROM_TOP + 3, '↑ PC の手前の縁をこの線に合わせる', 11, ha='left', va='top')
    cx0, _ = P(0, 0)
    ax.plot([cx0, cx0], [EDGE_LINE_FROM_TOP, PAGE_H - PAGE_MARGIN], color='black', lw=0.8, ls=(0, (8, 4)))
    text(cx0 + 2, EDGE_LINE_FROM_TOP + 3, '← PC の左右の中央（レンズの位置）をこの線に合わせる', 8, ha='left', va='top')
    hy = (layout['deskY'] - layout['tabletopY']) / 10
    text(PAGE_MARGIN + 2, EDGE_LINE_FROM_TOP + 10, f'仮想の容器の口は机から {hy:.1f} cm の高さにある。手は印の真上、その高さより上で操作する',
         8, ha='left', va='top', color='0.25')
    # 深さの目盛り
    z0, z1 = layout['workAreaZ']
    for zc in range(300, 551, 50):
        _, y = P(0, zc)
        if y > PAGE_H - PAGE_MARGIN:
            continue
        work = z0 <= zc <= z1
        ax.plot([PAGE_MARGIN, PAGE_W - PAGE_MARGIN], [y, y], color='0.55' if work else '0.8', lw=0.5 if work else 0.3)
        text(PAGE_W - PAGE_MARGIN - 1, y - 1, f'{zc / 10:.0f} cm', 8, ha='right', va='bottom', color='0.4')
    # 容器と蓋の置き場所
    for c in layout['containers']:
        x, y = P(c['X'], c['Z'])
        ax.add_patch(Circle((x, y), R, fill=False, lw=1.6, color='black'))
        ax.plot([x - 8, x + 8], [y, y], color='black', lw=1.2)
        ax.plot([x, x], [y - 8, y + 8], color='black', lw=1.2)
        text(x, y - R - 2, f'容器 {c["id"]}（{c["Z"] / 10:.0f} cm）', 11, ha='center', va='bottom')
        lx, ly = P(c['lidRest']['X'], c['lidRest']['Z'])
        ax.add_patch(Circle((lx, ly), R, fill=False, lw=1.0, color='0.3', ls=(0, (4, 3))))
        ax.plot([lx - 5, lx + 5], [ly, ly], color='0.3', lw=0.8)
        ax.plot([lx, lx], [ly - 5, ly + 5], color='0.3', lw=0.8)
        text(lx, ly + 10, f'蓋 {c["id"]} の置き場所\n（{c["lidRest"]["Z"] / 10:.0f} cm）', 9, ha='center', va='top', color='0.25')
    # ピペット：握る位置と、先端の向き
    pr = layout['pipette']['rest']
    px, py = P(pr['X'], pr['Z'])
    tx, _ = P(pr['X'] + tip_offset_x(layout, pr['Z']), pr['Z'])
    ax.plot([px, tx], [py, py], color='0.3', lw=3.0, solid_capstyle='round')
    ax.add_patch(Circle((px, py), 6, fill=False, lw=1.2, color='black'))
    text(px, py + 9, f'ピペットの置き場所（{pr["Z"] / 10:.0f} cm）\n○ が握る位置、線の先が先端', 9, ha='center', va='top', color='0.25')
    # 手振りの印
    w = layout['waveMark']
    wx, wy = P(w['X'], w['Z'])
    ax.add_patch(Circle((wx, wy), 10, fill=False, lw=1.2, color='black'))
    ax.plot([wx - 14, wx + 14], [wy, wy], color='black', lw=0.8)
    ax.plot([wx, wx], [wy - 14, wy + 14], color='black', lw=0.8)
    lo, hi = WAVE_PALM_ABOVE_DESK
    text(wx, wy + 16, f'手振り（{w["Z"] / 10:.0f} cm）：この真上、机から {lo / 10:.0f}〜{hi / 10:.0f} cm で\n右手を上下に 10 秒（左手は下ろす）',
         8, ha='center', va='top')
    # 縮尺の確認
    sx, sy = 296.0, PAGE_H - PAGE_MARGIN - 10
    ax.plot([sx, sx + 100], [sy, sy], color='black', lw=1.5)
    ax.plot([sx, sx], [sy - 100, sy], color='black', lw=1.5)
    for t in (0, 100):
        ax.plot([sx + t] * 2, [sy - 3, sy + 1.5], color='black', lw=1.0)
        ax.plot([sx - 1.5, sx + 3], [sy - t] * 2, color='black', lw=1.0)
    text(sx + 50, sy - 2, '100 mm', 8, ha='center', va='bottom')
    text(sx - 3, sy - 50, '100 mm', 8, ha='right', va='center', rotation=90)
    text(sx + 6, sy - 60, '印刷は「実際のサイズ（100 %）」で。\n2 本の線が定規で 100 mm あることを\n確かめる（縦・横とも）',
         8, ha='left', va='top')
    text(PAGE_W - PAGE_MARGIN, PAGE_H - PAGE_MARGIN, f'layout.json {digest}　（紙の左＝被験者の左）', 7,
         ha='right', va='bottom', color='0.4')

    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / 'sheet_A3.pdf')
    fig.savefig(out_dir / 'sheet_preview.png', dpi=60)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--check', action='store_true', help='検査だけ（シートを作らない）')
    args = ap.parse_args()
    layout, cam, digest = load()
    results = check(layout, cam)
    for ok, msg in results:
        print(f"  {'ok  ' if ok else 'NG  '} {msg}")
    bad = sum(1 for ok, _ in results if not ok)
    print(f'\n検査：{len(results) - bad} / {len(results)} 件が通った（layout.json {digest}）')
    if bad:
        print('通らない項目があるので、シートは作らない。')
        return 1
    if not args.check:
        draw(layout, digest, HERE)
        print(f'書き出した：{HERE / "sheet_A3.pdf"}、{HERE / "sheet_preview.png"}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
