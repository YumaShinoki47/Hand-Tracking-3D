// 作業域の配置（layout/layout.json）を画像の上に写す。層 6・7 が使う。
//
// 座標はすべて landmarks と同じ規約：画像の正規化座標（0〜1）、鏡像化しない。
// 写すときは A1 のレンズの歪みを掛ける。MediaPipe のランドマークは歪んだ画像の上の位置なので、
// 仮想の物体も同じ歪んだ画像の上に置かないと、画面の端で手と物体の位置がずれる。
// core/modelInput.js の undistortPoint の逆（テスト：simulator/tests/scene.test.mjs）。
//
// DOM を触らない。

// 掴める範囲の大きさ（gripLiftMm・halfWidthMm・halfHeightMm）は layout.json の zones にある。
// シートの検査（make_sheet.py）が同じ値で「同時に掴める物どうしが画像の上で重ならない」ことを確かめている。

/** 縁を描く多角形の頂点数 */
const RIM_POINTS = 48;

/**
 * カメラ座標の 1 点［mm］→ 画像の正規化座標 [x, y]（歪みを掛ける）。
 * Z ≤ 0 なら null。
 */
export function projectPoint(X, Y, Z, intrinsics, width, height) {
  if (!(Z > 0)) return null;
  const { fx, fy, cx, cy, dist } = intrinsics;
  const [k1, k2, p1, p2, k3] = dist;
  const x = X / Z, y = Y / Z;
  const r2 = x * x + y * y;
  const radial = 1 + k1 * r2 + k2 * r2 * r2 + k3 * r2 * r2 * r2;
  const xd = x * radial + 2 * p1 * x * y + p2 * (r2 + 2 * x * x);
  const yd = y * radial + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y;
  // undistortPoint は u = x·W − 0.5 としている（MediaPipe の正規化座標は画素の端が 0）
  return [(fx * xd + cx + 0.5) / width, (fy * yd + cy + 0.5) / height];
}

/**
 * 範囲（楕円 {center, rx, ry}、半径は画素）の中心からの「楕円で測った距離」。1 以下なら範囲の中。
 * 深さが違っても縦横の比は同じなので、複数の範囲のどれに最も近いかもこの値で比べる。
 */
export function zoneDistance(p, zone, width, height) {
  if (p === null) return Infinity;
  return Math.hypot((p[0] - zone.center[0]) * width / zone.rx, (p[1] - zone.center[1]) * height / zone.ry);
}

/** 点が範囲に入っているか */
export function inZone(p, zone, width, height) {
  return zoneDistance(p, zone, width, height) <= 1;
}

/**
 * 配置を画像に写した「場面」。
 * @returns {{
 *   width: number, height: number, tabletopY: number, deskY: number, openingRadius: number,
 *   containers: object[], lidRests: Object<string, object>, pipette: object, waveMark: object,
 * }}
 */
export function buildScene(layout, intrinsics, width, height) {
  const P = (X, Y, Z) => projectPoint(X, Y, Z, intrinsics, width, height);
  const Yt = layout.tabletopY;
  const R = layout.openingRadius;
  const { gripLiftMm, halfWidthMm, halfHeightMm } = layout.zones;
  const ring = (X, Y, Z, r) => Array.from({ length: RIM_POINTS }, (_, i) => {
    const a = 2 * Math.PI * i / RIM_POINTS;
    return P(X + r * Math.cos(a), Y, Z + r * Math.sin(a));
  });
  const zone = (X, Z) => ({ center: P(X, Yt - gripLiftMm, Z), rx: halfWidthMm * intrinsics.fx / Z, ry: halfHeightMm * intrinsics.fy / Z });

  const containers = layout.containers.map(c => ({
    id: c.id, Xc: c.X, Yc: Yt, Zc: c.Z,
    center: P(c.X, Yt, c.Z),
    rim: ring(c.X, Yt, c.Z, R),
    base: ring(c.X, layout.deskY, c.Z, R),
    grab: zone(c.X, c.Z),
    // ピペットの先が開口部の上にあるか。中心は開口部の中心、横の半径は開口部そのもの、縦は掴める範囲と同じ
    tip: { center: P(c.X, Yt, c.Z), rx: R * intrinsics.fx / c.Z, ry: halfHeightMm * intrinsics.fy / c.Z },
  }));
  const lidRests = {};
  for (const c of layout.containers) {
    const r = c.lidRest;
    lidRests[c.id] = { X: r.X, Z: r.Z, center: P(r.X, Yt, r.Z), rim: ring(r.X, Yt, r.Z, R), grab: zone(r.X, r.Z) };
  }
  const pr = layout.pipette.rest, to = layout.pipette.tipOffset;
  const pipette = {
    rest: { X: pr.X, Z: pr.Z, grip: P(pr.X, Yt - gripLiftMm, pr.Z), grab: zone(pr.X, pr.Z) },
    // 手のひら中心 → 先端の画像上のずれ［画素］。右手で持ったとき。左手で持てば x の符号を反転する
    tipOffsetPx: [to.X * intrinsics.fx / to.atZ, to.Y * intrinsics.fy / to.atZ],
  };
  const w = layout.waveMark;
  const waveMark = { X: w.X, Z: w.Z, center: P(w.X, Yt, w.Z) };
  return { width, height, tabletopY: Yt, deskY: layout.deskY, openingRadius: R, gripLiftMm, containers, lidRests, pipette, waveMark };
}

/**
 * layout.json の識別用ハッシュ（SHA-256 の先頭 12 桁）。改行を LF に揃えてから計算する
 * （git の autocrlf で CRLF になっても、敷いたシートのハッシュと一致させるため。make_sheet.py と同じ規則）。
 * @param {ArrayBuffer} bytes
 * @param {SubtleCrypto} subtle
 */
export async function layoutHash(bytes, subtle) {
  const u8 = new Uint8Array(bytes);
  const out = [];
  for (let i = 0; i < u8.length; i++) {
    if (u8[i] === 0x0d && u8[i + 1] === 0x0a) continue;
    out.push(u8[i]);
  }
  const digest = await subtle.digest('SHA-256', new Uint8Array(out));
  return [...new Uint8Array(digest)].map(b => b.toString(16).padStart(2, '0')).join('').slice(0, 12);
}
