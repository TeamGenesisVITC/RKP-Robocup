/* Genesis LFR: procedural three.js (r128 core) model of the line-follower robot.
   window.GenesisLFR.build(THREE,{palette, linearColors=true}) -> {group, wheels:[left,right], sensors[16], led}
   group: Y up, nose +Z, origin on the floor under the axle centre, 1 unit = 1 m (real size). */
(function () {
'use strict';
var DEF = { mask: '#0E6B45', maskDark: '#0A4F33', pad: '#D9A441', silk: '#F2F5F0', ic: '#232926',
  metal: '#C9CED1', brass: '#B58A3C', tyre: '#151716', pin: '#D9A441', hub: '#E8EBE6', clamp: '#ECEEEA',
  edge: '#5B6B3A', mcu: '#1B2530', enc: '#1D2C4A', steel: '#8E9692', ink: '#121815', cap: '#A98B62',
  lens: '#BFD3E6', signal: '#2EE08A' };

function build(T, opts) {
  var P = {}, k, pal = (opts && opts.palette) || {};
  for (k in DEF) P[k] = pal[k] || DEF[k];
  // model is built in millimetres inside g, which is scaled to metres
  var lin = !opts || opts.linearColors !== false;
  var S = 0.535, PI = Math.PI, TOP = 11, BOT = 9.4, AX = 16, GC = {}, i;
  var root = new T.Group(), g = new T.Group();
  root.name = 'GenesisLFR'; g.scale.setScalar(0.001); root.add(g);
  function X(sx) { return (150 - sx) * S; }   // lfr.svg x -> mm (robot left = +X)
  function Z(sy) { return (283 - sy) * S; }   // lfr.svg y -> mm (nose = +Z, axle at svg y=283)

  function M(c, m, r, o) {
    var p = { color: c, metalness: m || 0, roughness: r == null ? 0.6 : r };
    for (var k in o) p[k] = o[k];
    var m = new T.MeshStandardMaterial(p);     // r128 has no colour management: palette is sRGB, shading is linear
    if (lin) { m.color.convertSRGBToLinear(); m.emissive.convertSRGBToLinear(); }
    return m;
  }
  function add(G, m, x, y, z, par) {
    var o = new T.Mesh(G, m); o.position.set(x || 0, y || 0, z || 0);
    o.castShadow = o.receiveShadow = true; (par || g).add(o); return o;
  }
  function inst(G, m, pts, par) {             // pts: [x,y,z,rotY]
    var I = new T.InstancedMesh(G, m, pts.length), o = new T.Object3D();
    pts.forEach(function (p, i) {
      o.position.set(p[0], p[1], p[2]); o.rotation.y = p[3] || 0; o.updateMatrix(); I.setMatrixAt(i, o.matrix);
    });
    I.castShadow = I.receiveShadow = true; I.frustumCulled = false; (par || g).add(I); return I;
  }
  // crease-angle normals for non-indexed geometry: rounds bevels, keeps hard edges
  function smooth(G) {
    G.computeVertexNormals();
    var p = G.attributes.position.array, n = G.attributes.normal.array, m = {}, out = new Float32Array(n.length), i, k;
    for (i = 0; i < p.length; i += 3) {
      k = Math.round(p[i] * 500) + ',' + Math.round(p[i + 1] * 500) + ',' + Math.round(p[i + 2] * 500);
      (m[k] || (m[k] = [])).push(i);
    }
    for (k in m) {
      var a = m[k];
      for (var u = 0; u < a.length; u++) {
        var c = a[u], x = 0, y = 0, z = 0;
        for (var v = 0; v < a.length; v++) {
          var j = a[v];
          if (n[c] * n[j] + n[c + 1] * n[j + 1] + n[c + 2] * n[j + 2] > 0.62) { x += n[j]; y += n[j + 1]; z += n[j + 2]; }
        }
        var l = Math.sqrt(x * x + y * y + z * z) || 1;
        out[c] = x / l; out[c + 1] = y / l; out[c + 2] = z / l;
      }
    }
    n.set(out); return G;
  }
  function arc(p, cx, cy, r, a0, a1, n, mv) {  // polyline arc, n segments (end point included)
    for (var i = 0; i <= n; i++) {
      var a = a0 + (a1 - a0) * i / n, x = cx + r * Math.cos(a), y = cy + r * Math.sin(a);
      if (mv && !i) p.moveTo(x, y); else p.lineTo(x, y);
    }
    return p;
  }
  function circ(p, cx, cy, r, n) { return arc(p, cx, cy, r, 0, 2 * PI * (n - 1) / n, n - 1, 1); }
  function rr(w, h, c) {                       // centred rounded rectangle
    var a = w / 2, b = h / 2, s = new T.Shape(); c = Math.min(c, a * 0.9, b * 0.9);
    s.moveTo(-a + c, -b); s.lineTo(a - c, -b); s.quadraticCurveTo(a, -b, a, -b + c);
    s.lineTo(a, b - c); s.quadraticCurveTo(a, b, a - c, b); s.lineTo(-a + c, b);
    s.quadraticCurveTo(-a, b, -a, b - c); s.lineTo(-a, -b + c); s.quadraticCurveTo(-a, -b, -a + c, -b);
    return s;
  }
  // extrude with rounded bevel; result spans 0..len on the chosen axis ('x', else y)
  function ex(s, len, bv, ax, lo) {
    var G = new T.ExtrudeGeometry(s, { depth: len - 2 * bv, bevelEnabled: bv > 0, bevelThickness: bv,
      bevelSize: bv, bevelSegments: lo ? 1 : 2, curveSegments: lo ? 1 : 3 });
    if (ax === 'x') { G.rotateY(PI / 2); G.translate(bv, 0, 0); } else { G.rotateX(-PI / 2); G.translate(0, bv, 0); }
    return smooth(G);
  }
  function rb(w, h, d, r, lo) {                // rounded box, base at y=0
    var k = 'r' + [w, h, d, r, lo];
    r = r || Math.min(w, h, d) * 0.12;
    return GC[k] || (GC[k] = ex(rr(w - 2 * r, d - 2 * r, r * 1.2), h, r, 0, lo));
  }
  function box(w, h, d) { var k = 'b' + [w, h, d]; return GC[k] || (GC[k] = new T.BoxGeometry(w, h, d).translate(0, h / 2, 0)); }
  function rev(pts, seg, ax) {                 // lathe from [r,y,...]; ax -> axis along X
    var a = [], i; for (i = 0; i < pts.length; i += 2) a.push(new T.Vector2(pts[i], pts[i + 1]));
    var G = new T.LatheGeometry(a, seg); if (ax) G.rotateZ(-PI / 2); return G;
  }
  function cyl(r, h, seg, c, ax) {             // chamfered cylinder, base at 0 (doubled points = hard edges)
    var k = 'c' + [r, h, seg, c, ax]; c = c || 0;
    return GC[k] || (GC[k] = rev([0, 0, r - c, 0, r - c, 0, r, c, r, c, r, h - c, r, h - c, r - c, h, r - c, h, 0, h], seg, ax));
  }

  var mIC = M(P.ic, 0, 0.55), mMetal = M(P.metal, 0.9, 0.3), mBrass = M(P.brass, 0.85, 0.35),
    mGear = M(P.brass, 0.8, 0.5), mTyre = M(P.tyre, 0, 0.9), mPin = M(P.pin, 0.9, 0.3), mHub = M(P.hub, 0, 0.5),
    mClamp = M(P.clamp, 0, 0.55), mSteel = M(P.steel, 0.85, 0.4), mInk = M(P.ink, 0, 0.6),
    mMcu = M(P.mcu, 0.1, 0.45), mEnc = M(P.enc, 0.1, 0.45), mCap = M(P.cap, 0, 0.6), mLens = M(P.lens, 0, 0.2);

  // ---- PCB top texture: traces, pads, silkscreen (drawn in lfr.svg coordinates) ----
  function tex() {
    var c = document.createElement('canvas'), K = 1024 / 374, x, i, s;
    c.width = 548; c.height = 1024; x = c.getContext('2d'); x.scale(K, K); x.translate(-50, -16);
    x.fillStyle = P.mask; x.fillRect(40, 6, 220, 394); x.lineJoin = x.lineCap = 'round';
    function st(d, w) { x.strokeStyle = P.maskDark; x.lineWidth = w; x.stroke(new Path2D(d)); }
    function dot(a, b, r, col) { x.fillStyle = col || P.pad; x.beginPath(); x.arc(a, b, r, 0, 7); x.fill(); }
    function pad(a, b, w, h) { x.fillStyle = P.pad; x.fillRect(a - w / 2, b - h / 2, w, h); }
    function via(a, b, r) { dot(a, b, r); dot(a, b, r * 0.45, '#08130E'); }
    function txt(t, cx, y, px, sp) {
      x.font = '700 ' + px + 'px Arial,Helvetica,sans-serif'; x.fillStyle = P.silk; x.textAlign = 'left';
      var w = -sp, i, p; for (i = 0; i < t.length; i++) w += x.measureText(t[i]).width + sp;
      for (p = cx - w / 2, i = 0; i < t.length; i++) { x.fillText(t[i], p, y); p += x.measureText(t[i]).width + sp; }
    }
    st('M139 148V178L127 192V316L98 346H84M161 148V178L173 192V316L202 346H222M133 228V316L112 372M167 228V316L188 372M150 226V360M132 56H168M150 44V56', 2.6);
    st('M100 190V180L130 158M200 190V180L170 158M108 218L121 232V250M192 218L179 232V250M115 266V300H108M185 266V300H192M72 334V328H97M218 332V326H203M232 364V352L226 346M143 148V172L150 180V190M157 148V172', 1.2);
    for (i = 0; i < 16; i++) {
      s = 87 + 8.4 * i; st('M' + s + ' 34V38L' + (131 + 2.5 * i) + ' 48V62', 0.9);
      pad(s, 22, 3.4, 2.2); pad(s, 33, 3.4, 2.2);
    }
    for (i = 0; i < 17; i++) { via(129.5, 66 + 4.75 * i, 1.5); via(170.5, 66 + 4.75 * i, 1.5); }
    [81.2, 218.8].forEach(function (a) { x.strokeStyle = P.pad; x.lineWidth = 2.2; x.beginPath(); x.arc(a, 41, 4.6, 0, 7); x.stroke(); });
    [100, 200].forEach(function (a) { for (i = 0; i < 8; i++) { pad(a - 7.66 + 2.19 * i, 191.6, 1, 3.4); pad(a - 7.66 + 2.19 * i, 216.4, 1, 3.4); } });
    [115, 185].forEach(function (a) { for (i = 0; i < 7; i++) { pad(a - 7.66 + 2.555 * i, 249.2, 1, 3.2); pad(a - 7.66 + 2.555 * i, 264.8, 1, 3.2); } });
    dot(108, 304, 3); dot(192, 304, 3);
    [127, 200, 173, 200, 127, 262, 173, 262, 133, 232, 167, 232, 150, 232, 98, 346, 202, 346, 112, 372, 188, 372, 150, 352,
      130, 158, 170, 158, 121, 236, 179, 236, 97, 328, 203, 328, 108, 182, 192, 182, 86, 204, 214, 204, 150, 184, 66, 326, 240, 384, 60, 384]
      .forEach(function (v, i, a) { if (!(i & 1)) via(v, a[i + 1], 1.1); });
    x.strokeStyle = P.silk; x.lineWidth = 0.6;
    [[80, 19.5, 140, 16], [59, 335, 26, 44], [211, 335.5, 14, 25], [135, 367, 30, 18], [89, 193, 22, 22], [189, 193, 22, 22],
      [96, 269, 42, 28], [162, 269, 42, 28], [105, 250, 20, 14], [175, 250, 20, 14]].forEach(function (r) { x.strokeRect(r[0], r[1], r[2], r[3]); });
    x.beginPath(); x.arc(150, 208, 17.5, 0, 7); x.stroke();
    txt('GENESIS LFR', 150, 336, 8.5, 1); x.fillRect(134, 341, 32, 1.5); txt('REV A', 150, 350, 4.6, 0.6);
    txt('M1', 112, 313, 4.6, 0.3); txt('M2', 188, 313, 4.6, 0.3); txt('U3', 98, 187, 4.2, 0.3); txt('U4', 202, 187, 4.2, 0.3);
    txt('BAT', 150, 364.5, 4.2, 0.4); txt('+', 130, 379, 6, 0); txt('-', 170, 379, 6, 0); txt('SW', 72, 333, 4.2, 0.3);
    txt('J2', 218, 333.5, 4.2, 0.3); txt('S1', 73, 30, 4.2, 0.2); txt('S16', 226, 30, 4.2, 0.2);
    var t = new T.CanvasTexture(c); t.encoding = T.sRGBEncoding; t.anisotropy = 8; return t;
  }

  // ---- PCB: outline from lfr.svg, 1.6 mm, textured top ----
  (function () {
    var sh = new T.Shape(), h;
    function ln(x, y) { sh.lineTo(X(x), -Z(y)); }
    function qd(a, b, x, y) { sh.quadraticCurveTo(X(a), -Z(b), X(x), -Z(y)); }
    function cb(a, b, c, d, x, y) { sh.bezierCurveTo(X(a), -Z(b), X(c), -Z(d), X(x), -Z(y)); }
    sh.moveTo(X(87), -Z(16)); arc(sh, X(213), -Z(33), 17 * S, -PI / 2, -3 * PI / 2, 12);
    ln(182, 50); qd(174, 50, 174, 58); ln(174, 150); cb(174, 168, 222, 176, 222, 204); cb(222, 228, 200, 232, 200, 250);
    ln(200, 312); qd(200, 320, 208, 320); ln(244, 320); qd(250, 320, 250, 326); ln(250, 382); qd(250, 390, 242, 390);
    ln(58, 390); qd(50, 390, 50, 382); ln(50, 326); qd(50, 320, 56, 320); ln(92, 320); qd(100, 320, 100, 312);
    ln(100, 250); cb(100, 232, 78, 228, 78, 204); cb(78, 176, 126, 168, 126, 150); ln(126, 58); qd(126, 50, 118, 50);
    arc(sh, X(87), -Z(33), 17 * S, PI / 2, -PI / 2, 12);
    [[150, 208, 14, 36], [81.2, 41, 3.2, 14], [218.8, 41, 3.2, 14]].forEach(function (c) {
      sh.holes.push(circ(new T.Path(), X(c[0]), -Z(c[1]), c[2] * S, c[3]));
    });
    var G = new T.ExtrudeGeometry(sh, { depth: BOT - TOP + 3.2, bevelEnabled: false, curveSegments: 14 });
    var p = G.attributes.position.array, uv = G.attributes.uv.array, n = G.groups[0].count, i0 = 0, i;
    for (i = 0; i < p.length / 3; i++) {       // top-face UVs = svg position inside the texture
      uv[2 * i] = (100 - p[3 * i] / S) / 200; uv[2 * i + 1] = 1 - (267 + p[3 * i + 1] / S) / 374;
    }
    while (i0 < n && p[3 * i0 + 2] < 0.5) i0++; // caps: bottom lid first, then top lid
    G.clearGroups(); G.addGroup(0, i0, 2); G.addGroup(i0, n - i0, 0); G.addGroup(n, p.length / 3 - n, 1);
    G.rotateX(-PI / 2); G.translate(0, BOT, 0); smooth(G);
    var top = new T.MeshPhysicalMaterial({ color: '#ffffff', roughness: 0.35, metalness: 0, clearcoat: 0.4, clearcoatRoughness: 0.25 });
    if (typeof document !== 'undefined') top.map = tex(); else { top.color.set(P.mask); if (lin) top.color.convertSRGBToLinear(); }
    add(G, [top, M(P.edge, 0, 0.7), M(P.mask, 0, 0.4)]).name = 'pcb';
  })();

  // ---- shared instanced small parts ----
  var pins = [], leadsP = [], capP = [], resP = [], endP = [];
  function leads(x, y, z, w, d, n, all) {
    for (var i = 0; i < n; i++) {
      var t = (i - (n - 1) / 2) * (w - 1.4) / (n - 1);
      leadsP.push([x + t, y, z + d / 2 + 0.3], [x + t, y, z - d / 2 - 0.3]);
      if (all) leadsP.push([x + w / 2 + 0.3, y, z + t, PI / 2], [x - w / 2 - 0.3, y, z + t, PI / 2]);
    }
  }
  function chip(sx, sy, r, cap, y) {           // 0805 passive
    var x = X(sx), z = Z(sy), c = Math.cos(r || 0) * 0.85, s = -Math.sin(r || 0) * 0.85; y = y || TOP;
    (cap ? capP : resP).push([x, y, z, r]); endP.push([x + c, y, z + s, r], [x - c, y, z - s, r]);
  }

  // ---- 16-channel IR array: packages on top (individually lit) and facing the floor ----
  var sensors = [], sb = [], se = [], sd = [], zs = Z(27.5), sG = rb(3, 1.3, 4.4, 0.25, 1);
  for (i = 0; i < 16; i++) {
    var x0 = X(87 + 8.4 * i);
    sensors.push(add(sG, M(P.ic, 0, 0.5), x0, TOP, zs)); sensors[i].name = 'sensor' + i;
    sb.push([x0, BOT - 1.3, zs]);
    se.push([x0, TOP + 1.3, zs + 1.1], [x0, BOT - 1.45, zs + 1.1]);
    sd.push([x0, TOP + 1.3, zs - 1.1], [x0, BOT - 1.45, zs - 1.1]);
    if (i > 2 && i < 13) chip(87 + 8.4 * i, 43, PI / 2);
  }
  var lensG = new T.CylinderGeometry(0.75, 0.75, 0.16, 10).translate(0, 0.08, 0);
  inst(sG, mIC, sb); inst(lensG, mLens, se); inst(lensG, mInk, sd);

  // ---- front ball caster under the nose ----
  add(cyl(4.6, 6.6, 20, 0.6), mInk, 0, BOT - 6.6, Z(60));
  add(new T.SphereGeometry(3, 18, 12), mSteel, 0, 3, Z(60));

  // ---- microcontroller module on pin headers, USB-C at the nose end ----
  var yM = TOP + 3.7, led;
  [7.62, -7.62].forEach(function (x) {
    add(rb(2.5, 2.5, 43.5, 0.3, 1), mIC, x, TOP, Z(104));
    for (var i = 0; i < 17; i++) pins.push([x, BOT - 1.4, Z(66 + 4.75 * i)]);
  });
  add(ex(rr(18, 46, 1.2), 1.2, 0), mMcu, 0, TOP + 2.5, Z(103));
  add(rb(8.9, 3.2, 7.4, 0.9), mMetal, 0, yM, Z(60) - 2.6);
  add(box(6.6, 1.3, 0.3), mInk, 0, yM + 0.95, Z(60) + 0.96);
  add(rb(7, 1, 7, 0.15, 1), mIC, 0, yM, Z(96)); leads(0, yM, Z(96), 7, 7, 8, 1);
  add(rb(5, 1.3, 2.4, 0.5), mMetal, 0, yM, Z(118));
  add(rb(3, 1.5, 2.6, 0.3, 1), mMetal, X(141), yM, Z(127)); add(rb(3, 1.5, 2.6, 0.3, 1), mMetal, X(159), yM, Z(127));
  add(cyl(0.8, 0.5, 10, 0.1), mInk, X(141), yM + 1.5, Z(127)); add(cyl(0.8, 0.5, 10, 0.1), mInk, X(159), yM + 1.5, Z(127));
  led = add(rb(1.8, 0.7, 1, 0.15, 1), M(P.signal, 0, 0.4, { emissive: P.signal, emissiveIntensity: 1.5 }), 0, yM, Z(137));
  led.name = 'led';
  chip(141, 109, 0, 0, yM); chip(159, 109, 0, 1, yM); chip(141, 80, PI / 2, 1, yM); chip(159, 80, PI / 2, 1, yM);

  // ---- ICs on the bulge, motor drivers at the waist, passives ----
  [100, 200].forEach(function (sx) {
    add(rb(9.6, 1.5, 10.7, 0.25), mIC, X(sx), TOP, Z(204)); leads(X(sx), TOP, Z(204), 9.6, 10.7, 8);
    add(cyl(0.5, 0.06, 10), mClamp, X(sx - 6), TOP + 1.5, Z(199));
  });
  [115, 185].forEach(function (sx) {
    add(rb(9.6, 1.2, 6.4, 0.2), mIC, X(sx), TOP, Z(257)); leads(X(sx), TOP, Z(257), 9.6, 6.4, 7);
  });
  chip(118, 186, 0, 1); chip(182, 186, 0, 1); chip(100, 224); chip(200, 224); chip(132, 241, PI / 2); chip(168, 241, PI / 2);
  chip(112, 243, 0, 1); chip(188, 243, 0, 1); chip(140, 170); chip(160, 170, 0, 1); chip(150, 306, 0, 1); chip(122, 306); chip(178, 306);

  // ---- tail: three tact switches, 4-pin header, bulk capacitor, battery connector ----
  [345, 357, 369].forEach(function (sy) {
    add(rb(6, 3.3, 6, 0.3), mMetal, X(72), TOP, Z(sy)); add(cyl(1.7, 1.2, 14, 0.3), mInk, X(72), TOP + 3.3, Z(sy));
  });
  add(rb(2.54, 2.5, 10.4, 0.3, 1), mIC, X(218), TOP, Z(348.1));
  for (i = 0; i < 4; i++) pins.push([X(218), BOT - 1.4, Z(341 + 4.75 * i)]);
  add(cyl(3.3, 0.8, 20), mInk, X(232), TOP, Z(370)); add(cyl(3.1, 6.6, 20, 0.5), mMetal, X(232), TOP + 0.8, Z(370));
  add(rb(12.5, 7, 6.5, 0.4), mClamp, 0, TOP, Z(376)); add(box(10.4, 0.3, 4.2), mInk, 0, TOP + 6.75, Z(376));
  add(box(0.9, 0.7, 0.9), mPin, 2.5, TOP + 6.9, Z(376)); add(box(0.9, 0.7, 0.9), mPin, -2.5, TOP + 6.9, Z(376));

  inst(box(0.64, 7.2, 0.64), mPin, pins); inst(box(0.35, 0.3, 0.9), mMetal, leadsP);
  inst(box(1.3, 0.6, 1.25), mCap, capP); inst(box(1.3, 0.55, 1.25), mInk, resP); inst(box(0.42, 0.66, 1.3), mMetal, endP);

  // ---- N20 gear motors with clamps and magnetic encoders (built shaft-to-+X, mirrored for the right) ----
  var a0 = Math.asin(4.6 / 5.6), canS = arc(arc(new T.Shape(), 0, 0, 5.6, -a0, a0, 8, 1), 0, 0, 5.6, PI - a0, PI + a0, 8);
  var canG = ex(canS, 15, 0.4, 'x'), plateG = ex(rr(11.7, 9.7, 1.2), 0.8, 0.15, 'x'), encG = ex(rr(13, 10.5, 1), 1, 0, 'x');
  var cl = new T.Shape();
  cl.moveTo(-9.2, 0); cl.lineTo(-9.2, 1.3); cl.lineTo(-7.3, 1.3); cl.lineTo(-7.3, 8.8); cl.quadraticCurveTo(-7.3, 11, -5.1, 11);
  cl.lineTo(5.1, 11); cl.quadraticCurveTo(7.3, 11, 7.3, 8.8); cl.lineTo(7.3, 1.3); cl.lineTo(9.2, 1.3); cl.lineTo(9.2, 0);
  cl.lineTo(6.4, 0); cl.lineTo(6.4, 6.6); cl.quadraticCurveTo(6.4, 10.4, 3.4, 10.4); cl.lineTo(-3.4, 10.4);
  cl.quadraticCurveTo(-6.4, 10.4, -6.4, 6.6); cl.lineTo(-6.4, 0);
  var clampG = ex(cl, 6, 0.3, 'x'), mMag = M('#34373C', 0.7, 0.35);
  function motor(sg) {
    var m = new T.Group(); m.position.y = AX; m.rotation.y = sg > 0 ? 0 : PI; m.name = sg > 0 ? 'motorL' : 'motorR'; g.add(m);
    add(cyl(3.5, 2, 24, 0.3, 1), mMag, 1.5, 0, 0, m);              // encoder magnet on the rear shaft
    add(cyl(0.5, 4, 8, 0, 1), mSteel, 1.5, 0, 0, m);
    add(encG, mEnc, 4.4, 0.25, 0, m);                              // encoder PCB, hall sensors, connector
    add(box(0.5, 1.6, 1.4), mIC, 4.15, -1.8, 4.9, m); add(box(0.5, 1.6, 1.4), mIC, 4.15, -1.8, -4.9, m);
    add(rb(1.7, 1.7, 7, 0.2, 1), mClamp, 3.55, 3.75, 0, m);
    inst(box(0.4, 0.4, 0.5), mPin, [-2.5, -1.5, -0.5, 0.5, 1.5, 2.5].map(function (z) { return [3.2, 5.45, z]; }), m);
    add(canG, mMetal, 5.5, 0, 0, m);                               // 12 x 10 mm flatted can
    add(clampG, mClamp, 7.5, -5, 0, m);
    add(cyl(1.3, 0.9, 12, 0.2), mSteel, 10.5, -3.4, 8.4, m); add(cyl(1.3, 0.9, 12, 0.2), mSteel, 10.5, -3.4, -8.4, m);
    [20.5, 23.2, 25.9, 28.7].forEach(function (x) { add(plateG, mBrass, x, 0, 0, m); });   // gearbox plate stack
    add(cyl(3.4, 1.9, 18, 0.2, 1), mGear, 21.3, 0.8, 1.5, m); add(cyl(2.4, 1.9, 14, 0.2, 1), mSteel, 24, -1, -2.2, m);
    add(cyl(3.7, 2, 18, 0.2, 1), mGear, 26.7, 0.4, -0.8, m); add(cyl(1.6, 1.9, 12, 0.2, 1), mSteel, 21.3, -2.6, -3, m);
    inst(cyl(0.6, 9, 8, 0, 1), mBrass, [[20.5, 3.9, 4.9], [20.5, 3.9, -4.9], [20.5, -3.9, 4.9], [20.5, -3.9, -4.9]], m);
    add(cyl(2, 1, 16, 0.2, 1), mBrass, 29.5, 0, 0, m);
  }

  // ---- wheels: 32 mm, rubber tyre on a spoked hub, 3 mm D-shaft; spin about local X ----
  var tyreG = rev([11.5, -4, 14.9, -4, 15.7, -3.6, 16, -2.8, 16, -1.7, 15.5, -1.5, 15.5, -1.1, 16, -0.9, 16, 0.9, 15.5, 1.1, 15.5, 1.5,
    16, 1.7, 16, 2.8, 15.7, 3.6, 14.9, 4, 11.5, 4, 11.5, -4], 56, 1);
  var hubS = circ(new T.Shape(), 0, 0, 11.4, 44), dS = arc(new T.Shape(), 0, 0, 1.3, 0.84, 2 * PI - 0.84, 12, 1);
  for (i = 0; i < 5; i++) hubS.holes.push(circ(new T.Path(), 7.1 * Math.cos(i * 1.2566), 7.1 * Math.sin(i * 1.2566), 2.7, 14));
  var hubG = ex(hubS, 3.4, 0.3, 'x'), shaftG = ex(dS, 11.5, 0.2, 'x');
  function wheel(sg) {
    var w = new T.Object3D(), n = new T.Group(); w.position.set(sg * 38, AX, 0); w.name = sg > 0 ? 'wheelL' : 'wheelR';
    n.rotation.y = sg > 0 ? 0 : PI; w.add(n); g.add(w);
    add(tyreG, mTyre, 0, 0, 0, n); add(hubG, mHub, -1.7, 0, 0, n);
    add(cyl(3.4, 7, 20, 0.3, 1), mHub, -5, 0, 0, n); add(shaftG, mSteel, -8.5, 0, 0, n);
    return w;
  }
  motor(1); motor(-1);
  return { group: root, wheels: [wheel(1), wheel(-1)], sensors: sensors, led: led };
}
window.GenesisLFR = { build: build };
})();
