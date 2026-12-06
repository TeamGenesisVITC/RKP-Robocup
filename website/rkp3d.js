/* rkp3d.js - RKP humanoid robot (Team Genesis, VIT Chennai) as procedural three.js r128 geometry.
 * window.GenesisRKP.build(THREE, {palette, linearColors}) -> { group, joints, setPose, status, materials }
 * group : Y up, origin on the floor at the centre of the base, robot faces +Z, 1 unit = 1 m (about 1.47 tall).
 *         Robot's own left (L) is +X.
 * opts.linearColors (default true): every palette colour (color and emissive) is converted sRGB -> linear here,
 *         for a renderer with outputEncoding = sRGBEncoding. Pass plain sRGB hex in `palette`; do not pre-convert.
 * joints: headPan, headTilt, L:{shoulderPitch, shoulderRoll, elbow, wrist, jaw}, R:{same}  (Object3D pivots)
 * setPose({headPan, headTilt, L:{pitch, roll, elbow, wrist, jaw}, R:{...}})  radians, missing keys untouched.
 *   headPan  + = head turns to the robot's left (+X)      headTilt + = looks up
 *   pitch    + = whole arm swings forward (+Z)            roll     + = arm lifts sideways away from the body
 *   elbow    + = forearm bends forward/up                 wrist    + = gripper bends forward/up
 *   jaw      + = moving jaw opens (0 = closed)
 *   Neutral (all 0): arms hang straight down, grippers point at the floor, head level.
 * The right arm is the left arm under scale.x = -1, so identical values give mirror-image motion.
 * Raw pivots (if you bypass setPose): headPan.rotation.y = pan, headTilt.rotation.x = -tilt,
 *   shoulderPitch/elbow/wrist.rotation.x = -value, shoulderRoll.rotation.z = +value, jaw.rotation.z = -value (both sides).
 * status: emissive green status-line mesh on the face. materials.accentGlow: purple light strips (mast, deck edge,
 *   face ring); materials.accentRing: chest badge ring; animate .emissiveIntensity on either.
 */
(function () {
'use strict';
function build(THREE, opts) {
  opts = opts || {};
  var PI = Math.PI, k, i, lin = opts.linearColors !== false,
    P = { white: '#F4F6F3', dark: '#232926', face: '#050608', cam: '#3C5568', blue: '#2D55C8', gold: '#D9A441',
      green: '#2EE08A', accent: '#7C3AED', accentLight: '#A78BFA', servo: '#121417', lipo: '#E8691E', pcb: '#1E6B4C',
      tyre: '#0C0D0F', steel: '#A2A8AB' };
  if (opts.palette) for (k in opts.palette) P[k] = opts.palette[k];

  function col(c) { c = new THREE.Color(c); return lin ? c.convertSRGBToLinear() : c; }
  function std(c, r, m, e, ei) {
    var o = { color: col(c), roughness: r, metalness: m || 0 };
    if (e) { o.emissive = col(e); o.emissiveIntensity = ei; }
    return new THREE.MeshStandardMaterial(o);
  }
  function phys(c, r, cc, cr) { return new THREE.MeshPhysicalMaterial({ color: col(c), roughness: r, metalness: 0, clearcoat: cc, clearcoatRoughness: cr }); }
  var M = {
    white: std(P.white, 0.55), shell: phys(P.white, 0.42, 0.45, 0.22), dark: std(P.dark, 0.6, 0.1), pipe: std(P.dark, 0.38, 0.25),
    servo: std(P.servo, 0.42, 0.25), face: phys(P.face, 0.06, 1, 0.03), lens: phys('#0A1424', 0.06, 1, 0.03), cam: std(P.cam, 0.35, 0.7),
    blue: std(P.blue, 0.4, 0.25), gold: std(P.gold, 0.3, 0.9), steel: std(P.steel, 0.32, 0.9), green: std('#000', 0.4, 0, P.green, 1.4),
    accent: std(P.accent, 0.28, 0.8), accentGlow: std('#000', 0.4, 0, P.accent, 1.8), accentRing: std('#000', 0.4, 0, P.accentLight, 0.8),
    lipo: std(P.lipo, 0.5), pcb: std(P.pcb, 0.5, 0.1), tyre: std(P.tyre, 0.85)
  };

  // ---------- helpers (geometries are cached and shared between both arms) ----------
  var C = {}, Y = new THREE.Vector3(0, 1, 0), UB = new THREE.BoxGeometry(1, 1, 1);
  function G(key, f) { return C[key] || (C[key] = f()); }
  function add(p, g, m, x, y, z, rx, ry, rz) {
    var o = new THREE.Mesh(g, m); o.position.set(x || 0, y || 0, z || 0); o.rotation.set(rx || 0, ry || 0, rz || 0);
    o.castShadow = o.receiveShadow = true; p.add(o); return o;
  }
  function grp(p, x, y, z) { var o = new THREE.Group(); o.position.set(x || 0, y || 0, z || 0); p.add(o); return o; }
  // smooth shading: area-weighted vertex normals, hard edge wherever faces meet at more than `deg`
  function fin(g, deg) {
    if (g.index) g = g.toNonIndexed();
    var p = g.attributes.position.array, n = p.length / 3, f = new Float32Array(p.length), N = new Float32Array(p.length),
      w = new Float32Array(p.length), m = new Map(), c = Math.cos((deg || 50) * PI / 180), a, b, j, o, q, x, y, z, l, key;
    for (a = 0; a < n; a += 3) {
      o = a * 3;
      var ux = p[o + 3] - p[o], uy = p[o + 4] - p[o + 1], uz = p[o + 5] - p[o + 2], vx = p[o + 6] - p[o], vy = p[o + 7] - p[o + 1], vz = p[o + 8] - p[o + 2];
      x = uy * vz - uz * vy; y = uz * vx - ux * vz; z = ux * vy - uy * vx; l = Math.sqrt(x * x + y * y + z * z); if (l) { x /= l; y /= l; z /= l; }
      for (j = 0; j < 3; j++) {
        q = o + j * 3; f[q] = x; f[q + 1] = y; f[q + 2] = z; w[q] = l;
        key = ((Math.round(p[q] * 1e4) + 1e4) * 20001 + Math.round(p[q + 1] * 1e4) + 1e4) * 20001 + Math.round(p[q + 2] * 1e4) + 1e4;
        (m.get(key) || (m.set(key, b = []), b)).push(q);
      }
    }
    m.forEach(function (a) {
      for (j = 0; j < a.length; j++) {
        o = a[j]; x = y = z = 0;
        for (b = 0; b < a.length; b++) {
          q = a[b]; l = w[q];
          if (f[o] * f[q] + f[o + 1] * f[q + 1] + f[o + 2] * f[q + 2] >= c) { x += f[q] * l; y += f[q + 1] * l; z += f[q + 2] * l; }
        }
        l = Math.sqrt(x * x + y * y + z * z) || 1; N[o] = x / l; N[o + 1] = y / l; N[o + 2] = z / l;
      }
    });
    g.setAttribute('normal', new THREE.BufferAttribute(N, 3)); return g;
  }
  function rr(w, h, r) { // rounded rectangle outline
    var s = new THREE.Shape(), x = w / 2 - r, y = h / 2 - r;
    s.absarc(x, -y, r, -PI / 2, 0); s.absarc(x, y, r, 0, PI / 2); s.absarc(-x, y, r, PI / 2, PI); s.absarc(-x, -y, r, PI, 1.5 * PI);
    return s;
  }
  function extrude(shape, d, b, n) {
    var g = new THREE.ExtrudeGeometry(shape, { depth: d - 2 * b, bevelEnabled: true, bevelThickness: b, bevelSize: b, bevelSegments: 2, curveSegments: n || 4, steps: 1 });
    g.translate(0, 0, -(d - 2 * b) / 2); return fin(g);
  }
  // filleted box: w,h,d outer size, r = corner radius of the XY outline, b = edge fillet
  function rbox(w, h, d, r, b, n) {
    b = b == null ? Math.min(0.003, Math.min(w, h, d) * 0.2) : b;
    r = Math.min(r == null ? b * 2 : r, Math.min(w, h) / 2 - 1e-4); n = n || (r > 0.015 ? 8 : r > 0.007 ? 5 : 3);
    return G('b' + [w, h, d, r, b, n], function () { return extrude(rr(w - 2 * b, h - 2 * b, Math.max(r - b, 1e-4)), d, b, n); });
  }
  function plate(w, d, t, r, b) { return G('p' + [w, d, t, r], function () { return rbox(w, d, t, r, b || Math.min(0.002, t * 0.3)).clone().rotateX(PI / 2); }); }
  function poly(pts, d, b) { return extrude(new THREE.Shape(pts.map(function (p) { return new THREE.Vector2(p[0], p[1]); })), d, b); }
  // lathe about Y from [radius, y] pairs; winding fixed automatically; raw = keep three's own normals
  function lathe(pts, n, raw, ps, pl) {
    var a = pts.map(function (p) { return new THREE.Vector2(p[0], p[1]); }), j, s = 0, g, p, q;
    function mk() { return new THREE.LatheGeometry(a, n || 32, ps || 0, pl == null ? 2 * PI : pl); }
    g = mk(); p = g.attributes.position; q = g.attributes.normal;
    for (j = 0; j < p.count; j++) s += p.getX(j) * q.getX(j) + p.getZ(j) * q.getZ(j);
    if (s < 0) { a.reverse(); g = mk(); }
    return raw ? g : fin(g);
  }
  function disc(r, h, b, n) { // filleted cylinder, axis Y
    b = b == null ? Math.min(r, h) * 0.2 : b; var e = b * 0.29, t = h / 2;
    return G('d' + [r, h, b, n], function () { return lathe([[0, -t], [r - b, -t], [r - e, e - t], [r, b - t], [r, t - b], [r - e, t - e], [r - b, t], [0, t]], n || 24); });
  }
  function screw(p, x, y, z, ax) { return add(p, G('s', function () { return new THREE.CylinderGeometry(0.0034, 0.0042, 0.003, 8); }), M.gold, x, y, z, ax === 'z' ? PI / 2 : 0, 0, ax === 'x' ? PI / 2 : 0); }
  function strut(p, m, a, b, w) { // thin bar between two points (panel seams)
    var A = new THREE.Vector3().fromArray(a), B = new THREE.Vector3().fromArray(b), d = B.clone().sub(A), o = add(p, UB, m);
    o.position.copy(A).add(B).multiplyScalar(0.5); o.scale.set(w, d.length(), w); o.quaternion.setFromUnitVectors(Y, d.normalize()); return o;
  }
  // bus servo in a chunky housing: 40 x 66 x 50 mm, output axis = local Z at the group origin, body extends along +Y
  function servo(p, x, y, z, rx, ry, rz) {
    var g = grp(p, x, y, z); g.rotation.set(rx || 0, ry || 0, rz || 0);
    add(g, rbox(0.04, 0.066, 0.05, 0.006, 0.003), M.servo, 0, 0.015, 0);
    add(g, rbox(0.041, 0.005, 0.051, 0.002, 0.001), M.dark, 0, 0.03, 0);
    return g;
  }
  // printed clevis: two thick round-ended ears gripping a servo, with hub caps; ax = joint axis, cap = hub cap material
  function clev(p, ax, o, cap) {
    for (var s = -1; s <= 1; s += 2) {
      var e = rbox(0.056, 0.1, 0.012, 0.028, 0.003), c = disc(0.017, 0.004, 0.0015, 20);
      if (ax === 'x') { add(p, e, M.white, s * o, -0.022, 0, 0, PI / 2); add(p, c, cap, s * (o + 0.0075), 0, 0, 0, 0, PI / 2); screw(p, s * (o + 0.0105), 0, 0, 'x'); }
      else { add(p, e, M.white, 0, -0.022, s * o); add(p, c, cap, 0, 0, s * (o + 0.0075), PI / 2); screw(p, 0, 0, s * (o + 0.0105), 'z'); }
    }
  }
  var Q4 = [[-1, -1], [1, -1], [-1, 1], [1, 1]];

  var root = new THREE.Group(), J = { L: {}, R: {} };
  root.name = 'RKP';

  // ---------- mobile base: black lower deck with light ring, blue upper deck, wheels, electronics ----------
  var base = grp(root);
  add(base, plate(0.52, 0.56, 0.02, 0.03, 0.004), M.dark, 0, 0.1, 0);
  add(base, plate(0.528, 0.568, 0.006, 0.034, 0.0015), M.accentGlow, 0, 0.1, 0).castShadow = false;   // deck edge light ring
  add(base, plate(0.44, 0.44, 0.02, 0.022, 0.004), M.blue, 0, 0.22, -0.04);
  add(base, rbox(0.36, 0.1, 0.3, 0.01, 0.004), M.dark, 0, 0.16, -0.09);                 // drive electronics bay
  var tyre = lathe([[0.04, -0.018], [0.057, -0.021], [0.0635, -0.015], [0.065, 0], [0.0635, 0.015], [0.057, 0.021], [0.04, 0.018]], 36);
  Q4.forEach(function (q) {
    var x = q[0], z = q[1], zc = -0.04 + z * 0.19, zw = z * 0.19;
    add(base, G('so', function () { return new THREE.CylinderGeometry(0.008, 0.008, 0.1, 6); }), M.gold, x * 0.19, 0.16, zc);   // brass standoff
    screw(base, x * 0.19, 0.2305, zc); screw(base, x * 0.235, 0.1105, z * 0.255);
    add(base, tyre, M.tyre, x * 0.292, 0.065, zw, 0, 0, PI / 2);
    add(base, disc(0.042, 0.038, 0.005, 28), M.steel, x * 0.292, 0.065, zw, 0, 0, PI / 2);            // hub
    add(base, disc(0.015, 0.046, 0.003, 16), M.accent, x * 0.292, 0.065, zw, 0, 0, PI / 2);
    add(base, disc(0.024, 0.085, 0.004, 20), M.servo, x * 0.212, 0.065, zw, 0, 0, PI / 2);            // gear motor
    add(base, rbox(0.014, 0.07, 0.064, 0.006), M.dark, x * 0.253, 0.066, zw);                         // motor bracket
  });
  add(base, rbox(0.15, 0.04, 0.055, 0.008, 0.005), M.lipo, 0.1, 0.13, 0.228);            // LiPo pack
  add(base, rbox(0.022, 0.043, 0.058, 0.006), M.servo, 0.06, 0.13, 0.228); add(base, rbox(0.022, 0.043, 0.058, 0.006), M.servo, 0.14, 0.13, 0.228);
  add(base, plate(0.11, 0.075, 0.002, 0.004), M.pcb, -0.11, 0.124, 0.225);               // controller PCB
  Q4.forEach(function (q) { add(base, disc(0.003, 0.018, 0.0005, 8), M.gold, -0.11 + q[0] * 0.048, 0.117, 0.225 + q[1] * 0.03); });
  add(base, rbox(0.026, 0.005, 0.026), M.servo, -0.115, 0.1275, 0.23); add(base, rbox(0.034, 0.009, 0.009), M.servo, -0.11, 0.1295, 0.198);
  add(base, rbox(0.015, 0.012, 0.018), M.steel, -0.15, 0.131, 0.235); add(base, rbox(0.013, 0.008, 0.022), M.steel, -0.075, 0.129, 0.235);

  // ---------- mast: flanged foot, thick pipe with light strip, tapered shroud into the torso ----------
  add(base, lathe([[0, 0.23], [0.11, 0.23], [0.11, 0.241], [0.106, 0.245], [0.084, 0.247], [0.071, 0.26], [0.063, 0.285], [0.0585, 0.312], [0, 0.312]], 48), M.dark);
  for (i = 0; i < 6; i++) screw(base, 0.096 * Math.cos(i * PI / 3 + PI / 6), 0.2475, 0.096 * Math.sin(i * PI / 3 + PI / 6));
  add(base, new THREE.CylinderGeometry(0.058, 0.058, 0.34, 48, 1, true), M.pipe, 0, 0.4, 0);
  add(base, lathe([[0.0585, 0.545], [0.063, 0.552], [0.07, 0.575], [0.09, 0.628], [0.094, 0.636], [0.094, 0.652], [0, 0.652]], 48), M.dark);
  add(base, rbox(0.024, 0.25, 0.006, 0.012, 0.002), M.servo, 0, 0.43, 0.0565);
  add(base, rbox(0.01, 0.226, 0.004, 0.005, 0.001), M.accentGlow, 0, 0.43, 0.0588).castShadow = false; // mast light strip

  // ---------- torso: decagonal printed bucket, flat panel at the front ----------
  var T = grp(root, 0, 0.64, 0), R = 0.19, R0 = 0.085, ZS = 0.92, yj = 0.15, yt = 0.46;
  function facet(g) { g = g.toNonIndexed(); g.scale(1, 1, ZS); g.computeVertexNormals(); return g; }
  function tv(n, r, y) { var a = (n + 0.5) * PI / 5; return [r * Math.sin(a), y, ZS * r * Math.cos(a)]; }
  add(T, facet(lathe([[0, 0], [R0, 0], [R0, 0], [R, yj], [R, yj], [R, yt], [R, yt], [0, yt]], 10, 1, PI / 10)), M.white);
  add(T, facet(new THREE.CylinderGeometry(R - 0.005, R - 0.005, 0.006, 10, 1, false, PI / 10)), M.dark, 0, yt + 0.001, 0);
  add(T, facet(lathe([[0, yt + 0.003], [R + 0.004, yt + 0.003], [R + 0.004, yt + 0.003], [R + 0.006, yt + 0.005], [R + 0.006, yt + 0.005], [R + 0.006, yt + 0.013], [R + 0.006, yt + 0.013], [R + 0.004, yt + 0.015], [R + 0.004, yt + 0.015], [0, yt + 0.015]], 10, 1, PI / 10)), M.white);
  for (i = 0; i < 10; i++) {
    strut(T, M.dark, tv(i, R, yj), tv(i, R, yt), 0.003); strut(T, M.dark, tv(i, R0, 0), tv(i, R, yj), 0.003);
    strut(T, M.dark, tv(i, R, yj), tv(i + 1, R, yj), 0.003);
    var a = i * PI / 5, nrm = new THREE.Vector3(Math.sin(a), 0, Math.cos(a) / ZS).normalize(), ap = R * Math.cos(PI / 10) + 0.0005;
    [yj + 0.018, yt - 0.018].forEach(function (y) { screw(T, ap * Math.sin(a), y, ZS * ap * Math.cos(a)).quaternion.setFromUnitVectors(Y, nrm); });
    screw(T, 0.165 * Math.sin(a), yt + 0.0158, ZS * 0.165 * Math.cos(a));
  }
  var zf = ZS * R * Math.cos(PI / 10);                                                  // chest badge (blank, logo goes here)
  add(T, disc(0.046, 0.008, 0.002, 40), M.dark, 0, 0.315, zf + 0.002, PI / 2);
  add(T, new THREE.CircleGeometry(0.036, 40), M.face, 0, 0.315, zf + 0.0063);
  add(T, new THREE.RingGeometry(0.036, 0.0405, 40), M.accentRing, 0, 0.315, zf + 0.0065).castShadow = false;

  // ---------- arm (built as the left arm; the right one is mirrored with scale.x = -1) ----------
  var pod = [[0.076, 0.1], [0.076, 0.2]], jawF, jawM;
  for (i = 1; i <= 6; i++) pod.push([0.058 + 0.018 * Math.cos(i * PI / 12), 0.2 + 0.048 * Math.sin(i * PI / 12)]);
  pod.push([0, 0.248]); pod = lathe(pod, 40).rotateZ(-PI / 2);
  jawF = poly([[0.005, -0.09], [0.04, -0.09], [0.04, -0.132], [0.021, -0.2], [0.013, -0.208], [0.005, -0.208]], 0.036, 0.003);
  jawM = poly([[-0.018, -0.032], [0.0165, -0.032], [0.0175, -0.078], [0.012, -0.083], [0.004, -0.083], [-0.018, -0.05]], 0.036, 0.003);
  function arm(key, sx) {
    var A = grp(root, 0, 1.01, 0), j = J[key], n; A.scale.x = sx;
    add(A, pod, M.shell);                                                               // shoulder motor pod on the torso side
    add(A, disc(0.0775, 0.004, 0.001, 40), M.dark, 0.2, 0, 0, 0, 0, PI / 2);
    var sp = j.shoulderPitch = grp(A, 0.26, 0, 0);
    add(sp, disc(0.064, 0.012, 0.003, 40), M.accent, -0.006, 0, 0, 0, 0, PI / 2);       // anodised shoulder cap
    for (n = 0; n < 6; n++) screw(sp, 0.0005, 0.054 * Math.cos(n * PI / 3 + PI / 6), 0.054 * Math.sin(n * PI / 3 + PI / 6), 'x');
    add(sp, rbox(0.075, 0.08, 0.078, 0.028, 0.006, 8), M.white, 0.042, 0, 0);           // shoulder block (roll servo inside)
    add(sp, disc(0.03, 0.082, 0.003), M.servo, 0.042, 0, 0, PI / 2);
    var sr = j.shoulderRoll = grp(sp, 0.042, 0, 0);
    clev(sr, 'z', 0.046, M.accent);
    add(sr, rbox(0.064, 0.09, 0.08, 0.014, 0.007, 5), M.white, 0, -0.095, 0);           // upper arm link
    add(sr, rbox(0.036, 0.05, 0.003, 0.008, 0.001), M.servo, 0, -0.093, 0.0397);
    screw(sr, 0.022, -0.128, 0.0405, 'z'); screw(sr, -0.022, -0.128, 0.0405, 'z');
    servo(sr, 0, -0.17, 0, 0, PI / 2, 0);                                               // elbow servo
    var el = j.elbow = grp(sr, 0, -0.17, 0);
    clev(el, 'x', 0.032, M.dark);
    add(el, rbox(0.076, 0.08, 0.058, 0.014, 0.007, 5), M.white, 0, -0.088, 0);          // forearm link
    add(el, rbox(0.04, 0.044, 0.003, 0.008, 0.001), M.servo, 0, -0.086, 0.0287);
    screw(el, 0.027, -0.118, 0.0295, 'z'); screw(el, -0.027, -0.118, 0.0295, 'z');
    servo(el, 0, -0.16, 0, 0, PI / 2, 0);                                               // wrist servo
    var wr = j.wrist = grp(el, 0, -0.16, 0);
    clev(wr, 'x', 0.032, M.dark);
    add(wr, rbox(0.084, 0.05, 0.062, 0.012, 0.006, 5), M.white, 0, -0.07, 0);           // palm block
    add(wr, rbox(0.05, 0.004, 0.03, 0.002, 0.001), M.accent, 0, -0.07, 0.03, PI / 2);
    servo(wr, -0.02, -0.125, 0);                                                        // gripper servo
    add(wr, jawF, M.white);                                                             // fixed long jaw
    add(wr, rbox(0.002, 0.085, 0.024, 0.0008, 0.0005), M.servo, 0.0022, -0.158, 0);     // grip pad
    var jw = j.jaw = grp(wr, -0.02, -0.125, 0);
    for (n = -1; n <= 1; n += 2) {
      add(jw, rbox(0.036, 0.06, 0.008, 0.018, 0.002), M.white, 0, -0.012, n * 0.031);
      add(jw, disc(0.011, 0.003, 0.001, 16), M.dark, 0, 0, n * 0.036, PI / 2); screw(jw, 0, 0, n * 0.038, 'z');
    }
    add(jw, rbox(0.036, 0.014, 0.07, 0.004), M.white, 0, -0.035, 0);
    add(jw, jawM, M.white);                                                             // moving jaw
  }
  arm('L', 1); arm('R', -1);

  // ---------- low-profile neck: base plate, pan turntable, tilt yoke with side servo ----------
  add(root, plate(0.2, 0.12, 0.006, 0.01), M.dark, 0, 1.118, 0);
  add(root, disc(0.058, 0.004, 0.001, 36), M.steel, 0, 1.122, 0);
  Q4.forEach(function (q) { screw(root, q[0] * 0.088, 1.1215, q[1] * 0.048); });
  var hp = J.headPan = grp(root, 0, 1.121, 0);
  add(hp, disc(0.052, 0.012, 0.003, 36), M.dark, 0, 0.007, 0);
  add(hp, rbox(0.2, 0.008, 0.064, 0.004), M.dark, 0, 0.016, 0);
  for (i = -1; i <= 1; i += 2) {
    add(hp, rbox(0.05, 0.052, 0.008, 0.02, 0.002), M.dark, i * 0.096, 0.036, 0, 0, PI / 2);
    add(hp, disc(0.012, 0.003, 0.001, 16), M.steel, i * 0.101, 0.04, 0, 0, 0, PI / 2); screw(hp, i * 0.103, 0.04, 0, 'x');
    screw(hp, i * 0.075, 0.0205, 0.02); screw(hp, i * 0.075, 0.0205, -0.02);
  }
  add(hp, rbox(0.034, 0.032, 0.05, 0.005), M.servo, 0.119, 0.038, -0.004);              // tilt servo
  var ht = J.headTilt = grp(hp, 0, 0.04, 0);
  add(ht, rbox(0.184, 0.024, 0.044, 0.008), M.dark);
  add(ht, disc(0.055, 0.02, 0.004, 36), M.dark, 0, 0.008, 0.012);

  // ---------- head: long white egg shell, glossy face disc with light ring, RealSense D435, status line ----------
  var H = grp(ht, 0, 0.157, 0.03), HR = 0.155, pts = [], seam = [];
  for (i = 0; i <= 30; i++) { var t = i / 30 * 0.62 * PI; pts.push([HR * Math.pow(Math.sin(t), 0.85), -(t < PI / 2 ? 0.2 : 0.115) * Math.cos(t)]); }
  pts.push([0.1445, 0.05], [0.141, 0.0545], [0.137, 0.054], [0.1355, 0.046]);
  for (i = 1; i < 32; i++) seam.push([pts[i][0] + 0.0006, pts[i][1]]);
  add(H, lathe(pts, 64, 1).rotateX(PI / 2), M.shell);
  add(H, lathe(seam, 1, 1, PI - 0.01, 0.02).rotateX(PI / 2), M.dark);                    // shell split line over the crown
  var glass = []; for (i = 0; i <= 8; i++) glass.push([0.136 * i / 8, 0.053 - 0.007 * i * i / 64]);
  add(H, lathe(glass, 64, 1).rotateX(PI / 2), M.face);                               // slightly domed glass
  add(H, new THREE.RingGeometry(0.1285, 0.1325, 64), M.accentGlow, 0, 0, 0.0474).castShadow = false; // face light ring
  for (i = -1; i <= 1; i += 2) { add(H, rbox(0.003, 0.016, 0.007), M.servo, i * 0.1542, -0.014, -0.004); add(H, rbox(0.003, 0.016, 0.007), M.servo, i * 0.1538, -0.014, -0.022); }
  var cam = grp(H, 0, 0.078, 0.0555);                                                   // D435: 90 x 25 x 25 mm
  add(cam, rbox(0.09, 0.025, 0.025, 0.0124, 0.002, 10), M.cam);
  add(cam, rbox(0.08, 0.017, 0.0015, 0.0084, 0.0004, 10), M.face, 0, 0, 0.0125);
  [[-0.03, 0.0046], [-0.011, 0.003], [0.017, 0.0046], [0.031, 0.0038]].forEach(function (q) { // IR imager, IR projector, IR imager, RGB
    add(cam, disc(q[1] + 0.0012, 0.001, 0.0003, 20), M.cam, q[0], 0, 0.0133, PI / 2);
    add(cam, disc(q[1], 0.0012, 0.0004, 20), M.lens, q[0], 0, 0.0138, PI / 2);
  });
  var status = add(H, rbox(0.15, 0.0044, 0.002, 0.0021, 0.0005), M.green, 0, 0.008, 0.0535);
  status.name = 'status'; status.castShadow = false;

  function setPose(p) {
    if (!p) return;
    if (p.headPan != null) J.headPan.rotation.y = p.headPan;
    if (p.headTilt != null) J.headTilt.rotation.x = -p.headTilt;
    ['L', 'R'].forEach(function (s) {
      var a = p[s], j = J[s]; if (!a) return;
      if (a.pitch != null) j.shoulderPitch.rotation.x = -a.pitch;
      if (a.roll != null) j.shoulderRoll.rotation.z = a.roll;
      if (a.elbow != null) j.elbow.rotation.x = -a.elbow;
      if (a.wrist != null) j.wrist.rotation.x = -a.wrist;
      if (a.jaw != null) j.jaw.rotation.z = -a.jaw;
    });
  }
  return { group: root, joints: J, setPose: setPose, status: status, materials: M };
}
window.GenesisRKP = { build: build };
})();
