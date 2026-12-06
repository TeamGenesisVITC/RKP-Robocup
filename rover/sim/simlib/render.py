"""Annotated camera POV renderer and the sim dashboard page."""

from __future__ import annotations

import math

import cv2
import numpy as np

from .geometry import CAM_HEIGHT, CX, CY, FOCAL, IMG_H, IMG_W, TAU, clamp, wrap

# ---------------------------------------------------------------------------
# Camera POV
# ---------------------------------------------------------------------------
_COLORS = {
    "wall": (105, 105, 112),
    "hanging_panel": (40, 150, 220),
    "low_crate": (60, 120, 180),
    "crate_offpath": (60, 120, 180),
    "pillar": (120, 140, 160),
    "pillar_offpath": (120, 140, 160),
}


def _proj(world, x, y, z):
    rx, ry, th = world.rover.x, world.rover.y, world.rover.theta
    dx, dy = x - rx, y - ry
    rng = math.hypot(dx, dy)
    if rng < 1e-6:
        return None
    bearing = wrap(math.atan2(dy, dx) - th)
    depth = rng * math.cos(bearing)
    if depth <= 0.08:
        return None
    u = CX - FOCAL * math.tan(bearing)
    v = CY + FOCAL * (CAM_HEIGHT - z) / depth
    if not (-2000 < u < 2600 and -2000 < v < 2600):
        return None
    return u, v


def _box_points(world, ob, h, z0=0.0):
    if hasattr(ob, "w"):
        corners = [(ob.x1, ob.y1), (ob.x2, ob.y1), (ob.x2, ob.y2), (ob.x1, ob.y2)]
    else:
        corners = [(ob.cx + ob.r * math.cos(a), ob.cy + ob.r * math.sin(a))
                   for a in (0, math.pi * 0.5, math.pi, math.pi * 1.5)]
    pts = []
    for x, y in corners:
        for z in (z0, h):
            p = _proj(world, x, y, z)
            if p is None:
                return None
            pts.append(p)
    return np.array(pts, dtype=np.int32)


def render_pov(world, camera, status, ctrl, lidar_front, title):
    img = np.zeros((IMG_H, IMG_W, 3), dtype=np.uint8)
    cyi = IMG_H // 2
    # simple room backdrop
    img[:cyi] = (48, 42, 38)
    img[cyi:] = (38, 38, 40)
    for v in range(cyi, IMG_H, 18):
        shade = int(38 + (v - cyi) * 0.16)
        cv2.line(img, (0, v), (IMG_W, v), (shade, shade, shade + 3), 1)
    cv2.line(img, (0, cyi), (IMG_W, cyi), (78, 78, 82), 1)

    with camera.lock:
        target_pid = None
        tr = next((t for t in camera.tracks
                   if t.tid == camera.target.track_id), None)
        if tr is not None and camera.target.state == "acquired":
            target_pid = tr.pid
        visible = list(camera.last_visible_pids)

    # obstacles / walls, far to near
    items = []
    rx, ry = world.rover.x, world.rover.y
    for ob in world.walls + world.active_obstacles(world.t):
        items.append((math.hypot(ob.cx - rx, ob.cy - ry), ob))
    items.sort(key=lambda it: it[0], reverse=True)
    for _d, ob in items:
        if hasattr(ob, "w"):
            h = getattr(ob, "height", 2.0 if ob in world.walls else 1.0)
            z0 = getattr(ob, "z0", 0.0)
        else:
            h = getattr(ob, "height", 1.2)
            z0 = getattr(ob, "z0", 0.0)
        pts = _box_points(world, ob, h, z0)
        if pts is None:
            continue
        color = _COLORS.get(ob.name, (110, 110, 120) if ob in world.walls else (90, 130, 170))
        cv2.fillConvexPoly(img, cv2.convexHull(pts), color)
        cv2.polylines(img, [pts], True, (25, 25, 28), 1, cv2.LINE_AA)

    # people (only those the camera can actually see)
    for p in world.persons:
        if p.pid not in visible:
            continue
        prj = world.project(p)
        if prj is None:
            continue
        x1, y1, x2, y2 = [int(round(v)) for v in prj["bbox"]]
        is_target = (target_pid is not None and p.pid == target_pid)
        color = (30, 165, 255) if is_target else (120, 200, 120)
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)
        label = f"{'TARGET' if is_target else 'person'} {p.pid}  {prj['range']:.2f}m"
        cv2.putText(img, label, (x1, max(14, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)

    # HUD
    overlay = img.copy()
    cv2.rectangle(overlay, (6, 6), (330, 108), (10, 10, 12), -1)
    cv2.addWeighted(overlay, 0.62, img, 0.38, 0, img)
    snap = status["target"]
    lines = [
        f"{title}  t={world.t:5.1f}s",
        f"target {snap['state']}  id={snap['track_id']}  d={snap['distance_m']}m",
        f"ratio={status.get('sim_ratio')}  dets={len(status['detections'])}",
        f"fps={status['pipeline']['fps']:.1f}  cmd L/R={ctrl.get('l', 0)}/{ctrl.get('r', 0)}",
        f"state={ctrl.get('state', '--')}  lidar_front={lidar_front}",
    ]
    for i, line in enumerate(lines):
        cv2.putText(img, line, (10, 24 + i * 17),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.40, (220, 235, 245), 1, cv2.LINE_AA)
    cv2.line(img, (int(CX) - 8, cyi), (int(CX) + 8, cyi), (90, 200, 255), 1)
    cv2.line(img, (int(CX), cyi - 8), (int(CX), cyi + 8), (90, 200, 255), 1)
    return img


def encode_jpeg(img, quality: int = 80) -> bytes:
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        return b""
    return buf.tobytes()


# ---------------------------------------------------------------------------
# Dashboard
# ---------------------------------------------------------------------------
DASHBOARD_HTML = r"""<!doctype html>
<html><head><meta charset="utf-8"><title>RKP sensor sim</title>
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>
:root{color-scheme:dark}
*{box-sizing:border-box}
body{margin:0;background:#0c0e12;color:#dbe3ec;font:13px/1.45 ui-monospace,Consolas,monospace}
header{display:flex;gap:14px;align-items:baseline;padding:10px 16px;border-bottom:1px solid #222a36;flex-wrap:wrap}
h1{font-size:15px;margin:0;font-weight:650;letter-spacing:.3px}
.chip{background:#141a23;border:1px solid #243040;border-radius:999px;padding:2px 9px;font-size:11px;color:#9fb0c4}
.chip b{color:#e8f0f8;font-weight:600}
.ok{color:#5ee2a0}.bad{color:#ff7b72}.warn{color:#ffc857}
main{display:grid;grid-template-columns:minmax(0,1fr) 330px;gap:12px;padding:12px 16px}
@media(max-width:1100px){main{grid-template-columns:1fr}}
canvas{width:100%;height:auto;background:#0f1319;border:1px solid #222a36;border-radius:10px}
.panel{background:#121720;border:1px solid #222a36;border-radius:10px;padding:10px 12px;margin-bottom:10px}
.panel h2{font-size:11px;text-transform:uppercase;letter-spacing:.12em;color:#7c8ea4;margin:0 0 7px}
table{width:100%;border-collapse:collapse}
td{padding:2px 0;vertical-align:top;color:#a8b8ca}
td:last-child{text-align:right;color:#e6eef7;font-variant-numeric:tabular-nums}
#cam{width:100%;border-radius:8px;border:1px solid #222a36;background:#000}
.legend{display:flex;flex-wrap:wrap;gap:8px;font-size:11px;color:#8fa2b8;margin-top:6px}
.legend i{display:inline-block;width:9px;height:9px;border-radius:2px;margin-right:4px;vertical-align:middle}
</style></head><body>
<header>
  <h1>RKP sensor sim</h1>
  <span class="chip">scenario <b id="scenario">--</b></span>
  <span class="chip">t <b id="clock">0.0</b>s</span>
  <span class="chip">controller <b id="ctl">--</b></span>
  <span class="chip">camera <b id="camrate">--</b> fps</span>
  <span class="chip">lidar <b id="lidrate">--</b> Hz</span>
  <span class="chip">loop <b id="poll">--</b> Hz</span>
</header>
<main>
  <div>
    <canvas id="map" width="900" height="650"></canvas>
    <div class="legend">
      <span><i style="background:#ff8a3d"></i>target (GT)</span>
      <span><i style="background:#7fb2ff"></i>distractor (GT)</span>
      <span><i style="background:#8ee6b0"></i>rover</span>
      <span><i style="background:#ffd166"></i>lidar</span>
      <span><i style="background:#ff5d5d"></i>front stop</span>
      <span><i style="background:#53d8ff"></i>camera estimate / fused</span>
      <span><i style="background:#5b6675"></i>obstacle / wall</span>
    </div>
  </div>
  <div>
    <div class="panel"><h2>Camera POV (annotated)</h2>
      <img id="cam" alt="camera frame">
      <div class="legend"><span id="cammsg">waiting for frame...</span></div>
    </div>
    <div class="panel"><h2>Scenario metrics</h2><table id="metrics"></table></div>
    <div class="panel"><h2>Control</h2><table id="control"></table></div>
    <div class="panel"><h2>Sensors</h2><table id="sensors"></table></div>
  </div>
</main>
<script>
const $=id=>document.getElementById(id);
const map=$('map'), ctx=map.getContext('2d');
const W=900,H=650, X0=-4, X1=10, Y0=-5, Y1=5, M=18;
const SX=(W-2*M)/(X1-X0), SY=(H-2*M)/(Y1-Y0);
const px=x=>M+(x-X0)*SX, py=y=>H-M-(y-Y0)*SY;
let state=null, lastImg=0, frames=0;
const fmt=(v,d=2)=>v==null?'--':(+v).toFixed(d);
function row(t,v,cls=''){return `<tr><td>${t}</td><td class="${cls}">${v}</td></tr>`}
function drawGrid(){
  ctx.fillStyle='#0f1319'; ctx.fillRect(0,0,W,H);
  ctx.strokeStyle='#1a2230'; ctx.lineWidth=1;
  for(let x=Math.ceil(X0);x<=X1;x++){ctx.beginPath();ctx.moveTo(px(x),py(Y0));ctx.lineTo(px(x),py(Y1));ctx.stroke();}
  for(let y=Math.ceil(Y0);y<=Y1;y++){ctx.beginPath();ctx.moveTo(px(X0),py(y));ctx.lineTo(px(X1),py(y));ctx.stroke();}
  ctx.fillStyle='#4d5c6e'; ctx.font='10px ui-monospace';
  ctx.fillText('1 m grid', px(X0)+4, py(Y1)+12);
}
function box(o,color,fill){
  let x=o.cx-o.w/2, y=o.cy-o.h/2;
  ctx.fillStyle=fill; ctx.strokeStyle=color;
  ctx.fillRect(px(x),py(y+o.h),o.w*SX,o.h*SY);
  ctx.strokeRect(px(x),py(y+o.h),o.w*SX,o.h*SY);
}
function circle(o,color,fill){
  ctx.beginPath();ctx.arc(px(o.cx),py(o.cy),Math.max(2,o.r*SX),0,Math.PI*2);
  ctx.fillStyle=fill;ctx.fill();ctx.strokeStyle=color;ctx.stroke();
}
function draw(s){
  drawGrid();
  const g=s.gt||{};
  (g.walls||[]).forEach(w=>box(w,'#2c3545','#1b222d'));
  (g.obstacles||[]).forEach(o=>{
    if(o.kind==='rect') box(o, o.blocks_camera?'#6d5a44':'#46505e', o.active?'#2b2f36':'#1a1e25');
    else circle(o, '#46505e', o.active?'#2b2f36':'#1a1e25');
    if(o.active){ctx.fillStyle='#8b9aad';ctx.font='10px ui-monospace';ctx.fillText(o.name,px(o.cx)-10,py(o.cy)-6);}
  });
  const r=g.rover||{x:0,y:0,theta:0};
  // camera FOV
  ctx.save();ctx.globalAlpha=.18;ctx.fillStyle='#53d8ff';
  const hf=34.7*Math.PI/180, L=6.5;
  ctx.beginPath();ctx.moveTo(px(r.x),py(r.y));
  ctx.lineTo(px(r.x+L*Math.cos(r.theta-hf)),py(r.y+L*Math.sin(r.theta-hf)));
  ctx.lineTo(px(r.x+L*Math.cos(r.theta+hf)),py(r.y+L*Math.sin(r.theta+hf)));
  ctx.closePath();ctx.fill();ctx.restore();
  // lidar rays
  const scan=s.lidar||{};
  const rr=scan.ranges||[], amin=scan.angle_min??-Math.PI, inc=scan.angle_increment??(Math.PI*2/360);
  ctx.strokeStyle='rgba(255,209,102,.28)';ctx.lineWidth=1;
  ctx.beginPath();
  for(let i=0;i<rr.length;i+=2){
    const d=rr[i]; if(!(d>0))continue;
    const a=r.theta+amin+i*inc;
    ctx.moveTo(px(r.x),py(r.y));ctx.lineTo(px(r.x+d*Math.cos(a)),py(r.y+d*Math.sin(a)));
  }
  ctx.stroke();
  // front sector
  const front=s.control&&s.control.front;
  ctx.save();ctx.globalAlpha=.22;
  ctx.fillStyle=(front!=null&&front<0.6)?'#ff5d5d':'#8ee6b0';
  const sec=Math.PI/6, rad=Math.min(2.2, front==null?2.2:Math.max(front,0.4));
  ctx.beginPath();ctx.moveTo(px(r.x),py(r.y));
  ctx.arc(px(r.x),py(r.y),rad*SX,r.theta-sec, r.theta+sec);
  ctx.closePath();ctx.fill();ctx.restore();
  // gt people
  (g.people||[]).forEach(p=>{
    ctx.beginPath();ctx.arc(px(p.x),py(p.y),p.role==='target'?9:7,0,Math.PI*2);
    ctx.fillStyle=p.role==='target'?'#ff8a3d':'#7fb2ff';ctx.fill();
    ctx.strokeStyle='#0b0d10';ctx.stroke();
    ctx.fillStyle='#c9d6e5';ctx.font='11px ui-monospace';
    ctx.fillText(p.role==='target'?'T':('P'+p.pid),px(p.x)+10,py(p.y)-8);
  });
  // trails
  (s.trails||[]).forEach(tr=>{
    if(!tr.points||tr.points.length<2)return;
    ctx.strokeStyle=tr.color;ctx.globalAlpha=.5;ctx.lineWidth=1.5;ctx.beginPath();
    tr.points.forEach((q,i)=>i?ctx.lineTo(px(q[0]),py(q[1])):ctx.moveTo(px(q[0]),py(q[1])));
    ctx.stroke();ctx.globalAlpha=1;
  });
  // estimates
  const est=s.estimates||{};
  if(est.camera){ctx.strokeStyle='#53d8ff';ctx.fillStyle='#53d8ff';ctx.beginPath();
    ctx.arc(px(est.camera.x),py(est.camera.y),5,0,Math.PI*2);ctx.stroke();
    ctx.fillText('vision',px(est.camera.x)+7,py(est.camera.y)+13);}
  if(est.fused){ctx.strokeStyle='#53d8ff';ctx.lineWidth=2;ctx.beginPath();
    const fx=px(est.fused.x),fy=py(est.fused.y);
    ctx.moveTo(fx,fy-8);ctx.lineTo(fx+8,fy);ctx.lineTo(fx,fy+8);ctx.lineTo(fx-8,fy);ctx.closePath();ctx.stroke();
    ctx.fillStyle='#53d8ff';ctx.fillText('fused',fx+10,fy-9);}
  // rover triangle
  ctx.save();ctx.translate(px(r.x),py(r.y));ctx.rotate(-r.theta);
  ctx.beginPath();ctx.moveTo(15,0);ctx.lineTo(-9,9);ctx.lineTo(-9,-9);ctx.closePath();
  ctx.fillStyle='#8ee6b0';ctx.fill();ctx.strokeStyle='#0b0d10';ctx.stroke();
  ctx.restore();
  ctx.fillStyle='#8ee6b0';ctx.font='11px ui-monospace';
  ctx.fillText(`rover (${fmt(r.x,2)}, ${fmt(r.y,2)})`,px(r.x)+12,py(r.y)+18);
  if(!s.control||!s.control.online){
    ctx.fillStyle='rgba(255,123,114,.12)';ctx.fillRect(0,0,W,H);
    ctx.fillStyle='#ff9b93';ctx.font='bold 20px ui-monospace';
    ctx.fillText('CONTROLLER OFFLINE — ground truth only', W/2-230, 40);
  }
}
function metrics(s){
  const m=s.metrics||{};
  $('scenario').textContent=s.scenario||'--';
  $('clock').textContent=fmt(s.t,1);
  $('metrics').innerHTML=
    row('target state',(s.camera||{}).state||'--')+
    row('target id',(s.camera||{}).track_id??'--')+
    row('distance now',fmt(m.distance_now)+' m')+
    row('distance error',fmt(m.error_now)+' m')+
    row('in band',fmt(m.in_band_frac*100,0)+' %')+
    row('strict band',fmt(m.strict_band_frac*100,0)+' %')+
    row('min / max dist',fmt(m.min_distance)+' / '+fmt(m.max_distance)+' m')+
    row('collisions',m.collisions??'--')+
    row('target swaps',m.swaps??'--')+
    row('ID losses',m.id_losses??'--')+
    row('reacq events',m.reacquire_events??'--')+
    row('TTR',m.ttr_last==null?'--':fmt(m.ttr_last)+' s')+
    row('cmd flips',m.command_flips??'--')+
    row('lidar front min',m.lidar_front_min==null?'--':fmt(m.lidar_front_min)+' m')+
    row('path length',fmt(m.path_length,1)+' m');
  const c=s.control||{};
  $('control').innerHTML=
    row('online',c.online?'yes':'no',c.online?'ok':'bad')+
    row('policy state',c.state||'--')+
    row('command L / R',(c.l??'--')+' / '+(c.r??'--'))+
    row('v (m/s)',fmt(c.v)+'  w '+fmt(c.w))+
    row('front clearance',fmt(c.front)+' m')+
    row('loop rate',fmt(c.poll_hz,1)+' Hz')+
    row('policy latency',fmt(c.latency_ms,1)+' ms')+
    row('last error',c.error||'none');
  const sn=s.sensors||{};
  $('camrate').textContent=fmt(sn.camera_fps,1);
  $('lidrate').textContent=fmt(sn.lidar_hz,1);
  $('poll').textContent=fmt(sn.controller_hz,1);
  $('cammsg').textContent=`frames ${sn.camera_frames??'--'} · status ${fmt(sn.status_latency_ms,1)} ms · ${sn.policy_connected?'controller link ok':'no controller'}`;
  $('sensors').innerHTML=
    row('camera fps',fmt(sn.camera_fps,1))+
    row('camera frames',sn.camera_frames??'--')+
    row('status latency',fmt(sn.status_latency_ms,1)+' ms')+
    row('lidar scans',sn.lidar_seq??'--')+
    row('lidar rate',fmt(sn.lidar_hz,1)+' Hz')+
    row('sim RSS',fmt(sn.rss_mb,0)+' MB')+
    row('sim peak RSS',fmt(sn.peak_rss_mb,0)+' MB');
  $('ctl').textContent=(s.control&&s.control.online)?'online':'offline';
  $('ctl').className=(s.control&&s.control.online)?'ok':'bad';
}
async function tick(){
  try{
    const res=await fetch('/api/simstate',{cache:'no-store'});
    state=await res.json();
    if(state.ok){draw(state);metrics(state);}
  }catch(e){}
  const now=performance.now();
  if(now-lastImg>450){
    lastImg=now;
    const im=$('cam');
    im.src='/camera.jpg?t='+Math.round(now);
  }
  setTimeout(tick,120);
}
tick();
</script></body></html>
"""
