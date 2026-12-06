// ===========================================================================
// RKP Head — phone remote for a 2-axis head on an ESP32-S3
//
//   * the ESP32-S3 makes its own Wi-Fi AP:  RKP-Head / rkphead123
//   * phone: connect to that AP, open  http://192.168.4.1/
//   * drag the joystick, tap Centre, or type absolute angles (steppers)
//   * dead-man: jog stops if the page goes quiet for 700 ms
//
// BEFORE FLASHING — three things to match your hardware:
//   1. HEAD_DRIVE_MODE: 1 = stepper (STEP/DIR driver), 2 = DC (H-bridge).
//   2. Pins below (defaults are safe, free GPIOs on an ESP32-S3 DevKitC-1).
//   3. Steps/degree, gear ratio, soft limits, max speed.
//
// Drivers are wired with the SAME three pins per axis in both modes:
//   stepper : STEP  DIR   EN(active-low)
//   DC      : PWM   IN1   IN2
// so you can switch modes without rewiring (see README for boards).
// ===========================================================================
#include <WiFi.h>
#include <WebServer.h>
#include <ESPmDNS.h>
#include <math.h>

#define DRIVE_STEPPER 1
#define DRIVE_DC      2

// ----------------------------- pick one ------------------------------------
#define HEAD_DRIVE_MODE DRIVE_STEPPER   // <-- DRIVE_DC for H-bridge motors
// ---------------------------------------------------------------------------

// ----------------------------- Wi-Fi ---------------------------------------
const char *AP_SSID = "RKP-Head";
const char *AP_PASS = "rkphead123";     // >= 8 chars, change it
const char *STA_SSID = "";              // optional: also join a router
const char *STA_PASS = "";
const char *MDNS_NAME = "rkp-head";     // http://rkp-head.local/
constexpr uint16_t WEB_PORT = 80;

// ----------------------------- pins (ESP32-S3) -----------------------------
// Pan
constexpr uint8_t PAN_STEP = 4;         // stepper STEP  / DC PWM
constexpr uint8_t PAN_DIR  = 5;         // stepper DIR   / DC IN1
constexpr uint8_t PAN_EN   = 6;         // stepper EN    / DC IN2
// Tilt
constexpr uint8_t TILT_STEP = 7;        // stepper STEP  / DC PWM
constexpr uint8_t TILT_DIR  = 15;       // stepper DIR   / DC IN1
constexpr uint8_t TILT_EN   = 16;       // stepper EN    / DC IN2

// ----------------------------- stepper setup -------------------------------
// Change these for your motors/gearing. 1.8 deg NEMA17 = 200 full steps/rev.
constexpr float PAN_STEPS_PER_REV  = 200.0f;
constexpr float PAN_MICROSTEPS     = 16.0f;
constexpr float PAN_GEAR_RATIO     = 1.0f;
constexpr float TILT_STEPS_PER_REV = 200.0f;
constexpr float TILT_MICROSTEPS    = 16.0f;
constexpr float TILT_GEAR_RATIO    = 1.0f;

constexpr float PAN_STEPS_PER_DEG  = PAN_STEPS_PER_REV * PAN_MICROSTEPS * PAN_GEAR_RATIO / 360.0f;
constexpr float TILT_STEPS_PER_DEG = TILT_STEPS_PER_REV * TILT_MICROSTEPS * TILT_GEAR_RATIO / 360.0f;

constexpr float PAN_MIN_DEG  = -90.0f,  PAN_MAX_DEG  = 90.0f;
constexpr float TILT_MIN_DEG = -45.0f,  TILT_MAX_DEG = 45.0f;
constexpr float PAN_MAX_DEG_S  = 90.0f, PAN_ACCEL_DEG_S2  = 360.0f;
constexpr float TILT_MAX_DEG_S = 60.0f, TILT_ACCEL_DEG_S2 = 240.0f;

// ----------------------------- DC setup ------------------------------------
constexpr int PWM_FREQ = 20000;
constexpr int PWM_BITS = 8;
constexpr float DC_MAX_DUTY = 255.0f;
constexpr float DC_ACCEL_DUTY_S = 900.0f;

// ----------------------------- safety --------------------------------------
constexpr unsigned long JOG_TIMEOUT_MS = 700;

constexpr int AXIS_COUNT = 2;
WebServer server(WEB_PORT);

// ----------------------------- PWM compatibility ---------------------------
// ESP32 Arduino core 3.x uses pin-based LEDC; 2.x used channels.
#if defined(ESP_ARDUINO_VERSION_MAJOR) && ESP_ARDUINO_VERSION_MAJOR >= 3
static inline bool pwmAttach(uint8_t pin) { return ledcAttach(pin, PWM_FREQ, PWM_BITS); }
static inline void pwmWrite(uint8_t pin, int duty) { ledcWrite(pin, duty); }
#else
static inline int pwmChannel(uint8_t pin) { return pin % 16; }
static inline bool pwmAttach(uint8_t pin) {
  int ch = pwmChannel(pin);
  ledcSetup(ch, PWM_FREQ, PWM_BITS);
  ledcAttachPin(pin, ch);
  return true;
}
static inline void pwmWrite(uint8_t pin, int duty) { ledcWrite(pwmChannel(pin), duty); }
#endif
unsigned long lastJogMs = 0;
unsigned long lastServiceUs = 0;

// ===========================================================================
// Motion state
// ===========================================================================
#if HEAD_DRIVE_MODE == DRIVE_STEPPER

struct AxisCfg {
  const char *name;
  uint8_t stepPin, dirPin, enPin;
  float stepsPerDeg;
  float minDeg, maxDeg;
  float maxDegPerSec, accelDegPerSec2;
};

const AxisCfg CFG[AXIS_COUNT] = {
  {"pan",  PAN_STEP,  PAN_DIR,  PAN_EN,  PAN_STEPS_PER_DEG,
   PAN_MIN_DEG,  PAN_MAX_DEG,  PAN_MAX_DEG_S,  PAN_ACCEL_DEG_S2},
  {"tilt", TILT_STEP, TILT_DIR, TILT_EN, TILT_STEPS_PER_DEG,
   TILT_MIN_DEG, TILT_MAX_DEG, TILT_MAX_DEG_S, TILT_ACCEL_DEG_S2},
};

struct AxisRun {
  long pos = 0, target = 0;       // steps
  float vel = 0;                  // steps/s, signed
  int8_t jogDir = 0;              // -1 / 0 / +1
  float jogScale = 1.0f;          // 0..1 from the joystick
  bool dirLevel = false;
  unsigned long lastStepUs = 0;
};

AxisRun RUN[AXIS_COUNT];

float degOf(int i) { return RUN[i].pos / CFG[i].stepsPerDeg; }

void setupAxes() {
  for (int i = 0; i < AXIS_COUNT; i++) {
    pinMode(CFG[i].stepPin, OUTPUT); digitalWrite(CFG[i].stepPin, LOW);
    pinMode(CFG[i].dirPin, OUTPUT);  digitalWrite(CFG[i].dirPin, LOW);
    pinMode(CFG[i].enPin, OUTPUT);   digitalWrite(CFG[i].enPin, LOW);  // A4988/DRV8825 EN is active-low
  }
}

void setJog(int i, float v) {
  v = constrain(v, -1.0f, 1.0f);
  AxisRun &a = RUN[i];
  if (fabsf(v) < 0.08f) {
    a.jogDir = 0;
    a.jogScale = 0;
    a.target = a.pos;             // manual jog cancel also cancels a move
  } else {
    a.jogDir = v > 0 ? 1 : -1;
    a.jogScale = fabsf(v);
  }
}

void gotoDeg(int i, float deg) {
  deg = constrain(deg, CFG[i].minDeg, CFG[i].maxDeg);
  RUN[i].jogDir = 0;
  RUN[i].target = lroundf(deg * CFG[i].stepsPerDeg);
}

void stopAll() {
  for (int i = 0; i < AXIS_COUNT; i++) {
    RUN[i].jogDir = 0;
    RUN[i].jogScale = 0;
    RUN[i].target = RUN[i].pos;
    RUN[i].vel = 0;
    digitalWrite(CFG[i].stepPin, LOW);
  }
}

void stopJog() {
  for (int i = 0; i < AXIS_COUNT; i++) {
    if (RUN[i].jogDir != 0) {
      RUN[i].jogDir = 0;
      RUN[i].target = RUN[i].pos;   // do not resume a stale target after dead-man
    }
  }
}

void serviceAxis(int i, float dt) {
  const AxisCfg &c = CFG[i];
  AxisRun &a = RUN[i];
  const float maxSpeed = c.maxDegPerSec * c.stepsPerDeg;
  const float accel = c.accelDegPerSec2 * c.stepsPerDeg;

  float want = 0.0f;
  if (a.jogDir != 0) {
    want = a.jogDir * maxSpeed * a.jogScale;
  } else if (a.target != a.pos) {
    long rem = a.target - a.pos;
    float vmax = sqrtf(2.0f * accel * fabsf((float)rem));
    want = (rem > 0 ? 1.0f : -1.0f) * fminf(maxSpeed, fmaxf(vmax, maxSpeed * 0.08f));
  }

  float dv = want - a.vel;
  const float maxdv = accel * dt;
  if (dv > maxdv) dv = maxdv;
  if (dv < -maxdv) dv = -maxdv;
  a.vel += dv;
  if (fabsf(a.vel) < 0.5f) a.vel = 0.0f;

  // Soft limits
  const float deg = a.pos / c.stepsPerDeg;
  if ((a.vel > 0 && deg >= c.maxDeg) || (a.vel < 0 && deg <= c.minDeg)) {
    a.vel = 0.0f;
    a.jogDir = 0;
    if ((a.target > a.pos && deg >= c.maxDeg) ||
        (a.target < a.pos && deg <= c.minDeg)) {
      a.target = a.pos;
    }
  }

  if (fabsf(a.vel) < 1.0f) {
    a.lastStepUs = micros();
    return;
  }

  const unsigned long interval = (unsigned long)(1000000.0f / fabsf(a.vel));
  const unsigned long now = micros();
  if ((unsigned long)(now - a.lastStepUs) < interval) return;

  const bool level = a.vel > 0;
  if (level != a.dirLevel) {
    digitalWrite(c.dirPin, level ? HIGH : LOW);
    a.dirLevel = level;
    delayMicroseconds(4);
  }
  digitalWrite(c.stepPin, HIGH);
  delayMicroseconds(2);
  digitalWrite(c.stepPin, LOW);
  a.pos += level ? 1 : -1;
  a.lastStepUs = now;

  if (a.jogDir == 0) {
    if ((level && a.pos >= a.target) || (!level && a.pos <= a.target)) {
      a.pos = a.target;
      a.vel = 0.0f;
    }
  }
}

void serviceAll(float dt) {
  for (int i = 0; i < AXIS_COUNT; i++) serviceAxis(i, dt);
}

// ===========================================================================
#elif HEAD_DRIVE_MODE == DRIVE_DC

struct AxisCfg {
  const char *name;
  uint8_t pwmPin, in1Pin, in2Pin;
};

const AxisCfg CFG[AXIS_COUNT] = {
  {"pan",  PAN_STEP,  PAN_DIR,  PAN_EN},
  {"tilt", TILT_STEP, TILT_DIR, TILT_EN},
};

struct AxisRun {
  int8_t jogDir = 0;
  float jogScale = 1.0f;
  float duty = 0;                 // -255..+255
};

AxisRun RUN[AXIS_COUNT];

void setupAxes() {
  for (int i = 0; i < AXIS_COUNT; i++) {
    pinMode(CFG[i].in1Pin, OUTPUT); digitalWrite(CFG[i].in1Pin, LOW);
    pinMode(CFG[i].in2Pin, OUTPUT); digitalWrite(CFG[i].in2Pin, LOW);
    if (!pwmAttach(CFG[i].pwmPin)) {
      Serial.printf("PWM attach failed on GPIO %u\n", CFG[i].pwmPin);
    }
    pwmWrite(CFG[i].pwmPin, 0);
  }
}

void setJog(int i, float v) {
  v = constrain(v, -1.0f, 1.0f);
  AxisRun &a = RUN[i];
  if (fabsf(v) < 0.08f) { a.jogDir = 0; a.jogScale = 0; }
  else { a.jogDir = v > 0 ? 1 : -1; a.jogScale = fabsf(v); }
}

void gotoDeg(int, float) {}       // no encoders: absolute moves are meaningless

void stopAll() {
  for (int i = 0; i < AXIS_COUNT; i++) {
    RUN[i].jogDir = 0;
    RUN[i].jogScale = 0;
    RUN[i].duty = 0;
    digitalWrite(CFG[i].in1Pin, LOW);
    digitalWrite(CFG[i].in2Pin, LOW);
    pwmWrite(CFG[i].pwmPin, 0);
  }
}

void stopJog() {
  for (int i = 0; i < AXIS_COUNT; i++) RUN[i].jogDir = 0;
}

void serviceAxis(int i, float dt) {
  const AxisCfg &c = CFG[i];
  AxisRun &a = RUN[i];
  const float want = a.jogDir ? a.jogDir * DC_MAX_DUTY * a.jogScale : 0.0f;
  float d = want - a.duty;
  const float maxd = DC_ACCEL_DUTY_S * dt;
  if (d > maxd) d = maxd;
  if (d < -maxd) d = -maxd;
  a.duty += d;
  if (fabsf(a.duty) < 0.5f) a.duty = 0.0f;

  int pwm = (int)fabsf(a.duty);
  if (a.duty > 0.0f) {
    digitalWrite(c.in1Pin, HIGH); digitalWrite(c.in2Pin, LOW);
  } else if (a.duty < 0.0f) {
    digitalWrite(c.in1Pin, LOW); digitalWrite(c.in2Pin, HIGH);
  } else {
    digitalWrite(c.in1Pin, LOW); digitalWrite(c.in2Pin, LOW);
    pwm = 0;
  }
  pwmWrite(c.pwmPin, pwm);
}

void serviceAll(float dt) {
  for (int i = 0; i < AXIS_COUNT; i++) serviceAxis(i, dt);
}

#else
#error "Set HEAD_DRIVE_MODE to DRIVE_STEPPER or DRIVE_DC"
#endif

// ===========================================================================
// Helpers / HTTP
// ===========================================================================
String ipText() {
  if (WiFi.status() == WL_CONNECTED) return WiFi.localIP().toString();
  return WiFi.softAPIP().toString();
}

String ssidText() {
  if (WiFi.status() == WL_CONNECTED) return String(STA_SSID);
  return String(AP_SSID);
}

const char *modeText() {
#if HEAD_DRIVE_MODE == DRIVE_STEPPER
  return "stepper";
#else
  return "dc";
#endif
}

void handleState() {
  String j = "{";
  j += "\"mode\":\"";
  j += modeText();
  j += "\",\"ip\":\"";
  j += ipText();
  j += "\",\"ssid\":\"";
  j += ssidText();
  j += "\",\"uptime\":";
  j += String(millis() / 1000);
  j += ",\"axes\":[";
  for (int i = 0; i < AXIS_COUNT; i++) {
    if (i) j += ",";
    j += "{\"name\":\"";
    j += CFG[i].name;
    j += "\"";
#if HEAD_DRIVE_MODE == DRIVE_STEPPER
    j += ",\"deg\":";
    j += String(degOf(i), 2);
    j += ",\"target\":";
    j += String(RUN[i].target / CFG[i].stepsPerDeg, 2);
    j += ",\"min\":";
    j += String(CFG[i].minDeg, 1);
    j += ",\"max\":";
    j += String(CFG[i].maxDeg, 1);
    j += ",\"moving\":";
    j += (RUN[i].pos != RUN[i].target || RUN[i].jogDir != 0) ? "true" : "false";
#else
    j += ",\"dutyPct\":";
    j += String(RUN[i].duty / DC_MAX_DUTY * 100.0f, 1);
#endif
    j += "}";
  }
  j += "]}";
  server.send(200, "application/json", j);
}

void handleJog() {
  if (server.hasArg("pan"))  setJog(0, server.arg("pan").toFloat());
  if (server.hasArg("tilt")) setJog(1, server.arg("tilt").toFloat());
  lastJogMs = millis();
  server.send(200, "text/plain", "ok");
}

void handleGoto() {
#if HEAD_DRIVE_MODE == DRIVE_STEPPER
  if (server.hasArg("pan"))  gotoDeg(0, server.arg("pan").toFloat());
  if (server.hasArg("tilt")) gotoDeg(1, server.arg("tilt").toFloat());
  server.send(200, "text/plain", "ok");
#else
  server.send(400, "text/plain", "absolute moves need steppers");
#endif
}

void handleCenter() {
#if HEAD_DRIVE_MODE == DRIVE_STEPPER
  gotoDeg(0, 0.0f);
  gotoDeg(1, 0.0f);
  server.send(200, "text/plain", "ok");
#else
  server.send(400, "text/plain", "centring needs steppers");
#endif
}

void handleStop() {
  stopAll();
  server.send(200, "text/plain", "ok");
}

// ===========================================================================
// Phone UI (embedded; no CDN, works offline)
// ===========================================================================
const char INDEX_HTML[] PROGMEM = R"rawliteral(
<!DOCTYPE html><html lang="en"><head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,maximum-scale=1,user-scalable=no,viewport-fit=cover">
<meta name="theme-color" content="#070b12">
<meta name="mobile-web-app-capable" content="yes">
<meta name="apple-mobile-web-app-capable" content="yes">
<meta name="apple-mobile-web-app-status-bar-style" content="black-translucent">
<title>RKP Head</title>
<style>
:root{--bg:#070b12;--panel:#0f1622;--panel2:#131c2b;--line:#22304a;--txt:#e8eef7;--mut:#7c8aa0;--ac:#35e0c0;--amber:#f5a623;--red:#ff5d6c}
*{box-sizing:border-box;-webkit-tap-highlight-color:transparent;-webkit-user-select:none;user-select:none}
html,body{margin:0;height:100%}
body{background:radial-gradient(1200px 600px at 50% -10%,#10203a 0%,var(--bg) 55%);color:var(--txt);
 font-family:ui-sans-serif,system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;display:flex;flex-direction:column;
 min-height:100dvh;padding:env(safe-area-inset-top) env(safe-area-inset-right) env(safe-area-inset-bottom) env(safe-area-inset-left)}
header{display:flex;align-items:center;gap:10px;padding:14px 16px 6px}
.brand{font-size:13px;letter-spacing:.18em;color:var(--mut);font-weight:700}
.brand b{color:var(--txt);letter-spacing:.06em}
.pill{margin-left:auto;font-size:11px;font-weight:700;letter-spacing:.08em;padding:6px 10px;border-radius:999px;
 border:1px solid var(--line);color:var(--mut);background:rgba(19,28,43,.7);white-space:nowrap}
.pill.ok{color:var(--ac);border-color:rgba(53,224,192,.35)}
.pill.bad{color:var(--red);border-color:rgba(255,93,108,.4)}
main{flex:1;display:flex;flex-direction:column;align-items:center;gap:14px;padding:6px 18px 18px;max-width:520px;width:100%;margin:0 auto}
.readout{display:flex;gap:10px;width:100%}
.axis{flex:1;background:linear-gradient(180deg,var(--panel2),var(--panel));border:1px solid var(--line);border-radius:14px;padding:10px 12px}
.axis span{display:block;font-size:10px;letter-spacing:.16em;color:var(--mut);font-weight:700}
.axis b{font-size:24px;font-variant-numeric:tabular-nums;letter-spacing:-.02em}
.stick{position:relative;width:min(66vw,270px);aspect-ratio:1;border-radius:50%;touch-action:none;
 background:radial-gradient(circle at 50% 45%,#16233a 0%,#0b1220 65%,#080d16 100%);
 border:1px solid var(--line);box-shadow:0 20px 60px rgba(0,0,0,.55),inset 0 0 40px rgba(53,224,192,.05)}
.stick::before,.stick::after{content:"";position:absolute;background:var(--line);opacity:.7}
.stick::before{left:50%;top:10%;bottom:10%;width:1px}
.stick::after{top:50%;left:10%;right:10%;height:1px}
.knob{position:absolute;left:50%;top:50%;width:34%;aspect-ratio:1;border-radius:50%;
 background:radial-gradient(circle at 35% 30%,#53f2d6,#1b8d7c 60%,#0d4b43);
 box-shadow:0 10px 25px rgba(0,0,0,.5),0 0 0 1px rgba(255,255,255,.12) inset;
 transform:translate(-50%,-50%);will-change:transform}
.hint{font-size:11px;color:var(--mut);margin-top:-6px}
.speed{width:100%;background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:9px 12px}
.speed label{display:flex;justify-content:space-between;font-size:10px;letter-spacing:.14em;color:var(--mut);font-weight:700;margin-bottom:5px}
.speed b{color:var(--txt);font-variant-numeric:tabular-nums}
input[type=range]{width:100%;-webkit-appearance:none;appearance:none;height:6px;border-radius:99px;background:#1b2740;outline:none}
input[type=range]::-webkit-slider-thumb{-webkit-appearance:none;width:22px;height:22px;border-radius:50%;background:var(--ac);border:3px solid #0b1220;box-shadow:0 0 0 1px var(--ac)}
input[type=range]::-moz-range-thumb{width:18px;height:18px;border:3px solid #0b1220;border-radius:50%;background:var(--ac)}
.row{display:flex;gap:10px;width:100%}
button{border:0;border-radius:14px;padding:15px 12px;font-size:15px;font-weight:800;letter-spacing:.04em;color:var(--txt);
 background:linear-gradient(180deg,#1b2740,#141d2d);border:1px solid var(--line);touch-action:manipulation}
button:active{transform:translateY(1px);filter:brightness(1.15)}
.row button{flex:1}
.stop{background:linear-gradient(180deg,#a3212e,#6d111b);border-color:#c23442;color:#fff}
.goto{display:flex;gap:8px;width:100%;align-items:center;background:var(--panel);border:1px solid var(--line);border-radius:14px;padding:10px}
.goto label{font-size:10px;letter-spacing:.12em;color:var(--mut);font-weight:700}
.goto input{width:70px;background:#0b1220;border:1px solid var(--line);border-radius:9px;color:var(--txt);
 font-size:18px;font-variant-numeric:tabular-nums;padding:8px 6px;text-align:center;outline:none}
.goto input:focus{border-color:var(--ac)}
.goto button{padding:11px 16px;font-size:13px}
footer{padding:0 18px 14px;text-align:center;font-size:10px;color:#4c5a70;letter-spacing:.08em}
body.dc .stepper-only{display:none!important}
</style></head><body>
<header><div class="brand">RKP <b>HEAD</b></div><div id="pill" class="pill">connecting…</div></header>
<main>
  <div class="readout stepper-only">
    <div class="axis"><span>PAN</span><b id="panVal">--</b></div>
    <div class="axis"><span>TILT</span><b id="tiltVal">--</b></div>
  </div>
  <div class="readout" id="dcReadout" style="display:none">
    <div class="axis"><span>PAN</span><b id="panDuty">0%</b></div>
    <div class="axis"><span>TILT</span><b id="tiltDuty">0%</b></div>
  </div>
  <div id="stick" class="stick"><div id="knob" class="knob"></div></div>
  <div class="hint">Drag to move · release to stop</div>
  <div class="speed"><label><span>SPEED</span><b id="speedVal">60%</b></label>
    <input id="speed" type="range" min="10" max="100" step="5" value="60"></div>
  <div class="row stepper-only">
    <button id="center">⌂ Centre</button>
    <button id="stop" class="stop">STOP</button>
  </div>
  <div class="row" id="dcRow" style="display:none"><button id="dcStop" class="stop">STOP</button></div>
  <div class="goto stepper-only">
    <label>PAN</label><input id="panIn" type="number" step="1" value="0">
    <label>TILT</label><input id="tiltIn" type="number" step="1" value="0">
    <button id="go">Go</button>
  </div>
  <footer id="foot">RKP · head remote</footer>
</main>
<script>
const $=id=>document.getElementById(id);
const pill=$('pill'), stick=$('stick'), knob=$('knob');
let active=false, jx=0, jy=0, speed=0.6, bodyMode='stepper';

function setKnob(x,y){
  const r=stick.clientWidth*0.31;
  knob.style.transform=`translate(calc(-50% + ${x*r}px),calc(-50% + ${y*r}px))`;
}
function sendStop(){ fetch('/api/stop',{cache:'no-store'}).catch(()=>{}); }
function sendJog(){
  const p=(jx*speed).toFixed(3), t=(-jy*speed).toFixed(3);
  fetch(`/api/jog?pan=${p}&tilt=${t}`,{cache:'no-store'}).catch(()=>{});
}
function update(e){
  const r=stick.getBoundingClientRect();
  let x=(e.clientX-(r.left+r.width/2))/(r.width/2);
  let y=(e.clientY-(r.top+r.height/2))/(r.height/2);
  const m=Math.hypot(x,y);
  if(m>1){x/=m;y/=m;}
  if(Math.abs(x)<0.12)x=0;
  if(Math.abs(y)<0.12)y=0;
  jx=x; jy=y; setKnob(x,y);
}
stick.addEventListener('pointerdown',e=>{
  e.preventDefault(); active=true;
  try{stick.setPointerCapture(e.pointerId);}catch(_){}
  update(e); sendJog();
});
stick.addEventListener('pointermove',e=>{ if(active) update(e); });
['pointerup','pointercancel','lostpointercapture'].forEach(ev=>
  stick.addEventListener(ev,()=>{
    if(!active) return;
    active=false; jx=jy=0; setKnob(0,0); sendStop();
  }));
setInterval(()=>{ if(active) sendJog(); },120);

$('speed').oninput=e=>{ speed=+e.target.value/100; $('speedVal').textContent=e.target.value+'%'; };
$('center').onclick=()=>fetch('/api/center',{cache:'no-store'}).catch(()=>{});
$('stop').onclick=sendStop;
$('dcStop').onclick=sendStop;
$('go').onclick=()=>{
  const p=$('panIn').value||0, t=$('tiltIn').value||0;
  fetch(`/api/goto?pan=${p}&tilt=${t}`,{cache:'no-store'}).catch(()=>{});
};

addEventListener('keydown',e=>{
  const k=e.key;
  if(k===' '||k==='Escape'){ e.preventDefault(); sendStop(); return; }
  let x=0,y=0;
  if(k==='ArrowLeft')x=-1; else if(k==='ArrowRight')x=1;
  else if(k==='ArrowUp')y=1; else if(k==='ArrowDown')y=-1;
  if(x||y){ e.preventDefault(); jx=x; jy=y; setKnob(x,y); sendJog(); }
});
addEventListener('keyup',e=>{
  if(e.key.startsWith('Arrow')){ jx=jy=0; setKnob(0,0); sendStop(); }
});

async function poll(){
  try{
    const j=await (await fetch('/api/state',{cache:'no-store'})).json();
    pill.className='pill ok'; pill.textContent=j.ip;
    if(j.mode!==bodyMode){
      bodyMode=j.mode;
      document.body.classList.toggle('dc', bodyMode!=='stepper');
      $('dcReadout').style.display=bodyMode==='stepper'?'none':'flex';
      $('dcRow').style.display=bodyMode==='stepper'?'none':'flex';
    }
    if(bodyMode==='stepper'){
      $('panVal').textContent=j.axes[0].deg.toFixed(1)+'°';
      $('tiltVal').textContent=j.axes[1].deg.toFixed(1)+'°';
    }else{
      $('panDuty').textContent=Math.round(j.axes[0].dutyPct)+'%';
      $('tiltDuty').textContent=Math.round(j.axes[1].dutyPct)+'%';
    }
    $('foot').textContent='RKP · '+j.mode+' · '+j.ssid+' · up '+j.uptime+'s';
  }catch(e){
    pill.className='pill bad'; pill.textContent='OFFLINE';
  }
}
setInterval(poll,500); poll();

if('wakeLock' in navigator){
  let wl=null;
  const req=async()=>{ try{ wl=await navigator.wakeLock.request('screen'); }catch(_){} };
  req();
  addEventListener('visibilitychange',()=>{ if(document.visibilityState==='visible') req(); });
}
</script></body></html>
)rawliteral";

// ===========================================================================
// Setup / loop
// ===========================================================================
void handleRoot() {
  server.send_P(200, "text/html", INDEX_HTML);
}

void setup() {
  Serial.begin(115200);
  delay(150);
  Serial.println();
  Serial.println("RKP head remote booting...");

  setupAxes();

  WiFi.mode(WIFI_AP_STA);
  WiFi.setSleep(false);
  if (WiFi.softAP(AP_SSID, AP_PASS)) {
    Serial.printf("AP '%s' -> http://%s/\n", AP_SSID,
                  WiFi.softAPIP().toString().c_str());
  } else {
    Serial.println("AP start failed");
  }

  if (strlen(STA_SSID) > 0) {
    WiFi.begin(STA_SSID, STA_PASS);
    unsigned long t0 = millis();
    while (WiFi.status() != WL_CONNECTED && millis() - t0 < 8000) delay(200);
    if (WiFi.status() == WL_CONNECTED) {
      Serial.printf("Joined '%s' -> http://%s/\n", STA_SSID,
                    WiFi.localIP().toString().c_str());
    } else {
      Serial.println("STA join failed; AP still available");
    }
  }

  server.on("/", handleRoot);
  server.on("/api/state", handleState);
  server.on("/api/jog", handleJog);
  server.on("/api/goto", handleGoto);
  server.on("/api/center", handleCenter);
  server.on("/api/stop", handleStop);
  server.on("/favicon.ico", []() { server.send(204); });
  server.onNotFound([]() { server.send(404, "text/plain", "not found"); });
  server.begin();

  if (MDNS.begin(MDNS_NAME)) {
    MDNS.addService("http", "tcp", WEB_PORT);
    Serial.printf("mDNS: http://%s.local/\n", MDNS_NAME);
  }

  lastJogMs = millis();
  lastServiceUs = micros();
  Serial.printf("Mode: %s. Open http://%s/ on the phone.\n",
                modeText(), ipText().c_str());
}

void loop() {
  server.handleClient();

  unsigned long nowUs = micros();
  float dt = (nowUs - lastServiceUs) / 1000000.0f;
  lastServiceUs = nowUs;
  if (dt > 0.05f) dt = 0.05f;      // survive a slow HTTP call
  if (dt < 0.0005f) return;

  // Dead-man: jog commands expire, absolute moves keep going to target.
  if ((unsigned long)(millis() - lastJogMs) > JOG_TIMEOUT_MS) stopJog();

  serviceAll(dt);
}
