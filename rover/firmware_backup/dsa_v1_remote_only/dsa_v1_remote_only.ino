// ---------------------------------------------------------------------------
// dsa_v1_remote_only.ino -- ORIGINAL remote-control sketch (before smoothing).
// Kept as a backup so you can go back to the simple version at any time.
//
// To restore: copy this file over dsa\dsa.ino (keep the name dsa.ino).
// Do NOT place this file inside the dsa\ sketch folder (the Arduino IDE would
// compile it together with dsa.ino and duplicate every function).
// ---------------------------------------------------------------------------
#include <WiFi.h>
#include <WebServer.h>
#include <ESPmDNS.h>

// ---------- Wi-Fi ----------
const char* WIFI_SSID = "ARMiPhone";
const char* WIFI_PASS = "helloworld";
const char* MDNS_NAME = "rover";              // -> http://rover.local:4010 (not on Android Chrome)
constexpr uint16_t WEB_PORT = 4010;
constexpr unsigned long WEB_TIMEOUT_MS = 400; // stop if the page goes quiet (dead-man switch)

// ---------- Motors ----------
constexpr uint8_t DRIVER_ENABLE_PIN = D1;
constexpr uint8_t RIGHT_FORWARD_PIN = D2;
constexpr uint8_t RIGHT_REVERSE_PIN = D3;
constexpr uint8_t LEFT_REVERSE_PIN = D7;
constexpr uint8_t LEFT_FORWARD_PIN = D8;

constexpr uint32_t PWM_FREQUENCY = 20000;
constexpr uint8_t PWM_BITS = 8;
constexpr int DRIVE_DUTY = 180;
constexpr int TURN_INNER_DUTY = 60;           // inner wheel speed for A/D arc turns
constexpr unsigned long TEST_DURATION_MS = 500;

WebServer server(WEB_PORT);

bool pwmReady = false;
bool testRunning = false;
unsigned long testStartedAt = 0;
bool webDriving = false;
unsigned long lastWebCmdAt = 0;
bool wasConnected = false;

const char INDEX_HTML[] PROGMEM = R"rawliteral(
<!DOCTYPE html><html><head>
<meta name="viewport" content="width=device-width,initial-scale=1,user-scalable=no">
<title>Rover Remote</title>
<style>
  *{box-sizing:border-box;-webkit-user-select:none;user-select:none;-webkit-tap-highlight-color:transparent}
  body{margin:0;min-height:100vh;display:flex;flex-direction:column;align-items:center;justify-content:center;
       background:#111;color:#eee;font-family:system-ui,sans-serif}
  h1{font-size:18px;font-weight:600;margin:0 0 6px}
  #st{font-size:13px;color:#888;margin-bottom:18px}
  .pad{display:grid;grid-template-columns:repeat(3,88px);grid-template-rows:repeat(3,88px);gap:10px}
  button{border:0;border-radius:16px;background:#2a2a2a;color:#eee;font-size:26px;touch-action:none}
  button small{display:block;font-size:11px;color:#999;margin-top:2px}
  button.on{background:#3b82f6}
  #x{background:#7f1d1d}
  .hint{margin-top:18px;font-size:12px;color:#777;text-align:center}
</style></head><body>
<h1>Rover Remote</h1><div id="st">ready</div>
<div class="pad">
  <button data-c="q">&#10226;<small>Q tank ACW</small></button>
  <button data-c="w">&#9650;<small>W fwd</small></button>
  <button data-c="e">&#10227;<small>E tank CW</small></button>
  <button data-c="a">&#9664;<small>A left</small></button>
  <button data-c="x" id="x">&#9632;<small>stop</small></button>
  <button data-c="d">&#9654;<small>D right</small></button>
  <div></div>
  <button data-c="s">&#9660;<small>S back</small></button>
  <div></div>
</div>
<div class="hint">Hold a button to drive, release to stop.<br>Keyboard: W A S D, Q / E, Space = stop</div>
<script>
const st=document.getElementById('st');
let cur=null,timer=null;
function send(c){
  fetch('/cmd?c='+c,{cache:'no-store'})
    .then(r=>{st.textContent=r.ok?'connected':'error '+r.status})
    .catch(()=>{st.textContent='no connection'});
}
function start(c){
  if(cur===c)return;
  stop(false);cur=c;send(c);
  timer=setInterval(()=>send(c),150);
  document.querySelectorAll('button').forEach(b=>b.classList.toggle('on',b.dataset.c===c));
}
function stop(tx=true){
  clearInterval(timer);timer=null;cur=null;
  document.querySelectorAll('button').forEach(b=>b.classList.remove('on'));
  if(tx)send('x');
}
document.querySelectorAll('button').forEach(b=>{
  const c=b.dataset.c;
  b.addEventListener('pointerdown',e=>{e.preventDefault();b.setPointerCapture(e.pointerId);c==='x'?stop():start(c)});
  ['pointerup','pointercancel','lostpointercapture'].forEach(ev=>b.addEventListener(ev,()=>{if(cur===c)stop()}));
  b.addEventListener('contextmenu',e=>e.preventDefault());
});
const keys={w:'w',a:'a',s:'s',d:'d',q:'q',e:'e'};
document.addEventListener('keydown',e=>{
  if(e.repeat)return;const k=e.key.toLowerCase();
  if(k===' '){stop();return}
  if(keys[k])start(keys[k]);
});
document.addEventListener('keyup',e=>{if(keys[e.key.toLowerCase()]===cur)stop()});
document.addEventListener('visibilitychange',()=>{if(document.hidden)stop()});
window.addEventListener('blur',()=>stop());
</script></body></html>
)rawliteral";

void driveMotor(uint8_t forwardPin, uint8_t reversePin, int duty) {
  if (duty > 0) {
    ledcWrite(reversePin, 0);
    ledcWrite(forwardPin, duty);
  } else if (duty < 0) {
    ledcWrite(forwardPin, 0);
    ledcWrite(reversePin, -duty);
  } else {
    ledcWrite(forwardPin, 0);
    ledcWrite(reversePin, 0);
  }
}

void drive(int leftDuty, int rightDuty) {
  driveMotor(LEFT_FORWARD_PIN, LEFT_REVERSE_PIN, leftDuty);
  driveMotor(RIGHT_FORWARD_PIN, RIGHT_REVERSE_PIN, rightDuty);
}

// Returns false for unknown commands.
bool handleCommand(int command) {
  int leftDuty = 0;
  int rightDuty = 0;
  bool pulse = false;

  switch (command) {
    case 'w': case 'W':            // forward
      leftDuty = DRIVE_DUTY;
      rightDuty = DRIVE_DUTY;
      break;
    case 's': case 'S':            // reverse
      leftDuty = -DRIVE_DUTY;
      rightDuty = -DRIVE_DUTY;
      break;
    case 'a': case 'A':            // arc left
      leftDuty = TURN_INNER_DUTY;
      rightDuty = DRIVE_DUTY;
      break;
    case 'd': case 'D':            // arc right
      leftDuty = DRIVE_DUTY;
      rightDuty = TURN_INNER_DUTY;
      break;
    case 'q': case 'Q':            // tank turn anticlockwise
      leftDuty = -DRIVE_DUTY;
      rightDuty = DRIVE_DUTY;
      break;
    case 'e': case 'E':            // tank turn clockwise
      leftDuty = DRIVE_DUTY;
      rightDuty = -DRIVE_DUTY;
      break;
    case 'x': case 'X':            // stop
      break;
    case '1': rightDuty = DRIVE_DUTY;  pulse = true; break;
    case '2': rightDuty = -DRIVE_DUTY; pulse = true; break;
    case '3': leftDuty = -DRIVE_DUTY;  pulse = true; break;
    case '4': leftDuty = DRIVE_DUTY;   pulse = true; break;
    default:
      return false;
  }

  if (pulse) {
    drive(0, 0);
    testStartedAt = millis();
  }
  testRunning = pulse;
  drive(leftDuty, rightDuty);
  return true;
}

void handleRoot() {
  server.send_P(200, "text/html", INDEX_HTML);
}

void handleCmd() {
  if (!server.hasArg("c") || server.arg("c").length() != 1) {
    server.send(400, "text/plain", "bad command");
    return;
  }
  char c = server.arg("c")[0];
  if (!handleCommand(c)) {
    server.send(400, "text/plain", "unknown command");
    return;
  }
  webDriving = (c != 'x' && c != 'X');
  lastWebCmdAt = millis();
  server.send(200, "text/plain", "ok");
}

void setup() {
  pinMode(DRIVER_ENABLE_PIN, OUTPUT);
  digitalWrite(DRIVER_ENABLE_PIN, LOW);
  Serial.begin(115200);

  constexpr uint8_t motorPins[] = {
    RIGHT_FORWARD_PIN, RIGHT_REVERSE_PIN, LEFT_REVERSE_PIN, LEFT_FORWARD_PIN
  };
  for (uint8_t pin : motorPins) {
    if (!ledcAttach(pin, PWM_FREQUENCY, PWM_BITS) || !ledcWrite(pin, 0)) {
      Serial.printf("PWM initialization failed on GPIO %u. Drivers disabled.\n",
                    static_cast<unsigned>(pin));
      return;
    }
  }

  pwmReady = true;
  digitalWrite(DRIVER_ENABLE_PIN, HIGH);

  WiFi.mode(WIFI_STA);
  WiFi.setSleep(false);            // lower latency
  WiFi.setAutoReconnect(true);
  WiFi.begin(WIFI_SSID, WIFI_PASS);
  Serial.printf("Connecting to %s", WIFI_SSID);
  unsigned long t0 = millis();
  while (WiFi.status() != WL_CONNECTED && millis() - t0 < 15000) {
    delay(250);
    Serial.print('.');
  }
  Serial.println();

  server.on("/", handleRoot);
  server.on("/cmd", handleCmd);
  server.onNotFound([]() { server.send(404, "text/plain", "not found"); });
  server.begin();

  if (MDNS.begin(MDNS_NAME)) {
    MDNS.addService("http", "tcp", WEB_PORT);
  }
}

void loop() {
  if (!pwmReady) {
    return;
  }

  // Print the address whenever Wi-Fi (re)connects
  bool connected = WiFi.status() == WL_CONNECTED;
  if (connected && !wasConnected) {
    Serial.printf("Remote ready: http://%s:%u  (or http://%s.local:%u)\n",
                  WiFi.localIP().toString().c_str(), WEB_PORT, MDNS_NAME, WEB_PORT);
  } else if (!connected && wasConnected) {
    Serial.println("Wi-Fi lost, reconnecting...");
    drive(0, 0);
    webDriving = false;
  }
  wasConnected = connected;

  server.handleClient();

  // Dead-man switch: page sends the held command every 150 ms
  if (webDriving && millis() - lastWebCmdAt >= WEB_TIMEOUT_MS) {
    drive(0, 0);
    webDriving = false;
    testRunning = false;
  }

  if (testRunning && millis() - testStartedAt >= TEST_DURATION_MS) {
    drive(0, 0);
    testRunning = false;
  }

  if (Serial.available() > 0) {
    if (handleCommand(Serial.read())) {
      webDriving = false;
    }
  }
}
