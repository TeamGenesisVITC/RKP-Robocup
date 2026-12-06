# RKP Head — phone remote for the ESP32-S3 head

A standalone 2-axis (pan/tilt) remote. The ESP32-S3 makes its own Wi-Fi access
point and serves a phone-sized web page — no laptop, router, app store, or
internet needed.

```
phone  ──Wi-Fi──►  RKP-Head AP (ESP32-S3)  ──►  stepper STEP/DIR  or  DC H-bridge
                   http://192.168.4.1/
```

- Drag joystick / hold arrow keys → proportional jog
- Speed slider, **Centre**, absolute **Go** pan/tilt (steppers), big **STOP**
- 700 ms dead-man: jog stops if the page goes quiet
- Works for **steppers** (A4988/DRV8825/TMC2209, position + soft limits) and
  **DC gearmotors** (L298N/TB6612/BTS7960, jog only) with the same 3 pins per axis

Files:

| file | purpose |
|---|---|
| `rkp_head.ino` | firmware + embedded phone UI |
| `preview.py` | run the real UI on a laptop with a fake API (no hardware) |
| `README.md` | this file |

---

## 1. Before you flash — 3 edits

Open `rkp_head.ino` and check the top block:

```cpp
#define HEAD_DRIVE_MODE DRIVE_STEPPER   // <-- DRIVE_DC for H-bridge motors
```

Pins (safe, free GPIOs on an ESP32-S3 DevKitC-1):

| axis | STEP / PWM | DIR / IN1 | EN / IN2 |
|---|---|---|---|
| pan  | GPIO4 | GPIO5 | GPIO6 |
| tilt | GPIO7 | GPIO15 | GPIO16 |

Stepper geometry (defaults = 1.8° NEMA17, 1/16 microstep, no gearbox):

```cpp
PAN_STEPS_PER_REV  = 200.0f;  PAN_MICROSTEPS  = 16.0f;  PAN_GEAR_RATIO  = 1.0f;
TILT_STEPS_PER_REV = 200.0f;  TILT_MICROSTEPS = 16.0f;  TILT_GEAR_RATIO = 1.0f;
PAN_MIN_DEG = -90,  PAN_MAX_DEG = 90,   PAN_MAX_DEG_S = 90;
TILT_MIN_DEG = -45, TILT_MAX_DEG = 45,  TILT_MAX_DEG_S = 60;
```

- Set `*_MICROSTEPS` to the value you wired on the driver's MS1/MS2/MS3 pins.
- Put your gearbox ratio in `*_GEAR_RATIO`.
- If the axis moves the wrong way, swap the two motor coils or add `-` to the
  direction in `gotoDeg`/`setJog` (or flip the DIR wire).
- Soft limits are in degrees; they are enforced in stepper mode.

Wi-Fi (change the password):

```cpp
const char *AP_SSID = "RKP-Head";
const char *AP_PASS = "rkphead123";   // at least 8 characters
```

Optional: set `STA_SSID`/`STA_PASS` to also join your router. The AP stays up
either way, so the phone always has a fallback.

---

## 2. Wiring

### Steppers (A4988 / DRV8825 / TMC2209)

| ESP32-S3 | pan driver | tilt driver |
|---|---|---|
| GPIO4  | STEP | — |
| GPIO5  | DIR  | — |
| GPIO6  | EN   | — |
| GPIO7  | —    | STEP |
| GPIO15 | —    | DIR  |
| GPIO16 | —    | EN   |

- Driver logic `VDD`/`VIO` → **3.3 V**, `GND` → common ground.
- Motor supply `VMOT` → your 12 V (separate from the S3 5 V; common ground).
- `EN` is active-low (the sketch drives it low = enabled).
- Set the driver current limit **before** connecting the motor; start low.
- Match microstepping (MS1/MS2/MS3) to `*_MICROSTEPS`.

### DC gearmotors (L298N / TB6612 / BTS7960)

| ESP32-S3 | pan driver | tilt driver |
|---|---|---|
| GPIO4  | ENA / PWMA | — |
| GPIO5  | IN1 / AIN1 | — |
| GPIO6  | IN2 / AIN2 | — |
| GPIO7  | — | ENB / PWMB |
| GPIO15 | — | IN3 / BIN1 |
| GPIO16 | — | IN4 / BIN2 |

- L298N: remove the ENA/ENB jumpers so PWM works.
- TB6612: tie `STBY` to 3.3 V (the sketch uses IN2/BIN2, not standby).
- Common ground between the S3, drivers and motor supply.
- DC mode has **no position feedback**; it is jog-only. If your motors have
  encoders, that can be added later.

---

## 3. Flash

1. Arduino IDE 2.x → **Boards Manager** → install **esp32** (ESP32 Arduino core 3.x).
2. Open `rkp_head/rkp_head.ino`.
3. Board: **ESP32S3 Dev Module** (or your exact S3 board). If the board has
   native USB, set **USB CDC On Boot: Enabled** so `Serial` shows up.
4. Select the port, **Upload**.
5. Open Serial Monitor at **115200** — it prints the AP and web address.

No extra libraries: `WiFi`, `WebServer`, `ESPmDNS` ship with the ESP32 core.

---

## 4. Use it

1. On the phone: Wi-Fi → **RKP-Head**, password `rkphead123`.
2. Open **http://192.168.4.1/** (or `http://rkp-head.local/` if mDNS works).
3. Drag the round joystick; release to stop. Use the **SPEED** slider first.
4. **Centre** sends pan/tilt to 0°. Type angles and press **Go** for absolute
   moves (steppers only).
5. **STOP** stops immediately. If the phone sleeps, loses Wi-Fi, or you close
   the page, jog stops after 700 ms.

Desktop: arrow keys jog, **Space** or **Esc** stops.

---

## 5. HTTP API

All are `GET`, same origin, plain text or JSON.

| endpoint | meaning |
|---|---|
| `/api/state` | `{mode, ip, ssid, uptime, axes:[{deg,target,min,max,moving}]}` (stepper) or `axes:[{dutyPct}]` (dc) |
| `/api/jog?pan=-1..1&tilt=-1..1` | proportional jog; `0` stops that axis; expires after 700 ms |
| `/api/goto?pan=<deg>&tilt=<deg>` | absolute move, clamped to soft limits (steppers only) |
| `/api/center` | go to 0°/0° (steppers only) |
| `/api/stop` | stop all motion |

Example:

```bash
curl "http://192.168.4.1/api/goto?pan=30&tilt=-10"
curl "http://192.168.4.1/api/state"
```

---

## 6. Preview the UI without the head

The preview serves the **same HTML embedded in the sketch** and fakes the API:

```powershell
cd rkp_head
python preview.py                 # http://127.0.0.1:8091/
python preview.py --mode dc       # DC layout
python preview.py --host 0.0.0.0  # open it on the phone over your Wi-Fi
```

Good for checking the layout and button behaviour before flashing.

---

## 7. Safety and tuning

- **No limit switches or encoders** in this version. Steppers use soft limits
  only; a stall or skipped steps will shift the real angle from the displayed
  one. Re-`Centre` when you can see the head is at 0°, or add homing switches.
- The **STOP** button and dead-man are software, not safety-rated. Keep the
  head's power switch reachable; don't put fingers in the mechanism.
- Start with a low **SPEED** and the head unloaded. Raise `*_MAX_DEG_S` and
  `*_ACCEL_DEG_S2` only after it moves cleanly.
- Stepper drivers need their current limit set (Vref) — too high overheats the
  motor, too low skips steps.
- Do not power motors from the S3's 3.3 V pin.

---

## 8. If your head is different

This assumes two axes (pan + tilt) and the 3-pin-per-axis wiring above. If the
head already has its own controller/API, different pinout, limit switches,
encoders, or more axes, tell me and I'll adapt the firmware/UI rather than you
rewiring to fit this sketch.
