# Sugar Sense — Unified Pipeline firmware (v2, fresh implementation)

New ESP32 firmware for the non-invasive optical glucose prototype, written
from the patent specification's **pin diagram (Figure 7 / §6.2.3)** and
**logic diagrams (Figure 3 and Figure 4)**. It does not reuse any code from
the earlier prototype firmware.

> Research prototype only. Not a medical device; estimates are not validated
> for clinical use.

## Hardware / pin map (Figure 7)

| Net | ESP32 pin | Peripheral | Notes |
|---|---|---|---|
| I2C SDA | GPIO 32 | MAX30102 SDA | shared bus, 400 kHz |
| I2C SCL | GPIO 33 | MAX30102 SCL | |
| TCRT A0 | GPIO 34 | TCRT5000 module A0 | ADC1_CH6, input-only, 12-bit, 11 dB |
| BTN | GPIO 27 | push button → GND | internal pull-up, press = LOW |
| 3V3 / GND | 3V3 / GND | MAX30102 VIN, TCRT VCC | common rails |
| — | — | TCRT5000 D0 | not connected |

The Figure 1 netlist shows an alternative example map (SDA 21, SCL 22,
BTN 4). Set `SS_USE_FIG1_PINMAP 1` in `config.h` to use it; GPIO 34 stays the
analog input in both maps.

Optional further embodiment (claim 7): define `SS_USE_ADS1115 1` and wire an
ADS1115 (ADDR→GND, address 0x48) onto the same I2C bus with the TCRT A0 line
on AIN0. The analog path then bypasses the ESP32 ADC entirely (±4.096 V PGA,
125 µV/LSB, 860 SPS single-shot).

## Files

| File | Role |
|---|---|
| `sugar_sense_unified.ino` | state machine: Figure 3 S10–S100 and Figure 4 S110–S160, decoupled capture tick, telemetry |
| `config.h` | pins, timing, clamps, gate criteria, MLR weights — every constant traceable to a spec section |
| `max30102.h/.cpp` | register-level driver (no library): fixed 0x1F LED state, 400 Hz/4-avg → 100 Hz, 411 µs / 4096 nA, FIFO access (IR first, then Red, per datasheet) |
| `tcrt5000.h/.cpp` | analog front end: internal 12-bit ADC or external ADS1115 |
| `ads1115.h/.cpp` | minimal single-shot ADS1115 driver (used when `SS_USE_ADS1115`) |
| `heartbeat.h/.cpp` | online peak detector + consecutive-stable-heartbeat gate (Figure 4 S130/S140) |
| `glucose_model.h/.cpp` | window statistics, M / T / R / V derivation (§6.5.5), six-variable MLR (§6.4) |
| `tools/parse_csv_rows.py` | extracts `[CSV_ROW]` lines from a CoolTerm log into the nine-column CSV |

## Build

Arduino IDE with the **esp32** board package (2.x or 3.x), board
"ESP32 Dev Module", upload 921600, serial monitor **115200**.
Open `sugar_sense_unified.ino` and upload. No external libraries required
(`Wire` is part of the core).

## Behaviour

1. **S10** init: I2C on 32/33, ADC 12-bit/11 dB, button pull-up; MAX30102
   locked to LED PA `0x1F`, SpO2 mode, 100 Hz output, 411 µs, 4096 nA.
2. **S20** button press debounced 40 ms, wait for release.
3. **S30** finger gate: fresh IR DC ≥ 30000, else `[ABORT] finger-absent`.
4. **S40/S120** `[WAIT]`:
   - `SS_ENABLE_VALIDITY_GATE 0` → 0.8 s pressure equalization (Figure 3);
   - `SS_ENABLE_VALIDITY_GATE 1` (default) → 3 s AGC stabilization (2–4 s
     configurable, Figure 4).
5. **S50** FIFO clear. **S60** 100 Hz ticks: I2C FIFO read completes →
   250 µs bus-idle guard → TCRT analog sample → 250 µs guard (decoupled
   polling, §6.5.2). One analog sample per FIFO sample.
6. **S130/S140** (gate mode) IR peak detection; a heartbeat is *stable* when
   60 ≤ HR ≤ 100 bpm and its RR interval matches the previous RR within 10 %.
   Regression is **refused** until 3 consecutive stable heartbeats; after
   15 s without a pass the scan ends with `[GATE_FAIL]` and **no estimate**.
7. **S70** features from the 2.0 s / 200-sample window:
   `M = 500·log10(DC_IR/DC_Red) − 6.45` ∈ [0,100];
   `T = 2.30·ln(262144/DC_IR)` ∈ [0.8,3.5] mm;
   `R = (IRmax−IRmin)/DC_IR·100` clamped [0.5,3.5] %;
   `V_eff = V_raw + 1.70`.
   HR = mean of the stable chain (gate mode) or 72 bpm hold (legacy mode).
8. **S80/S150** `BGL = 58.4 + 15.2·V_eff − 12.5·R + 0.15·HR + 0.35·M − 1.40·T`.
9. **S90/S160** telemetry, then **S100** next scan.

### Serial protocol (115200 baud)

```
[BOOT] ... / [READY] ...
[SCAN_START] id=7
[WAIT] id=7 3000 ms AGC stabilization
[GATE] id=7 pass peaks=4 stable=3 hr=73.20
[SCAN] id=7 gate=PASS stable_beats=3 hr=73.20
[INFO] DC_Red=... DC_IR=... AC_pp=... M=... T=... R_raw=... R_clamped=... V_raw=... V_eff=...
[CSV_ROW] 7,0.4123,2.1123,1.2345,1.2345,73.20,5.12,1.870,96.42
```

`[CSV_ROW]` columns (§6.5.4): Measurement_ID, TCRT_Voltage_Raw_V,
TCRT_Voltage_Effective_V, PPG_Ratio_Raw_pct, PPG_Ratio_Clamped_pct,
Heart_Rate_bpm, Melanin_Index, Skin_Thickness_mm, Estimated_BGL_mg_dL.
Failure paths: `[ABORT] id=… reason=…` (finger-absent, finger-lost,
fifo-timeout, i2c-read, adc-fault, invalid-window) and
`[GATE_FAIL] … estimate withheld`. A `[SYNC] fifo backlog drained=N` line is
informational: a momentary stall was caught up by draining, not an error.

Parse a capture:

```
python tools/parse_csv_rows.py coolterm_log.txt -o dataset.csv
```

## Configuration switches (`config.h`)

| Macro | Default | Meaning |
|---|---|---|
| `SS_ENABLE_VALIDITY_GATE` | 1 | Figure 4 gate + measured HR; 0 = Figure 3 legacy 0.8 s / HR 72 |
| `SS_USE_ADS1115` | 0 | external 16-bit ADC instead of internal 12-bit |
| `SS_USE_FIG1_PINMAP` | 0 | Figure 1 example pins (21/22/4) instead of Figure 7 (32/33/27) |
| `AGC_SETTLE_MS` | 3000 | stabilization delay, spec range 2000–4000 |
| `GATE_STABLE_BEATS` | 3 | consecutive stable heartbeats required |
| `RR_TOLERANCE` | 0.10 | beat-to-beat RR consistency for "stable" |
| `GATE_TIMEOUT_MS` | 15000 | observation budget before `[GATE_FAIL]` |

## Design verification

The peak-detector/gate math and the feature/MLR math were mirrored in a
Python simulation on synthetic PPG (100 Hz, Gaussian systolic peak +
dicrotic notch):

- clean 72 bpm → gate opens at 2.66 s, measured 71.98 bpm
- clean 95 bpm → gate opens at 2.03 s
- irregular RR (±25 %) → gate never opens (regression refused)
- noise-only input (no pulsation) → zero detected heartbeats

Re-run anytime with a C++ toolchain or adapt `tools/` simulations; on target,
verify with a finger and the serial monitor before trusting any estimate.
