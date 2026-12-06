// ============================================================================
// Sugar Sense - Unified Pipeline firmware (fresh implementation, v2)
// sugar_sense_unified.ino
//
// Implements the two logic diagrams of the specification:
//   Figure 3 (S10..S100) : unified acquisition pipeline
//     S10 init fixed sensor state -> S20 debounced button -> S30 finger gate
//     -> S40 pressure delay -> S50 FIFO clear -> S60 200-sample decoupled
//     capture -> S70 feature extraction -> S80 MLR -> S90 tagged telemetry
//     -> S100 next scan.
//   Figure 4 (S110..S160) : acquisition-validity gate (SS_ENABLE_VALIDITY_GATE)
//     S120 2-4 s AGC settle -> S130 peak detection -> S140 refuse regression
//     until 3 consecutive stable heartbeats -> S150 regression on the
//     validated window -> S160 telemetry.
//
// Hardware (Figure 7): MAX30102 on GPIO32/33 (I2C), TCRT5000 A0 on GPIO34
// (ADC1_CH6), push button GPIO27 to GND with internal pull-up.
//
// Research prototype only - not a medical device.
// ============================================================================
#include <Wire.h>

#include "config.h"
#include "glucose_model.h"
#include "heartbeat.h"
#include "max30102.h"
#include "tcrt5000.h"

namespace {

Max30102 ppg;
HeartbeatDetector gate;

Sample window[WINDOW_SAMPLES];  // rolling capture window (ring buffer)
int windowPos = 0;
int windowCount = 0;
uint32_t measurementId = 0;

// Capture-failure reasons for the [ABORT] tag.
enum CaptureFault {
  CAP_OK = 0,
  CAP_FIFO_TIMEOUT,
  CAP_I2C_READ,
  CAP_ADC_FAULT,
  CAP_FINGER_LOST
};

const char *faultName(int f) {
  switch (f) {
    case CAP_FIFO_TIMEOUT: return "fifo-timeout";
    case CAP_I2C_READ:     return "i2c-read";
    case CAP_ADC_FAULT:    return "adc-fault";
    case CAP_FINGER_LOST:  return "finger-lost";
    default:               return "ok";
  }
}

void pushWindow(const Sample &s) {
  window[windowPos] = s;
  windowPos = (windowPos + 1) % WINDOW_SAMPLES;
  if (windowCount < WINDOW_SAMPLES) ++windowCount;
}

void resetWindow() {
  windowPos = 0;
  windowCount = 0;
}

// Wrap-safe busy wait until the scheduled 100 Hz tick.
void waitUntil(uint32_t tickUs) {
  while ((int32_t)(micros() - tickUs) < 0) delayMicroseconds(100);
}

// ---------------------------------------------------------------------------
// S60: one decoupled acquisition tick.
//   (i)   I2C transaction: read one Red+IR pair from the PPG FIFO
//   (ii)  bus-idle guard, THEN sample the TCRT analog line (no I2C in flight)
//   (iii) bus-idle guard before the next I2C transaction
// ---------------------------------------------------------------------------
int captureSample(Sample &s) {
  const uint32_t t0 = millis();
  int avail = ppg.fifoAvailable();
  while (avail < 1) {
    if (millis() - t0 > FIFO_WAIT_MS) return CAP_FIFO_TIMEOUT;
    delayMicroseconds(200);
    avail = ppg.fifoAvailable();
  }
  // Drain any backlog instead of aborting: a momentary stall (serial flush,
  // scheduling) must never kill a scan.  Every drained FIFO sample still gets
  // its own ADC sample (decoupled 1:1 pairing, section 6.5.5); only the newest
  // sample enters the capture window and the heartbeat gate.
  int drained = 0;
  while (avail > 0 && drained < 32) {
    Sample t;
    if (!ppg.readSample(t.ir, t.red)) return CAP_I2C_READ;
    delayMicroseconds(I2C_TO_ADC_GUARD_US);  // decoupled polling (6.5.2)
    t.tcrtV = tcrt::sampleVolts();
    delayMicroseconds(ADC_TO_I2C_GUARD_US);
    if (t.tcrtV < 0.0f) return CAP_ADC_FAULT;
    s = t;
    ++drained;
    avail = ppg.fifoAvailable();
  }
  if (drained > 1) Serial.printf("[SYNC] fifo backlog drained=%d\n", drained);
  if (s.ir < FINGER_IR_MIN) return CAP_FINGER_LOST;
  return CAP_OK;
}

// Wait for one fresh FIFO sample and test the finger-presence gate (S30).
bool fingerPresent(uint32_t &irOut) {
  ppg.clearFifo();
  const uint32_t t0 = millis();
  while (ppg.fifoAvailable() < 1) {
    if (millis() - t0 > 150) return false;
    delayMicroseconds(200);
  }
  uint32_t red = 0;
  if (!ppg.readSample(irOut, red)) return false;
  return irOut >= FINGER_IR_MIN;
}

bool buttonPressed() {
  if (digitalRead(PIN_BUTTON) != LOW) return false;
  delay(BUTTON_DEBOUNCE_MS);  // S20: 40 ms debounce
  return digitalRead(PIN_BUTTON) == LOW;
}

void waitButtonRelease() {
  while (digitalRead(PIN_BUTTON) == LOW) delay(5);
  delay(BUTTON_DEBOUNCE_MS);
}

// ---------------------------------------------------------------------------
// S90: readable report + the tagged nine-column row parsed by the Python tool.
// Columns: ID, V_raw, V_eff, R_raw, R_clamped, HR, M, T_mm, BGL
// ---------------------------------------------------------------------------
void emitTelemetry(const Features &f, float bgl, const char *gateState,
                   int stableBeats) {
  Serial.printf("[SCAN] id=%lu gate=%s stable_beats=%d hr=%.2f\n",
                (unsigned long)measurementId, gateState, stableBeats, f.hr);
  Serial.printf("[INFO] DC_Red=%.1f DC_IR=%.1f AC_pp=%.0f M=%.2f T=%.3f "
                "R_raw=%.3f R_clamped=%.3f V_raw=%.4f V_eff=%.4f\n",
                f.dcRed, f.dcIr, f.acPp, f.melanin, f.skinMm, f.rRaw,
                f.rClamped, f.vRaw, f.vEff);
  Serial.printf("[CSV_ROW] %lu,%.4f,%.4f,%.4f,%.4f,%.2f,%.2f,%.3f,%.2f\n",
                (unsigned long)measurementId, f.vRaw, f.vEff, f.rRaw,
                f.rClamped, f.hr, f.melanin, f.skinMm, bgl);
}

void emitAbort(const char *reason) {
  Serial.printf("[ABORT] id=%lu reason=%s\n", (unsigned long)measurementId,
                reason);
}

// ---------------------------------------------------------------------------
// S150/S80: regression on a validated window, then telemetry.
// ---------------------------------------------------------------------------
void estimateAndReport(float hr, const char *gateState, int stableBeats) {
  Features f;
  if (!extractFeatures(window, windowCount, hr, f)) {
    emitAbort("invalid-window");
    return;
  }
  const float bgl = estimateBgl(f);
  emitTelemetry(f, bgl, gateState, stableBeats);
}

// ---------------------------------------------------------------------------
// Figure 4 path: settle, observe, gate, then estimate on the validated window.
// ---------------------------------------------------------------------------
void scanWithValidityGate() {
  Serial.printf("[WAIT] id=%lu %lu ms AGC stabilization\n",
                (unsigned long)measurementId, (unsigned long)AGC_SETTLE_MS);
  delay(AGC_SETTLE_MS);  // S120

  ppg.clearFifo();  // S50
  gate.reset();
  resetWindow();

  const uint32_t startMs = millis();
  uint32_t nextUs = micros();
  bool passed = false;
  while (millis() - startMs < GATE_TIMEOUT_MS) {  // S130 observe loop
    nextUs += SAMPLE_PERIOD_US;
    Sample s;
    const int fault = captureSample(s);
    if (fault != CAP_OK) {
      emitAbort(faultName(fault));
      return;
    }
    pushWindow(s);
    gate.feed(s.ir, nextUs);
    if (gate.gatePassed()) {  // S140 YES
      passed = true;
      break;
    }
    waitUntil(nextUs);
  }
  if (!passed) {  // S140 NO: regression refused, no estimate produced
    Serial.printf("[GATE_FAIL] id=%lu peaks=%d stable=%d after %lu ms - "
                  "estimate withheld\n",
                  (unsigned long)measurementId, gate.peaksSeen(),
                  gate.consecutiveStable(), (unsigned long)GATE_TIMEOUT_MS);
    return;
  }
  Serial.printf("[GATE] id=%lu pass peaks=%d stable=%d hr=%.2f\n",
                (unsigned long)measurementId, gate.peaksSeen(),
                gate.consecutiveStable(), gate.meanStableHr());

  // At rates near 100 bpm the gate can open just before the rolling window
  // holds 200 samples; top it up so the regression always sees a full 2.0 s.
  while (windowCount < WINDOW_SAMPLES) {
    nextUs += SAMPLE_PERIOD_US;
    Sample s;
    const int fault = captureSample(s);
    if (fault != CAP_OK) {
      emitAbort(faultName(fault));
      return;
    }
    pushWindow(s);
    waitUntil(nextUs);
  }
  estimateAndReport(gate.meanStableHr(), "PASS", gate.consecutiveStable());
}

// ---------------------------------------------------------------------------
// Figure 3 current-prototype path: 0.8 s pressure delay, fixed 200-sample
// window, heart rate held at the prototype value.
// ---------------------------------------------------------------------------
void scanLegacyWindow() {
  Serial.printf("[WAIT] id=%lu %lu ms pressure equalization\n",
                (unsigned long)measurementId, (unsigned long)PRESSURE_WAIT_MS);
  delay(PRESSURE_WAIT_MS);  // S40

  ppg.clearFifo();  // S50
  resetWindow();

  uint32_t nextUs = micros();
  for (int i = 0; i < WINDOW_SAMPLES; ++i) {  // S60: 200 samples @ 100 Hz
    nextUs += SAMPLE_PERIOD_US;
    Sample s;
    const int fault = captureSample(s);
    if (fault != CAP_OK) {
      emitAbort(faultName(fault));
      return;
    }
    pushWindow(s);
    waitUntil(nextUs);
  }
  estimateAndReport(HR_FIXED_BPM, "OFF", 0);
}

// S20..S100: one full scan cycle.
void runScan() {
  ++measurementId;  // S100 identifier (assigned at scan start)
  Serial.printf("[SCAN_START] id=%lu\n", (unsigned long)measurementId);

  uint32_t ir = 0;
  if (!fingerPresent(ir)) {  // S30
    Serial.printf("[ABORT] id=%lu reason=finger-absent IR=%lu\n",
                  (unsigned long)measurementId, (unsigned long)ir);
    return;
  }

#if SS_ENABLE_VALIDITY_GATE
  scanWithValidityGate();
#else
  scanLegacyWindow();
#endif
}

}  // namespace

void setup() {
  Serial.begin(SERIAL_BAUD);
  delay(200);
  Wire.begin(PIN_I2C_SDA, PIN_I2C_SCL);
  Wire.setClock(I2C_CLOCK_HZ);
  pinMode(PIN_BUTTON, INPUT_PULLUP);  // Figure 7: button to GND
  tcrt::begin();

  Serial.printf("[BOOT] Sugar Sense unified pipeline v2 | SDA=%d SCL=%d "
                "AO=%d BTN=%d | tcrt=%s | gate=%d | LED_PA=0x%02X\n",
                PIN_I2C_SDA, PIN_I2C_SCL, PIN_TCRT_AO, PIN_BUTTON,
                tcrt::backendName(), SS_ENABLE_VALIDITY_GATE, LED_PA_FIXED);

  if (!ppg.begin()) {
    Serial.println("[FAULT] MAX30102 not found on I2C bus - check wiring");
    while (true) delay(1000);  // halt: no estimate without the PPG sensor
  }
  Serial.printf("[BOOT] MAX30102 part id 0x%02X, fixed state applied "
                "(100 Hz out, 411 us, 4096 nA)\n", ppg.partId());
  Serial.println("[READY] press the button to scan");
}

void loop() {
  if (buttonPressed()) {
    waitButtonRelease();  // S20: wait for release before acquiring
    runScan();
  }
  delay(2);
}
