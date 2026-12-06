// ============================================================================
// Sugar Sense - Unified Pipeline firmware v2 : SINGLE-FILE EDITION
// Paste-ready Arduino sketch (ESP32). Identical logic to the modular
// sources in sugar_sense_unified/ ; concatenated for one-file upload.
// ============================================================================

// ---------------------------- config.h ----------------------------
// ============================================================================
// Sugar Sense - Unified Pipeline firmware (fresh implementation)
// config.h : pin map, timing, signal-chain constants and model coefficients.
//
// Every constant below is traceable to the patent specification:
//   - pin map            : Figure 7 (wiring schematic) / section 6.2.3
//   - fixed LED state    : section 6.5.1 / 6.5.5  (0x1F, 400 Hz / 4-avg,
//                          411 us pulse width, 4096 nA ADC range)
//   - capture window     : section 6.5.5          (200 samples @ 100 Hz = 2 s)
//   - feature formulas   : section 6.5.5
//   - regression weights : section 6.4
//   - validity gate      : section 6.6 / Figure 4 (2-4 s settle, 3 stable
//                          consecutive heartbeats, 60-100 bpm)
// ============================================================================
#ifndef SS_CONFIG_H
#define SS_CONFIG_H

#include <Arduino.h>

// ----------------------------------------------------------------------------
// Feature switches
// ----------------------------------------------------------------------------
// 1 = improved acquisition of Figure 4 (AGC settle + stable-heartbeat gate,
//     heart rate measured from the AC waveform).
// 0 = current-prototype behaviour of Figure 3 (0.8 s pressure delay,
//     heart rate held at the fixed prototype value).
#ifndef SS_ENABLE_VALIDITY_GATE
#define SS_ENABLE_VALIDITY_GATE 1
#endif

// 1 = digitise the TCRT5000 with an external ADS1115 (16-bit, I2C, PGA)
//     instead of the ESP32 internal 12-bit ADC (further embodiment, claim 7).
//     The ADS1115 sits on the same I2C bus; A0 of the module goes to AIN0.
#ifndef SS_USE_ADS1115
#define SS_USE_ADS1115 0
#endif

// 0 = pin map of Figure 7 / section 6.2.3 (SDA 32, SCL 33, button 27).
// 1 = example pin map of the Figure 1 netlist (SDA 21, SCL 22, button 4).
//     GPIO 34 (ADC1_CH6) is the analog input in both maps.
#ifndef SS_USE_FIG1_PINMAP
#define SS_USE_FIG1_PINMAP 0
#endif

// ----------------------------------------------------------------------------
// Pin map
// ----------------------------------------------------------------------------
#if SS_USE_FIG1_PINMAP
constexpr int PIN_I2C_SDA = 21;
constexpr int PIN_I2C_SCL = 22;
constexpr int PIN_BUTTON  = 4;    // to GND, internal pull-up, press = LOW
#else
constexpr int PIN_I2C_SDA = 32;   // Figure 7: MAX30102 SDA
constexpr int PIN_I2C_SCL = 33;   // Figure 7: MAX30102 SCL
constexpr int PIN_BUTTON  = 27;   // Figure 7: push button (152)
#endif
constexpr int PIN_TCRT_AO = 34;   // ADC1 channel 6, input-only pin

constexpr uint8_t MAX30102_I2C_ADDR = 0x57;
constexpr uint8_t ADS1115_I2C_ADDR  = 0x48;  // ADDR pin tied to GND

// ----------------------------------------------------------------------------
// Bus / decoupled polling (section 6.5.2)
// ----------------------------------------------------------------------------
constexpr uint32_t I2C_CLOCK_HZ        = 400000;
// Bus-idle guard windows around every analog sample: no I2C transaction may
// overlap the ADC sampling instant (electrical crosstalk mitigation).
constexpr uint32_t I2C_TO_ADC_GUARD_US = 250;
constexpr uint32_t ADC_TO_I2C_GUARD_US = 250;

// ----------------------------------------------------------------------------
// Acquisition timing
// ----------------------------------------------------------------------------
constexpr uint32_t SAMPLE_PERIOD_US   = 10000;  // 100 Hz output rate
constexpr int      WINDOW_SAMPLES     = 200;    // 2.0 s scan window
constexpr uint32_t BUTTON_DEBOUNCE_MS = 40;     // Figure 3, S20
constexpr uint32_t PRESSURE_WAIT_MS   = 800;    // Figure 3, S40 ([WAIT] 0.8 s)
constexpr uint32_t AGC_SETTLE_MS      = 3000;   // Figure 4, S120 (2000..4000)
constexpr uint32_t GATE_TIMEOUT_MS    = 15000;  // give up observing after this
constexpr uint32_t FIFO_WAIT_MS       = 25;     // max wait for one FIFO sample

// Finger-presence gate (Figure 3, S30): IR DC count threshold.
constexpr uint32_t FINGER_IR_MIN = 30000;

// ----------------------------------------------------------------------------
// MAX30102 fixed operating state (section 6.5.1 / 6.5.5)
// ----------------------------------------------------------------------------
constexpr uint8_t LED_PA_FIXED = 0x1F;  // locked drive current, both LEDs
// SpO2 ADC range 4096 nA (01), sample rate 400 Hz (011), pulse width 411 us (11)
constexpr uint8_t SPO2_CTRL_REG_VALUE = 0x2F;
// FIFO: 4-sample averaging (010), rollover enabled, no almost-full interrupt
constexpr uint8_t FIFO_CFG_REG_VALUE  = 0x50;
constexpr uint8_t MODE_SPO2           = 0x02;  // Red + IR
constexpr uint32_t PPG_FULL_SCALE     = 262144;  // 18-bit ADC full scale

// ----------------------------------------------------------------------------
// Analog front end
// ----------------------------------------------------------------------------
constexpr int      ADC_BITS        = 12;
constexpr float    ADC_FULL_SCALE  = 4095.0f;
constexpr float    ADC_VREF        = 3.3f;
constexpr float    TCRT_OFFSET_V   = 1.70f;  // ambient-free offset (V_eff)
// ADS1115 PGA = +/-4.096 V -> 125 uV / LSB (covers the 0..3.3 V module output)
constexpr float    ADS1115_LSB_V   = 0.000125f;

// ----------------------------------------------------------------------------
// Feature extraction (section 6.5.5)
// ----------------------------------------------------------------------------
constexpr float MELANIN_SCALE   = 500.0f;   // M = 500*log10(IR/Red) - 6.45
constexpr float MELANIN_OFFSET  = 6.45f;
constexpr float MELANIN_MIN     = 0.0f;
constexpr float MELANIN_MAX     = 100.0f;
constexpr float SKIN_LOG_SCALE  = 2.30f;    // T = 2.30*ln(262144/DC_IR)
constexpr float SKIN_MIN_MM     = 0.80f;
constexpr float SKIN_MAX_MM     = 3.50f;
constexpr float RATIO_CLAMP_MIN = 0.50f;    // percent
constexpr float RATIO_CLAMP_MAX = 3.50f;    // percent

// ----------------------------------------------------------------------------
// Heartbeat detection / stability gate (section 6.6, Figure 4)
// ----------------------------------------------------------------------------
constexpr float HR_STABLE_MIN_BPM = 60.0f;
constexpr float HR_STABLE_MAX_BPM = 100.0f;
constexpr int   GATE_STABLE_BEATS = 3;      // consecutive stable heartbeats
constexpr float RR_TOLERANCE      = 0.10f;  // |RRi - RRi-1| <= 10% of RRi-1
constexpr uint32_t PEAK_REFRACTORY_US = 300000;  // 300 ms between peaks
constexpr float DC_EMA_ALPHA      = 0.04f;  // baseline tracker @ 100 Hz
constexpr float PEAK_THRESH_FRAC  = 0.50f;  // peak > min + frac * (max - min)
constexpr float MIN_AC_PP_COUNTS  = 500.0f; // ignore noise-level pulsation
constexpr float HR_FIXED_BPM      = 72.0f;  // prototype hold value (gate off)

// ----------------------------------------------------------------------------
// Six-variable MLR (section 6.4): BGL = w0 + w1*V + w2*R + w3*HR + w4*M + w5*T
// ----------------------------------------------------------------------------
constexpr float W0 = 58.4f;    // intercept
constexpr float W1 = 15.2f;    // V_tcrt_eff  [V]
constexpr float W2 = -12.5f;   // R_clamped   [%]
constexpr float W3 = 0.15f;    // HR          [bpm]
constexpr float W4 = 0.35f;    // M           [-]
constexpr float W5 = -1.40f;   // T_mm        [mm]

constexpr uint32_t SERIAL_BAUD = 115200;

#endif  // SS_CONFIG_H

// ---------------------------- max30102.h ----------------------------
// ============================================================================
// max30102.h : register-level MAX30102 driver (no third-party library).
// Written from the device datasheet register map; FIFO order in SpO2 mode is
// IR channel first, then Red channel (datasheet Figure 2).
// ============================================================================
#ifndef SS_MAX30102_H
#define SS_MAX30102_H

#include <Arduino.h>

class Max30102 {
 public:
  // Probes the part ID and applies the fixed operating state required by the
  // Unified Pipeline (LED current locked to 0x1F, 100 Hz output, 411 us / 18-bit).
  bool begin();

  void clearFifo();
  int  fifoAvailable();                       // samples waiting in the FIFO
  bool readSample(uint32_t &ir, uint32_t &red);  // one 6-byte FIFO sample
  uint8_t partId() const { return partId_; }

 private:
  bool writeReg(uint8_t reg, uint8_t value);
  bool readRegs(uint8_t reg, uint8_t *buf, uint8_t len);
  uint8_t partId_ = 0;
};

#endif  // SS_MAX30102_H

// ---------------------------- ads1115.h ----------------------------
// ============================================================================
// ads1115.h : minimal single-shot ADS1115 driver (further embodiment, claim 7).
// Only compiled into the signal path when SS_USE_ADS1115 == 1.
// ============================================================================
#ifndef SS_ADS1115_H
#define SS_ADS1115_H

#include <Arduino.h>

class Ads1115 {
 public:
  bool begin();                 // probe the device on the shared I2C bus
  bool readVolts(float &v);     // one single-shot AIN0 conversion, +/-4.096 V

 private:
  bool writeConfig(uint16_t cfg);
  bool readReg16(uint8_t reg, uint16_t &out);
};

#endif  // SS_ADS1115_H

// ---------------------------- tcrt5000.h ----------------------------
// ============================================================================
// tcrt5000.h : analog front end for the TCRT5000 reflective module.
// Selects the ESP32 internal 12-bit ADC (current prototype) or the external
// ADS1115 (further embodiment) at compile time.  The caller is responsible
// for the decoupled-polling guard windows around sampleVolts().
// ============================================================================
#ifndef SS_TCRT5000_H
#define SS_TCRT5000_H

#include <Arduino.h>

namespace tcrt {

void begin();
// One analog measurement, returned in volts.  No I2C traffic to the PPG
// sensor may be in flight while this runs (internal-ADC path).
float sampleVolts();
const char *backendName();

}  // namespace tcrt

#endif  // SS_TCRT5000_H

// ---------------------------- heartbeat.h ----------------------------
// ============================================================================
// heartbeat.h : online PPG peak detector + consecutive-stable-heartbeat gate
// (Figure 4, S130/S140; section 6.6).
//
// A heartbeat is "stable" when its instantaneous rate (60 / RR) lies inside
// 60..100 bpm and its RR interval agrees with the previous RR interval within
// RR_TOLERANCE.  The gate opens after GATE_STABLE_BEATS consecutive stable
// heartbeats; any unstable beat resets the chain.
// ============================================================================
#ifndef SS_HEARTBEAT_H
#define SS_HEARTBEAT_H

#include <Arduino.h>


class HeartbeatDetector {
 public:
  void reset();
  // Feed one IR sample (100 Hz).  tUs is the sample timestamp in microseconds.
  void feed(uint32_t ir, uint32_t tUs);

  int   consecutiveStable() const { return consecStable_; }
  bool  gatePassed() const { return consecStable_ >= GATE_STABLE_BEATS; }
  float meanStableHr() const;          // mean rate over the stable chain
  float lastHr() const { return lastHr_; }
  int   peaksSeen() const { return peaks_; }

 private:
  float dc_ = 0.0f;
  bool  dcInit_ = false;
  float acRing_[WINDOW_SAMPLES];
  int   ringPos_ = 0;
  int   ringCount_ = 0;
  float acPrev_ = 0.0f;
  float acPrev2_ = 0.0f;
  bool  havePrev_ = false;
  bool  havePrev2_ = false;

  uint32_t lastPeakUs_ = 0;
  uint32_t prevRrUs_ = 0;
  int   consecStable_ = 0;
  int   peaks_ = 0;
  float stableHrSum_ = 0.0f;
  int   stableHrCount_ = 0;
  float lastHr_ = 0.0f;
};

#endif  // SS_HEARTBEAT_H

// ---------------------------- glucose_model.h ----------------------------
// ============================================================================
// glucose_model.h : window statistics, tissue-compensated feature extraction
// and the six-variable MLR (sections 6.3 - 6.5.5).
// ============================================================================
#ifndef SS_GLUCOSE_MODEL_H
#define SS_GLUCOSE_MODEL_H

#include <Arduino.h>

// One decoupled acquisition tick: PPG FIFO sample + TCRT voltage.
struct Sample {
  uint32_t ir = 0;
  uint32_t red = 0;
  float    tcrtV = 0.0f;
};

struct Features {
  float dcRed = 0.0f;      // mean Red DC count
  float dcIr = 0.0f;       // mean IR DC count
  float acPp = 0.0f;       // IR max - min over the window
  float melanin = 0.0f;    // M, clamped 0..100
  float skinMm = 0.0f;     // T_mm, clamped 0.80..3.50
  float rRaw = 0.0f;       // AC/DC ratio, percent
  float rClamped = 0.0f;   // clamped 0.50..3.50 %
  float vRaw = 0.0f;       // mean TCRT voltage, V
  float vEff = 0.0f;       // vRaw + 1.70 V
  float hr = 0.0f;         // bpm
};

// Summarise a capture window.  Returns false if the window is too short or
// the DC levels are degenerate (no finger / sensor fault).
bool extractFeatures(const Sample *window, int count, float hr, Features &f);

// BGL = w0 + w1*V_eff + w2*R_clamped + w3*HR + w4*M + w5*T   [mg/dL]
float estimateBgl(const Features &f);

#endif  // SS_GLUCOSE_MODEL_H

// ---------------------------- max30102.cpp ----------------------------
// ============================================================================
// max30102.cpp : see max30102.h
// Register map (MAX30102 datasheet):
//   0x04 FIFO_WR_PTR   0x05 OVF_COUNTER   0x06 FIFO_RD_PTR   0x07 FIFO_DATA
//   0x08 FIFO_CONFIG   0x09 MODE_CONFIG   0x0A SPO2_CONFIG
//   0x0C LED1_PA       0x0D LED2_PA       0x11/0x12 MULTI_LED_CTRL (unused)
//   0xFF PART_ID       (0x15 for MAX30102)
// ============================================================================

#include <Wire.h>


namespace {
constexpr uint8_t REG_FIFO_WR_PTR   = 0x04;
constexpr uint8_t REG_OVF_COUNTER   = 0x05;
constexpr uint8_t REG_FIFO_RD_PTR   = 0x06;
constexpr uint8_t REG_FIFO_DATA     = 0x07;
constexpr uint8_t REG_FIFO_CONFIG   = 0x08;
constexpr uint8_t REG_MODE_CONFIG   = 0x09;
constexpr uint8_t REG_SPO2_CONFIG   = 0x0A;
constexpr uint8_t REG_LED1_PA       = 0x0C;
constexpr uint8_t REG_LED2_PA       = 0x0D;
constexpr uint8_t REG_MULTI_LED_1   = 0x11;
constexpr uint8_t REG_MULTI_LED_2   = 0x12;
constexpr uint8_t REG_INT_ENABLE_1  = 0x02;
constexpr uint8_t REG_INT_ENABLE_2  = 0x03;
constexpr uint8_t REG_PART_ID       = 0xFF;

constexpr uint8_t MODE_RESET_BIT    = 0x40;
constexpr uint8_t EXPECTED_PART_ID  = 0x15;
constexpr uint32_t SAMPLE_MASK      = 0x03FFFF;  // 18-bit payload
}  // namespace

bool Max30102::writeReg(uint8_t reg, uint8_t value) {
  Wire.beginTransmission(MAX30102_I2C_ADDR);
  Wire.write(reg);
  Wire.write(value);
  return Wire.endTransmission() == 0;
}

bool Max30102::readRegs(uint8_t reg, uint8_t *buf, uint8_t len) {
  Wire.beginTransmission(MAX30102_I2C_ADDR);
  Wire.write(reg);
  if (Wire.endTransmission(false) != 0) return false;  // repeated start
  if (Wire.requestFrom((int)MAX30102_I2C_ADDR, (int)len) != len) return false;
  for (uint8_t i = 0; i < len; ++i) buf[i] = Wire.read();
  return true;
}

bool Max30102::begin() {
  // Probe the part ID a few times: the sensor may still be powering up.
  for (int attempt = 0; attempt < 5; ++attempt) {
    if (readRegs(REG_PART_ID, &partId_, 1) && partId_ == EXPECTED_PART_ID) break;
    delay(20);
  }
  if (partId_ != EXPECTED_PART_ID) return false;

  // Soft reset, then wait for the RESET bit to self-clear.
  if (!writeReg(REG_MODE_CONFIG, MODE_RESET_BIT)) return false;
  uint32_t t0 = millis();
  uint8_t mode = MODE_RESET_BIT;
  while (mode & MODE_RESET_BIT) {
    if (millis() - t0 > 200) return false;
    delay(5);
    if (!readRegs(REG_MODE_CONFIG, &mode, 1)) return false;
  }

  // Datasheet-recommended all-zero FIFO clear: valid only here, while
  // conversions are stopped (after reset, before mode configuration).
  if (!writeReg(REG_FIFO_WR_PTR, 0x00)) return false;
  if (!writeReg(REG_OVF_COUNTER, 0x00)) return false;
  if (!writeReg(REG_FIFO_RD_PTR, 0x00)) return false;

  // Polling-only operation: no interrupts.
  if (!writeReg(REG_INT_ENABLE_1, 0x00)) return false;
  if (!writeReg(REG_INT_ENABLE_2, 0x00)) return false;

  // Fixed state mandated by the Unified Pipeline (section 6.5.1 / 6.5.5):
  // 4-sample averaging of the 400 Hz internal rate -> 100 Hz output,
  // FIFO rollover enabled, 4096 nA range, 411 us pulse width (18-bit).
  if (!writeReg(REG_FIFO_CONFIG, FIFO_CFG_REG_VALUE)) return false;
  if (!writeReg(REG_SPO2_CONFIG, SPO2_CTRL_REG_VALUE)) return false;
  if (!writeReg(REG_MODE_CONFIG, MODE_SPO2)) return false;

  // LED drive current locked to 0x1F on both LEDs so the PPG emitter cannot
  // optically saturate the co-located TCRT5000 (optical cross-interference).
  if (!writeReg(REG_LED1_PA, LED_PA_FIXED)) return false;
  if (!writeReg(REG_LED2_PA, LED_PA_FIXED)) return false;
  if (!writeReg(REG_MULTI_LED_1, 0x00)) return false;
  if (!writeReg(REG_MULTI_LED_2, 0x00)) return false;

  clearFifo();
  return true;
}

void Max30102::clearFifo() {
  // While the sensor is converting, only FIFO_RD_PTR may be written (the
  // write pointer is owned by the sensor).  "Clear" therefore means: advance
  // the read pointer to the current write pointer, and reset the overflow
  // counter.  Writing FIFO_WR_PTR = 0 here would be ignored and would leave
  // a stale, apparently-full FIFO.
  uint8_t wr = 0;
  if (!readRegs(REG_FIFO_WR_PTR, &wr, 1)) wr = 0;
  writeReg(REG_FIFO_RD_PTR, wr);
  writeReg(REG_OVF_COUNTER, 0x00);
}

int Max30102::fifoAvailable() {
  uint8_t ptr[3];
  if (!readRegs(REG_FIFO_WR_PTR, ptr, 3)) return 0;
  return (ptr[0] - ptr[2]) & 0x1F;  // 32-entry circular FIFO
}

bool Max30102::readSample(uint32_t &ir, uint32_t &red) {
  uint8_t raw[6];
  if (!readRegs(REG_FIFO_DATA, raw, 6)) return false;
  // SpO2-mode FIFO layout: bytes 0-2 = IR, bytes 3-5 = Red (18-bit each).
  ir  = ((uint32_t)raw[0] << 16 | (uint32_t)raw[1] << 8 | raw[2]) & SAMPLE_MASK;
  red = ((uint32_t)raw[3] << 16 | (uint32_t)raw[4] << 8 | raw[5]) & SAMPLE_MASK;
  return true;
}

// ---------------------------- ads1115.cpp ----------------------------
// ============================================================================
// ads1115.cpp : see ads1115.h
// Config word used (datasheet bit fields):
//   OS=1 (start single shot) | MUX=100 (AIN0 vs GND) | PGA=001 (+/-4.096 V)
//   MODE=1 (single shot)     | DR=111 (860 SPS)      | COMP_QUE=11 (disable)
//   -> 0xC3E3.  Conversion result is a signed 16-bit two's complement code.
// ============================================================================

#include <Wire.h>


namespace {
constexpr uint8_t REG_CONVERSION = 0x00;
constexpr uint8_t REG_CONFIG     = 0x01;
constexpr uint16_t CFG_SINGLE_AIN0 = 0xC3E3;
constexpr uint16_t OS_BIT          = 0x8000;
}  // namespace

bool Ads1115::writeConfig(uint16_t cfg) {
  Wire.beginTransmission(ADS1115_I2C_ADDR);
  Wire.write(REG_CONFIG);
  Wire.write((uint8_t)(cfg >> 8));
  Wire.write((uint8_t)(cfg & 0xFF));
  return Wire.endTransmission() == 0;
}

bool Ads1115::readReg16(uint8_t reg, uint16_t &out) {
  Wire.beginTransmission(ADS1115_I2C_ADDR);
  Wire.write(reg);
  if (Wire.endTransmission(false) != 0) return false;
  if (Wire.requestFrom((int)ADS1115_I2C_ADDR, 2) != 2) return false;
  out = ((uint16_t)Wire.read() << 8) | Wire.read();
  return true;
}

bool Ads1115::begin() {
  Wire.beginTransmission(ADS1115_I2C_ADDR);
  return Wire.endTransmission() == 0;
}

bool Ads1115::readVolts(float &v) {
  if (!writeConfig(CFG_SINGLE_AIN0)) return false;
  // At 860 SPS one conversion takes ~1.2 ms; poll the OS bit until complete.
  uint32_t t0 = micros();
  uint16_t cfg = 0;
  do {
    if (micros() - t0 > 5000) return false;
    if (!readReg16(REG_CONFIG, cfg)) return false;
  } while (!(cfg & OS_BIT));

  uint16_t raw = 0;
  if (!readReg16(REG_CONVERSION, raw)) return false;
  v = (int16_t)raw * ADS1115_LSB_V;
  return true;
}

// ---------------------------- tcrt5000.cpp ----------------------------
// ============================================================================
// tcrt5000.cpp : see tcrt5000.h
// ============================================================================


#if SS_USE_ADS1115
namespace {
Ads1115 extAdc;
}
#endif

namespace tcrt {

void begin() {
#if SS_USE_ADS1115
  // External 16-bit path: analog line never touches the ESP32 ADC.
  extAdc.begin();
#else
  // Internal path: GPIO 34 = ADC1 channel 6, 12-bit, 11 dB attenuation
  // (section 6.2.3).  GPIO 34 is input-only; no pull resistor exists.
  analogReadResolution(ADC_BITS);
#if defined(ADC_11db)
  analogSetAttenuation(ADC_11db);
#elif defined(ADC_12db)
  analogSetAttenuation(ADC_12db);  // esp32 core 3.x rename of ADC_11db
#endif
  pinMode(PIN_TCRT_AO, INPUT);
#endif
}

float sampleVolts() {
#if SS_USE_ADS1115
  float v = 0.0f;
  if (!extAdc.readVolts(v)) return -1.0f;  // caller treats negative as fault
  return v;
#else
  const int code = analogRead(PIN_TCRT_AO);
  return ((float)code / ADC_FULL_SCALE) * ADC_VREF;
#endif
}

const char *backendName() {
#if SS_USE_ADS1115
  return "ADS1115-16bit";
#else
  return "ESP32-ADC1-12bit";
#endif
}

}  // namespace tcrt

// ---------------------------- heartbeat.cpp ----------------------------
// ============================================================================
// heartbeat.cpp : see heartbeat.h
//
// Detection chain per sample:
//   1. slow EMA tracks the DC (tissue) level; ac = ir - dc
//   2. a 2 s rolling window of ac gives min/max -> adaptive peak threshold
//   3. a 3-point local maximum above the threshold, with a 300 ms refractory
//      period and a minimum pulsation amplitude, is declared a heartbeat
//   4. RR interval -> instantaneous HR -> stability test -> consecutive chain
// ============================================================================

#include <math.h>

void HeartbeatDetector::reset() {
  dc_ = 0.0f;
  dcInit_ = false;
  ringPos_ = 0;
  ringCount_ = 0;
  acPrev_ = acPrev2_ = 0.0f;
  havePrev_ = havePrev2_ = false;
  lastPeakUs_ = 0;
  prevRrUs_ = 0;
  consecStable_ = 0;
  peaks_ = 0;
  stableHrSum_ = 0.0f;
  stableHrCount_ = 0;
  lastHr_ = 0.0f;
}

float HeartbeatDetector::meanStableHr() const {
  if (stableHrCount_ == 0) return 0.0f;
  return stableHrSum_ / (float)stableHrCount_;
}

void HeartbeatDetector::feed(uint32_t ir, uint32_t tUs) {
  // 1. baseline (DC) tracker
  if (!dcInit_) {
    dc_ = (float)ir;
    dcInit_ = true;
  } else {
    dc_ += DC_EMA_ALPHA * ((float)ir - dc_);
  }
  const float ac = (float)ir - dc_;

  // 2. rolling 2 s window for the adaptive threshold
  acRing_[ringPos_] = ac;
  ringPos_ = (ringPos_ + 1) % WINDOW_SAMPLES;
  if (ringCount_ < WINDOW_SAMPLES) ++ringCount_;
  float lo = acRing_[0], hi = acRing_[0];
  for (int i = 1; i < ringCount_; ++i) {
    if (acRing_[i] < lo) lo = acRing_[i];
    if (acRing_[i] > hi) hi = acRing_[i];
  }
  const float pp = hi - lo;
  const float threshold = lo + PEAK_THRESH_FRAC * pp;

  // 3. local maximum at the previous sample (one-sample confirmation lag)
  if (havePrev_ && havePrev2_ && pp >= MIN_AC_PP_COUNTS &&
      acPrev_ > acPrev2_ && acPrev_ >= ac && acPrev_ > threshold) {
    const uint32_t peakUs = tUs - SAMPLE_PERIOD_US;  // centre sample instant
    const bool refractoryOk =
        lastPeakUs_ == 0 || (peakUs - lastPeakUs_) >= PEAK_REFRACTORY_US;
    if (refractoryOk) {
      if (lastPeakUs_ != 0) {
        const uint32_t rr = peakUs - lastPeakUs_;
        const float hr = 60000000.0f / (float)rr;
        const bool inRange =
            hr >= HR_STABLE_MIN_BPM && hr <= HR_STABLE_MAX_BPM;
        const bool consistent =
            prevRrUs_ == 0 ||
            fabsf((float)rr - (float)prevRrUs_) <= RR_TOLERANCE * (float)prevRrUs_;
        // 4. stability chain
        if (inRange && consistent) {
          ++consecStable_;
          stableHrSum_ += hr;
          ++stableHrCount_;
        } else {
          consecStable_ = 0;
          stableHrSum_ = 0.0f;
          stableHrCount_ = 0;
        }
        prevRrUs_ = rr;
        lastHr_ = hr;
      }
      lastPeakUs_ = peakUs;
      ++peaks_;
    }
  }

  acPrev2_ = acPrev_;
  acPrev_ = ac;
  havePrev2_ = havePrev_;
  havePrev_ = true;
}

// ---------------------------- glucose_model.cpp ----------------------------
// ============================================================================
// glucose_model.cpp : see glucose_model.h
// Formulas are exactly those of section 6.5.5:
//   M     = 500 * log10(DC_IR / DC_Red) - 6.45        clamped [0, 100]
//   T_mm  = 2.30 * ln(262144 / DC_IR)                 clamped [0.80, 3.50]
//   R_raw = (AC / DC_IR) * 100                        clamped [0.50, 3.50]
//   V_eff = V_raw + 1.70
// ============================================================================

#include <math.h>


namespace {
float clampf(float x, float lo, float hi) {
  if (x < lo) return lo;
  if (x > hi) return hi;
  return x;
}
}  // namespace

bool extractFeatures(const Sample *window, int count, float hr, Features &f) {
  if (count < WINDOW_SAMPLES) return false;

  uint64_t sumRed = 0, sumIr = 0;
  uint32_t irMin = UINT32_MAX, irMax = 0;
  double sumV = 0.0;
  for (int i = 0; i < count; ++i) {
    sumRed += window[i].red;
    sumIr += window[i].ir;
    if (window[i].ir < irMin) irMin = window[i].ir;
    if (window[i].ir > irMax) irMax = window[i].ir;
    sumV += window[i].tcrtV;
  }
  f.dcRed = (float)sumRed / (float)count;
  f.dcIr = (float)sumIr / (float)count;
  if (f.dcRed < 1.0f || f.dcIr < 1.0f) return false;  // degenerate window

  f.acPp = (float)(irMax - irMin);
  f.melanin = clampf(MELANIN_SCALE * log10f(f.dcIr / f.dcRed) - MELANIN_OFFSET,
                     MELANIN_MIN, MELANIN_MAX);
  f.skinMm = clampf(SKIN_LOG_SCALE * logf((float)PPG_FULL_SCALE / f.dcIr),
                    SKIN_MIN_MM, SKIN_MAX_MM);
  f.rRaw = (f.acPp / f.dcIr) * 100.0f;
  f.rClamped = clampf(f.rRaw, RATIO_CLAMP_MIN, RATIO_CLAMP_MAX);
  f.vRaw = (float)(sumV / (double)count);
  f.vEff = f.vRaw + TCRT_OFFSET_V;
  f.hr = hr;
  return true;
}

float estimateBgl(const Features &f) {
  return W0 + W1 * f.vEff + W2 * f.rClamped + W3 * f.hr + W4 * f.melanin +
         W5 * f.skinMm;
}

// ---------------------------- sugar_sense_unified.ino ----------------------------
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
