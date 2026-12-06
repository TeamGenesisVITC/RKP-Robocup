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
