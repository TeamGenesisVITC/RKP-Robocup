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
