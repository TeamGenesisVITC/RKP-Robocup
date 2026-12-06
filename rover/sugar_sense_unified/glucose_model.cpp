// ============================================================================
// glucose_model.cpp : see glucose_model.h
// Formulas are exactly those of section 6.5.5:
//   M     = 500 * log10(DC_IR / DC_Red) - 6.45        clamped [0, 100]
//   T_mm  = 2.30 * ln(262144 / DC_IR)                 clamped [0.80, 3.50]
//   R_raw = (AC / DC_IR) * 100                        clamped [0.50, 3.50]
//   V_eff = V_raw + 1.70
// ============================================================================
#include "glucose_model.h"

#include <math.h>

#include "config.h"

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
