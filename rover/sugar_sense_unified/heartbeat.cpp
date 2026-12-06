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
#include "heartbeat.h"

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
