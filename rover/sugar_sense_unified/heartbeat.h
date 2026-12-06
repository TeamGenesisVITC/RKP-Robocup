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

#include "config.h"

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
