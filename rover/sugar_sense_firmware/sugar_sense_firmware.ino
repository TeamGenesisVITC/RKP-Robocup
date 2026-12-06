/*
  Sugar Sense - research acquisition firmware for the ESP32.

  Fresh implementation based on the wiring and acquisition diagrams.
  This sketch records optical/reflective sensor data only. It deliberately
  does not calculate or display a blood-glucose value.

  Target wiring: Figure 7 and section 6.2.3 of the specification.
  MAX30102 SDA -> GPIO32, SCL -> GPIO33
  TCRT5000 A0  -> GPIO34 (ADC1)
  Push button  -> GPIO27 to GND (internal pull-up)
*/

#include <Arduino.h>
#include <Wire.h>
#include <Adafruit_MAX30105.h>
#include <math.h>

#ifndef SUGAR_SENSE_SDA_PIN
#define SUGAR_SENSE_SDA_PIN 32
#endif

#ifndef SUGAR_SENSE_SCL_PIN
#define SUGAR_SENSE_SCL_PIN 33
#endif

#ifndef SUGAR_SENSE_TCRT_PIN
#define SUGAR_SENSE_TCRT_PIN 34
#endif

#ifndef SUGAR_SENSE_BUTTON_PIN
#define SUGAR_SENSE_BUTTON_PIN 27
#endif

namespace {

constexpr uint32_t kSerialBaud = 115200;
constexpr uint8_t kPpgLedCurrent = 0x1F;
constexpr uint8_t kPpgSampleAverage = 4;
constexpr uint8_t kPpgLedModeRedAndIr = 2;
constexpr int kPpgSampleRateHz = 400;
constexpr int kPpgPulseWidthUs = 411;
constexpr int kPpgAdcRangeNa = 4096;

// 400 Hz sensor sampling with four-sample averaging gives about 100 FIFO
// samples per second. A six-second window allows the gate to examine several
// beats; a two-second window is too short to establish three stable intervals
// at the lower end of the document's assumed 60-100 bpm range.
constexpr uint16_t kOutputSampleRateHz = 100;
constexpr uint16_t kWindowSeconds = 6;
constexpr size_t kWindowSamples =
    static_cast<size_t>(kOutputSampleRateHz) * kWindowSeconds;

constexpr uint32_t kFingerThreshold = 30000;
constexpr uint8_t kStableFingerSamples = 50;  // about 0.5 s at 100 Hz
constexpr uint32_t kFingerWaitTimeoutMs = 10000;
constexpr uint32_t kContactSettlingMs = 2500;
constexpr uint32_t kAcquisitionTimeoutMs = 14000;
constexpr uint8_t kFingerLossSamples = 5;

// The document assumes stable beats between 60 and 100 bpm. These are
// research-quality rejection thresholds, not a clinically validated detector.
constexpr float kMinimumAcceptedBpm = 60.0f;
constexpr float kMaximumAcceptedBpm = 100.0f;
constexpr float kMaximumIntervalSpread = 0.15f;
constexpr uint8_t kRequiredStableIntervals = 3;
constexpr size_t kMaximumPeaks = 16;
constexpr size_t kMinimumPeakSeparationSamples = 40;
constexpr size_t kPulseBaselineWarmupSamples = 50;

Adafruit_MAX30105 ppg;
uint32_t redSamples[kWindowSamples];
uint32_t irSamples[kWindowSamples];
uint16_t tcrtRawSamples[kWindowSamples];
uint16_t tcrtMilliVoltSamples[kWindowSamples];
float pulseSignal[kWindowSamples];
uint32_t measurementId = 0;

struct WindowSummary {
  float redDcCounts = 0.0f;
  float irDcCounts = 0.0f;
  float tcrtAdcMean = 0.0f;
  float tcrtMilliVoltMean = 0.0f;
  float irWindowRangePct = 0.0f;
  float irDcOverRedDc = 0.0f;
};

struct HeartbeatGate {
  bool accepted = false;
  float bpm = NAN;
  uint8_t stableIntervals = 0;
};

void drainPpgFifo() {
  ppg.check();
  while (ppg.available()) {
    ppg.nextSample();
  }
}

void waitForButtonPress() {
  for (;;) {
    drainPpgFifo();

    if (digitalRead(SUGAR_SENSE_BUTTON_PIN) == LOW) {
      delay(40);  // debounce
      if (digitalRead(SUGAR_SENSE_BUTTON_PIN) == LOW) {
        // Match the diagram: one scan per press, after the button is released.
        while (digitalRead(SUGAR_SENSE_BUTTON_PIN) == LOW) {
          drainPpgFifo();
          delay(2);
        }
        delay(40);
        return;
      }
    }

    delay(3);
  }
}

bool waitForStableFinger() {
  const uint32_t startedAt = millis();
  uint8_t consecutiveSamples = 0;

  while (static_cast<uint32_t>(millis() - startedAt) <
         kFingerWaitTimeoutMs) {
    ppg.check();
    while (ppg.available()) {
      const uint32_t ir = ppg.getIR();
      ppg.nextSample();

      if (ir >= kFingerThreshold) {
        if (consecutiveSamples < kStableFingerSamples) {
          ++consecutiveSamples;
        }
        if (consecutiveSamples >= kStableFingerSamples) {
          return true;
        }
      } else {
        consecutiveSamples = 0;
      }
    }
    delay(1);
  }

  return false;
}

void settleContactAndDrainFifo() {
  const uint32_t startedAt = millis();
  while (static_cast<uint32_t>(millis() - startedAt) <
         kContactSettlingMs) {
    drainPpgFifo();
    delay(1);
  }
}

bool collectWindow(const char **failureReason) {
  size_t count = 0;
  uint8_t consecutiveLowIrSamples = 0;
  const uint32_t startedAt = millis();

  ppg.clearFIFO();

  while (count < kWindowSamples &&
         static_cast<uint32_t>(millis() - startedAt) <
             kAcquisitionTimeoutMs) {
    ppg.check();

    while (ppg.available() && count < kWindowSamples) {
      const uint32_t red = ppg.getRed();
      const uint32_t ir = ppg.getIR();
      ppg.nextSample();

      if (ir < kFingerThreshold) {
        if (++consecutiveLowIrSamples >= kFingerLossSamples) {
          *failureReason = "FINGER_REMOVED";
          return false;
        }
      } else {
        consecutiveLowIrSamples = 0;
      }

      // Keep the digital PPG bus transaction and reflective ADC conversion
      // sequential. The analog sample is taken after the FIFO sample is read.
      const int rawAdc = analogRead(SUGAR_SENSE_TCRT_PIN);
      const int milliVolts = analogReadMilliVolts(SUGAR_SENSE_TCRT_PIN);

      redSamples[count] = red;
      irSamples[count] = ir;
      tcrtRawSamples[count] = static_cast<uint16_t>(rawAdc);
      tcrtMilliVoltSamples[count] = static_cast<uint16_t>(milliVolts);
      ++count;
    }

    delay(1);
  }

  if (count != kWindowSamples) {
    *failureReason = "SENSOR_TIMEOUT";
    return false;
  }

  return true;
}

WindowSummary summarizeWindow() {
  uint64_t redTotal = 0;
  uint64_t irTotal = 0;
  uint64_t tcrtRawTotal = 0;
  uint64_t tcrtMilliVoltTotal = 0;
  uint32_t minimumIr = UINT32_MAX;
  uint32_t maximumIr = 0;

  for (size_t i = 0; i < kWindowSamples; ++i) {
    redTotal += redSamples[i];
    irTotal += irSamples[i];
    tcrtRawTotal += tcrtRawSamples[i];
    tcrtMilliVoltTotal += tcrtMilliVoltSamples[i];

    if (irSamples[i] < minimumIr) {
      minimumIr = irSamples[i];
    }
    if (irSamples[i] > maximumIr) {
      maximumIr = irSamples[i];
    }
  }

  WindowSummary summary;
  const float sampleCount = static_cast<float>(kWindowSamples);
  summary.redDcCounts = static_cast<float>(redTotal) / sampleCount;
  summary.irDcCounts = static_cast<float>(irTotal) / sampleCount;
  summary.tcrtAdcMean = static_cast<float>(tcrtRawTotal) / sampleCount;
  summary.tcrtMilliVoltMean =
      static_cast<float>(tcrtMilliVoltTotal) / sampleCount;

  if (summary.irDcCounts > 0.0f) {
    summary.irWindowRangePct =
        100.0f * static_cast<float>(maximumIr - minimumIr) /
        summary.irDcCounts;
  }
  if (summary.redDcCounts > 0.0f) {
    summary.irDcOverRedDc = summary.irDcCounts / summary.redDcCounts;
  }

  return summary;
}

HeartbeatGate evaluateHeartbeatGate(float meanIr) {
  HeartbeatGate result;
  if (meanIr <= 0.0f) {
    return result;
  }

  // Remove slow baseline drift before finding candidate pulse peaks.
  float baseline = static_cast<float>(irSamples[0]);
  constexpr float kBaselineAlpha = 0.01f;
  for (size_t i = 0; i < kWindowSamples; ++i) {
    const float sample = static_cast<float>(irSamples[i]);
    baseline += kBaselineAlpha * (sample - baseline);
    pulseSignal[i] = sample - baseline;
  }

  const float minimumPulseHeight =
      (meanIr * 0.0015f > 20.0f) ? meanIr * 0.0015f : 20.0f;
  size_t peakLocations[kMaximumPeaks];
  float peakHeights[kMaximumPeaks];
  size_t peakCount = 0;

  for (size_t i = 1; i + 1 < kWindowSamples; ++i) {
    if (i < kPulseBaselineWarmupSamples ||
        pulseSignal[i] < minimumPulseHeight ||
        pulseSignal[i] < pulseSignal[i - 1] ||
        pulseSignal[i] <= pulseSignal[i + 1]) {
      continue;
    }

    if (peakCount == 0 ||
        i - peakLocations[peakCount - 1] >=
            kMinimumPeakSeparationSamples) {
      if (peakCount < kMaximumPeaks) {
        peakLocations[peakCount] = i;
        peakHeights[peakCount] = pulseSignal[i];
        ++peakCount;
      }
    } else if (pulseSignal[i] > peakHeights[peakCount - 1]) {
      // Within the refractory interval, retain the stronger local maximum.
      peakLocations[peakCount - 1] = i;
      peakHeights[peakCount - 1] = pulseSignal[i];
    }
  }

  if (peakCount < kRequiredStableIntervals + 1) {
    return result;
  }

  float intervalBpm[kMaximumPeaks - 1];
  const size_t intervalCount = peakCount - 1;
  for (size_t i = 0; i < intervalCount; ++i) {
    const size_t intervalSamples =
        peakLocations[i + 1] - peakLocations[i];
    intervalBpm[i] =
        60.0f * static_cast<float>(kOutputSampleRateHz) /
        static_cast<float>(intervalSamples);
  }

  // Require three adjacent intervals in the document's assumed range and
  // limit their spread to reject an obviously unstable waveform.
  for (size_t start = 0;
       start + kRequiredStableIntervals <= intervalCount;
       ++start) {
    float sum = 0.0f;
    float minimumBpm = INFINITY;
    float maximumBpm = 0.0f;
    bool inRange = true;

    for (size_t j = 0; j < kRequiredStableIntervals; ++j) {
      const float bpm = intervalBpm[start + j];
      if (bpm < kMinimumAcceptedBpm || bpm > kMaximumAcceptedBpm) {
        inRange = false;
        break;
      }
      sum += bpm;
      if (bpm < minimumBpm) {
        minimumBpm = bpm;
      }
      if (bpm > maximumBpm) {
        maximumBpm = bpm;
      }
    }

    if (!inRange) {
      continue;
    }

    const float meanBpm =
        sum / static_cast<float>(kRequiredStableIntervals);
    if (maximumBpm - minimumBpm <= meanBpm * kMaximumIntervalSpread) {
      result.accepted = true;
      result.bpm = meanBpm;
      result.stableIntervals = kRequiredStableIntervals;
      return result;
    }
  }

  return result;
}

void printFailureRow(uint32_t id, const char *status) {
  Serial.printf(
      "[CSV_ROW],%lu,%s,NA,NA,NA,NA,NA,NA,NA,0,NA\n",
      static_cast<unsigned long>(id), status);
}

void printMeasurementRow(uint32_t id,
                         const char *status,
                         const WindowSummary &summary,
                         const HeartbeatGate &gate) {
  Serial.printf("[CSV_ROW],%lu,%s,%.1f,%.1f,%.1f,%.1f,%.4f,%.6f,",
                static_cast<unsigned long>(id),
                status,
                summary.redDcCounts,
                summary.irDcCounts,
                summary.tcrtAdcMean,
                summary.tcrtMilliVoltMean,
                summary.irWindowRangePct,
                summary.irDcOverRedDc);

  if (gate.accepted) {
    Serial.printf("%.1f", gate.bpm);
  } else {
    Serial.print("NA");
  }
  Serial.printf(",%u,NA\n", static_cast<unsigned>(gate.stableIntervals));
}

void runMeasurement() {
  ++measurementId;
  Serial.printf("\n[SCAN] Measurement %lu requested.\n",
                static_cast<unsigned long>(measurementId));

  if (!waitForStableFinger()) {
    Serial.println("[SCAN] No stable finger signal; scan rejected.");
    printFailureRow(measurementId, "FINGER_NOT_DETECTED");
    return;
  }

  Serial.println("[SCAN] Contact settling (2.5 s)...");
  settleContactAndDrainFifo();

  Serial.println("[SCAN] Capturing six-second research window...");
  const char *failureReason = "SENSOR_TIMEOUT";
  if (!collectWindow(&failureReason)) {
    Serial.printf("[SCAN] Acquisition failed: %s\n", failureReason);
    printFailureRow(measurementId, failureReason);
    return;
  }

  const WindowSummary summary = summarizeWindow();
  const HeartbeatGate gate = evaluateHeartbeatGate(summary.irDcCounts);
  const char *status =
      gate.accepted ? "GATE_PASS_RESEARCH_ONLY" : "GATE_REJECTED";

  printMeasurementRow(measurementId, status, summary, gate);

  Serial.printf("[SCAN] PPG IR range: %.4f%%; IR/DC ratio: %.6f\n",
                summary.irWindowRangePct,
                summary.irDcOverRedDc);
  if (gate.accepted) {
    Serial.printf("[SCAN] Stable pulse gate passed (%.1f bpm).\n", gate.bpm);
  } else {
    Serial.println("[SCAN] Stable pulse gate failed; no estimate is produced.");
  }
  Serial.println(
      "[SCAN] Glucose estimate: NOT AVAILABLE (no validated calibration).");
}

}  // namespace

void setup() {
  Serial.begin(kSerialBaud);
  delay(250);

  pinMode(SUGAR_SENSE_BUTTON_PIN, INPUT_PULLUP);
  analogReadResolution(12);
  analogSetPinAttenuation(SUGAR_SENSE_TCRT_PIN, ADC_11db);

  Wire.begin(SUGAR_SENSE_SDA_PIN, SUGAR_SENSE_SCL_PIN, 400000);
  if (!ppg.begin(Wire, I2C_SPEED_FAST)) {
    Serial.println("[ERROR] MAX30102 not found on I2C.");
    while (true) {
      delay(1000);
    }
  }

  // Red + IR only, fixed LED drive, 400 Hz sampling, four-sample averaging,
  // 411 us pulse width, and 4096 nA ADC range (as in the prototype spec).
  ppg.setup(kPpgLedCurrent,
            kPpgSampleAverage,
            kPpgLedModeRedAndIr,
            kPpgSampleRateHz,
            kPpgPulseWidthUs,
            kPpgAdcRangeNa);
  ppg.setPulseAmplitudeRed(kPpgLedCurrent);
  ppg.setPulseAmplitudeIR(kPpgLedCurrent);
  ppg.clearFIFO();

  Serial.println("\nSugar Sense research acquisition firmware");
  Serial.println("Not a blood-glucose meter; do not use for medical decisions.");
  Serial.println(
      "[CSV_HEADER],measurement_id,status,red_dc_counts,ir_dc_counts,"
      "tcrt_adc_mean_raw,tcrt_mean_mV,ir_window_range_pct,"
      "ir_dc_over_red_dc,heart_rate_bpm,stable_intervals,"
      "glucose_estimate_mg_dL");
  Serial.println("[READY] Place finger, then press and release the button.");
}

void loop() {
  waitForButtonPress();
  runMeasurement();
}
