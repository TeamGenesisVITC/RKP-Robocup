// ============================================================================
// tcrt5000.cpp : see tcrt5000.h
// ============================================================================
#include "tcrt5000.h"

#include "config.h"

#if SS_USE_ADS1115
#include "ads1115.h"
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
