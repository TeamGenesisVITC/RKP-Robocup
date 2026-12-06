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
