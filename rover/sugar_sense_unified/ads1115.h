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
