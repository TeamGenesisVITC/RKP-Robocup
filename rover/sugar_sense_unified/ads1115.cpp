// ============================================================================
// ads1115.cpp : see ads1115.h
// Config word used (datasheet bit fields):
//   OS=1 (start single shot) | MUX=100 (AIN0 vs GND) | PGA=001 (+/-4.096 V)
//   MODE=1 (single shot)     | DR=111 (860 SPS)      | COMP_QUE=11 (disable)
//   -> 0xC3E3.  Conversion result is a signed 16-bit two's complement code.
// ============================================================================
#include "ads1115.h"

#include <Wire.h>

#include "config.h"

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
