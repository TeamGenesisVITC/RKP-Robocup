// ============================================================================
// max30102.cpp : see max30102.h
// Register map (MAX30102 datasheet):
//   0x04 FIFO_WR_PTR   0x05 OVF_COUNTER   0x06 FIFO_RD_PTR   0x07 FIFO_DATA
//   0x08 FIFO_CONFIG   0x09 MODE_CONFIG   0x0A SPO2_CONFIG
//   0x0C LED1_PA       0x0D LED2_PA       0x11/0x12 MULTI_LED_CTRL (unused)
//   0xFF PART_ID       (0x15 for MAX30102)
// ============================================================================
#include "max30102.h"

#include <Wire.h>

#include "config.h"

namespace {
constexpr uint8_t REG_FIFO_WR_PTR   = 0x04;
constexpr uint8_t REG_OVF_COUNTER   = 0x05;
constexpr uint8_t REG_FIFO_RD_PTR   = 0x06;
constexpr uint8_t REG_FIFO_DATA     = 0x07;
constexpr uint8_t REG_FIFO_CONFIG   = 0x08;
constexpr uint8_t REG_MODE_CONFIG   = 0x09;
constexpr uint8_t REG_SPO2_CONFIG   = 0x0A;
constexpr uint8_t REG_LED1_PA       = 0x0C;
constexpr uint8_t REG_LED2_PA       = 0x0D;
constexpr uint8_t REG_MULTI_LED_1   = 0x11;
constexpr uint8_t REG_MULTI_LED_2   = 0x12;
constexpr uint8_t REG_INT_ENABLE_1  = 0x02;
constexpr uint8_t REG_INT_ENABLE_2  = 0x03;
constexpr uint8_t REG_PART_ID       = 0xFF;

constexpr uint8_t MODE_RESET_BIT    = 0x40;
constexpr uint8_t EXPECTED_PART_ID  = 0x15;
constexpr uint32_t SAMPLE_MASK      = 0x03FFFF;  // 18-bit payload
}  // namespace

bool Max30102::writeReg(uint8_t reg, uint8_t value) {
  Wire.beginTransmission(MAX30102_I2C_ADDR);
  Wire.write(reg);
  Wire.write(value);
  return Wire.endTransmission() == 0;
}

bool Max30102::readRegs(uint8_t reg, uint8_t *buf, uint8_t len) {
  Wire.beginTransmission(MAX30102_I2C_ADDR);
  Wire.write(reg);
  if (Wire.endTransmission(false) != 0) return false;  // repeated start
  if (Wire.requestFrom((int)MAX30102_I2C_ADDR, (int)len) != len) return false;
  for (uint8_t i = 0; i < len; ++i) buf[i] = Wire.read();
  return true;
}

bool Max30102::begin() {
  // Probe the part ID a few times: the sensor may still be powering up.
  for (int attempt = 0; attempt < 5; ++attempt) {
    if (readRegs(REG_PART_ID, &partId_, 1) && partId_ == EXPECTED_PART_ID) break;
    delay(20);
  }
  if (partId_ != EXPECTED_PART_ID) return false;

  // Soft reset, then wait for the RESET bit to self-clear.
  if (!writeReg(REG_MODE_CONFIG, MODE_RESET_BIT)) return false;
  uint32_t t0 = millis();
  uint8_t mode = MODE_RESET_BIT;
  while (mode & MODE_RESET_BIT) {
    if (millis() - t0 > 200) return false;
    delay(5);
    if (!readRegs(REG_MODE_CONFIG, &mode, 1)) return false;
  }

  // Datasheet-recommended all-zero FIFO clear: valid only here, while
  // conversions are stopped (after reset, before mode configuration).
  if (!writeReg(REG_FIFO_WR_PTR, 0x00)) return false;
  if (!writeReg(REG_OVF_COUNTER, 0x00)) return false;
  if (!writeReg(REG_FIFO_RD_PTR, 0x00)) return false;

  // Polling-only operation: no interrupts.
  if (!writeReg(REG_INT_ENABLE_1, 0x00)) return false;
  if (!writeReg(REG_INT_ENABLE_2, 0x00)) return false;

  // Fixed state mandated by the Unified Pipeline (section 6.5.1 / 6.5.5):
  // 4-sample averaging of the 400 Hz internal rate -> 100 Hz output,
  // FIFO rollover enabled, 4096 nA range, 411 us pulse width (18-bit).
  if (!writeReg(REG_FIFO_CONFIG, FIFO_CFG_REG_VALUE)) return false;
  if (!writeReg(REG_SPO2_CONFIG, SPO2_CTRL_REG_VALUE)) return false;
  if (!writeReg(REG_MODE_CONFIG, MODE_SPO2)) return false;

  // LED drive current locked to 0x1F on both LEDs so the PPG emitter cannot
  // optically saturate the co-located TCRT5000 (optical cross-interference).
  if (!writeReg(REG_LED1_PA, LED_PA_FIXED)) return false;
  if (!writeReg(REG_LED2_PA, LED_PA_FIXED)) return false;
  if (!writeReg(REG_MULTI_LED_1, 0x00)) return false;
  if (!writeReg(REG_MULTI_LED_2, 0x00)) return false;

  clearFifo();
  return true;
}

void Max30102::clearFifo() {
  // While the sensor is converting, only FIFO_RD_PTR may be written (the
  // write pointer is owned by the sensor).  "Clear" therefore means: advance
  // the read pointer to the current write pointer, and reset the overflow
  // counter.  Writing FIFO_WR_PTR = 0 here would be ignored and would leave
  // a stale, apparently-full FIFO.
  uint8_t wr = 0;
  if (!readRegs(REG_FIFO_WR_PTR, &wr, 1)) wr = 0;
  writeReg(REG_FIFO_RD_PTR, wr);
  writeReg(REG_OVF_COUNTER, 0x00);
}

int Max30102::fifoAvailable() {
  uint8_t ptr[3];
  if (!readRegs(REG_FIFO_WR_PTR, ptr, 3)) return 0;
  return (ptr[0] - ptr[2]) & 0x1F;  // 32-entry circular FIFO
}

bool Max30102::readSample(uint32_t &ir, uint32_t &red) {
  uint8_t raw[6];
  if (!readRegs(REG_FIFO_DATA, raw, 6)) return false;
  // SpO2-mode FIFO layout: bytes 0-2 = IR, bytes 3-5 = Red (18-bit each).
  ir  = ((uint32_t)raw[0] << 16 | (uint32_t)raw[1] << 8 | raw[2]) & SAMPLE_MASK;
  red = ((uint32_t)raw[3] << 16 | (uint32_t)raw[4] << 8 | raw[5]) & SAMPLE_MASK;
  return true;
}
