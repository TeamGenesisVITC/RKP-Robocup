// ============================================================================
// max30102.h : register-level MAX30102 driver (no third-party library).
// Written from the device datasheet register map; FIFO order in SpO2 mode is
// IR channel first, then Red channel (datasheet Figure 2).
// ============================================================================
#ifndef SS_MAX30102_H
#define SS_MAX30102_H

#include <Arduino.h>

class Max30102 {
 public:
  // Probes the part ID and applies the fixed operating state required by the
  // Unified Pipeline (LED current locked to 0x1F, 100 Hz output, 411 us / 18-bit).
  bool begin();

  void clearFifo();
  int  fifoAvailable();                       // samples waiting in the FIFO
  bool readSample(uint32_t &ir, uint32_t &red);  // one 6-byte FIFO sample
  uint8_t partId() const { return partId_; }

 private:
  bool writeReg(uint8_t reg, uint8_t value);
  bool readRegs(uint8_t reg, uint8_t *buf, uint8_t len);
  uint8_t partId_ = 0;
};

#endif  // SS_MAX30102_H
