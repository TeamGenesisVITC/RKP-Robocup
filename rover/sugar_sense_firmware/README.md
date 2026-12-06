# Sugar Sense research acquisition firmware

This is a fresh Arduino-style ESP32 sketch derived from the document's wiring
and acquisition diagrams. It reads the MAX30102, samples the TCRT5000 analog
output after each PPG FIFO read, waits for a stable finger signal, and writes
tagged research data to the serial port.

It intentionally **does not estimate blood glucose**. The specification lists
prototype coefficients but says the available data cover only about 86–103
mg/dL and that the subject count, reference device, and fitting procedure are
incomplete. It also calls the model “six-variable,” while the displayed
equation has an intercept and five inputs; the heart rate is held at 72 bpm in
the current prototype, and the skin-thickness derivation differs between
sections. There is no validated calibration dataset or validated mapping from
these optical readings to melanin or skin thickness. This firmware must not be
used to diagnose, monitor, or make treatment decisions about diabetes.

## Wiring used by this sketch

The sketch follows Figure 7 and section 6.2.3:

| Module | ESP32 connection |
|---|---|
| MAX30102 SDA | GPIO 32 |
| MAX30102 SCL | GPIO 33 |
| MAX30102 VIN/VCC | 3.3 V, subject to the breakout board's specifications |
| MAX30102 GND | GND |
| TCRT5000 A0 | GPIO 34 |
| TCRT5000 VCC | 3.3 V, as shown in the diagram |
| TCRT5000 GND | GND |
| TCRT5000 D0 | Not connected |
| Push button | GPIO 27 to GND; the sketch enables the internal pull-up |

Use a common ground. **Do not let the TCRT5000 A0 signal exceed the ESP32's
allowed input voltage.** Some TCRT5000 modules are powered from 5 V and may
produce an output unsafe for GPIO34; use the 3.3 V arrangement in the diagram
or an appropriate level-shifting circuit.

The document contains a conflicting circuit drawing showing SDA GPIO21, SCL
GPIO22, and button GPIO4. This sketch follows Figure 7 / section 6.2.3 instead.
If the physical wiring uses the other pin set, change the four
`SUGAR_SENSE_*_PIN` definitions near the top of the sketch. Do not connect both
pin configurations at once.

The ADS1115 is not used: it is described as a further embodiment and is absent
from the current-prototype pin diagram.

## Build and run

1. Install the ESP32 board support package in Arduino IDE.
2. Install **Adafruit MAX30105** from Library Manager (including any prompted
   dependencies).
3. Open `sugar_sense_firmware.ino`, select the ESP32 board, and upload.
4. Open Serial Monitor at **115200 baud**.
5. Place a finger over the sensing area and press/release the button.

The sketch sets the MAX30102 Red and IR LED drive registers to `0x1F`, uses
400 Hz sampling with four-sample averaging (about 100 samples/s), waits 2.5 s
for contact settling, then records a six-second window. A six-second window is
used because a two-second window cannot reliably contain three stable beat
intervals near 60 bpm. TCRT5000 ADC readings are taken sequentially after the
PPG FIFO reads, not during the I2C transaction.

The pulse detector and its 60–100 bpm stability gate are experimental signal
quality checks only. They are not validated heart-rate or glucose algorithms.
The MAX30102 is configured with fixed LED current here; the settling delay
should not be interpreted as proof that an internal AGC has settled.

## Serial data

Each measurement emits a `[CSV_ROW]` line. The final
`glucose_estimate_mg_dL` field is always `NA`. The other derived fields are
research features, not clinically meaningful measurements:

- Red and IR DC counts are window averages.
- `ir_window_range_pct` is the IR max-to-min range divided by mean IR.
- `ir_dc_over_red_dc` is a raw ratio; it is not reported as a melanin index.
- TCRT5000 values are ADC raw counts and ESP32-reported millivolts; they are
  not converted to skin thickness.

The fixed `+1.70 V` offset and the patent's example regression coefficients
are deliberately omitted. Those values require independent calibration and
validation before they could be used even as a research estimator.
