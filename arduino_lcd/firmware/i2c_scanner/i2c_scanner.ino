#include <Wire.h>

void setup() {
  Serial.begin(115200);
  Wire.begin();
  Wire.setWireTimeout(25000, true);
}

void loop() {
  unsigned int found = 0;
  Serial.println(F("SCAN_BEGIN"));
  for (uint8_t address = 1; address < 127; ++address) {
    Wire.beginTransmission(address);
    const uint8_t status = Wire.endTransmission();
    if (status == 0) {
      Serial.print(F("I2C 0x"));
      if (address < 16) Serial.print('0');
      Serial.println(address, HEX);
      ++found;
    } else if (status == 4 || status == 5) {
      Serial.print(F("I2C_ERROR "));
      Serial.println(status);
    }
  }
  Serial.print(F("SCAN_DONE "));
  Serial.println(found);
  delay(3000);
}
