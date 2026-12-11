#include <Wire.h>
#include <hd44780.h>
#include <hd44780ioClass/hd44780_I2Cexp.h>
#include "lcd_config.h"

hd44780_I2Cexp lcd(LCD_I2C_ADDRESS);
char rows[LCD_ROWS][LCD_COLUMNS + 1];
char command[5 + LCD_ROWS * LCD_COLUMNS * 2 + 1];
uint8_t commandLength = 0;
bool discardCommand = false;
bool lcdReady = false;
bool lightOn = true;

// Custom character slots 1–6 match Python's BORDER_CHARACTERS mapping.
const uint8_t BORDER_GLYPHS[6][8] PROGMEM = {
  {0b00000, 0b00000, 0b00000, 0b00111, 0b00100, 0b00100, 0b00100, 0b00100}, // top left
  {0b00000, 0b00000, 0b00000, 0b11100, 0b00100, 0b00100, 0b00100, 0b00100}, // top right
  {0b00100, 0b00100, 0b00100, 0b00111, 0b00000, 0b00000, 0b00000, 0b00000}, // bottom left
  {0b00100, 0b00100, 0b00100, 0b11100, 0b00000, 0b00000, 0b00000, 0b00000}, // bottom right
  {0b00000, 0b00000, 0b00000, 0b11111, 0b00000, 0b00000, 0b00000, 0b00000}, // horizontal
  {0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100}, // vertical
};

void emptyRows() {
  for (uint8_t row = 0; row < LCD_ROWS; ++row) {
    memset(rows[row], ' ', LCD_COLUMNS);
    rows[row][LCD_COLUMNS] = '\0';
  }
}

void printReady() {
  if (!lcdReady) {
    const int status = lcd.begin(LCD_COLUMNS, LCD_ROWS);
    if (status != 0) {
      Serial.print(F("ERR LCD_INIT "));
      Serial.println(status);
      return;
    }
    for (uint8_t glyph_index = 0; glyph_index < 6; ++glyph_index) {
      const int glyph_status = lcd.createChar(glyph_index + 1, BORDER_GLYPHS[glyph_index]);
      if (glyph_status != 0) {
        Serial.print(F("ERR LCD_GLYPH_INIT "));
        Serial.println(glyph_status);
        return;
      }
    }
    lcdReady = true;
    lcd.backlight();
    lightOn = true;
    emptyRows();
  }
  Serial.print(F("READY LCD_SERIAL_2 "));
  Serial.print(LCD_COLUMNS);
  Serial.print(' ');
  Serial.print(LCD_ROWS);
  Serial.print(F(" 0x"));
  Serial.println(LCD_I2C_ADDRESS, HEX);
}

int hexDigit(char c) {
  if (c >= '0' && c <= '9') return c - '0';
  if (c >= 'a' && c <= 'f') return c - 'a' + 10;
  if (c >= 'A' && c <= 'F') return c - 'A' + 10;
  return -1;
}

void printState() {
  static const char hex[] = "0123456789ABCDEF";
  Serial.print(F("STATE "));
  Serial.print(lightOn ? '1' : '0');
  Serial.print(' ');
  for (uint8_t row = 0; row < LCD_ROWS; ++row) {
    for (uint8_t col = 0; col < LCD_COLUMNS; ++col) {
      const uint8_t value = rows[row][col];
      Serial.print(hex[value >> 4]);
      Serial.print(hex[value & 15]);
    }
  }
  Serial.println();
}

void handleCommand() {
  if (strcmp(command, "HELLO") == 0) {
    printReady();
    return;
  }
  if (!lcdReady) {
    Serial.println(F("ERR LCD_NOT_READY"));
    return;
  }
  if (strncmp(command, "TEXT ", 5) == 0) {
    if (strlen(command + 5) != LCD_ROWS * LCD_COLUMNS * 2) {
      Serial.println(F("ERR TEXT_LENGTH"));
      return;
    }
    char next[LCD_ROWS][LCD_COLUMNS];
    for (uint8_t index = 0; index < LCD_ROWS * LCD_COLUMNS; ++index) {
      const int high = hexDigit(command[5 + index * 2]);
      const int low = hexDigit(command[6 + index * 2]);
      const int value = high * 16 + low;
      if (high < 0 || low < 0 || !((value >= 32 && value <= 126) || (value >= 1 && value <= 6))) {
        Serial.println(F("ERR TEXT_ASCII"));
        return;
      }
      next[index / LCD_COLUMNS][index % LCD_COLUMNS] = value;
    }
    for (uint8_t row = 0; row < LCD_ROWS; ++row) {
      if (lcd.setCursor(0, row) != 0) {
        Serial.println(F("ERR LCD_WRITE"));
        return;
      }
      for (uint8_t col = 0; col < LCD_COLUMNS; ++col) {
        if (lcd.write(next[row][col]) != 1) {
          Serial.println(F("ERR LCD_WRITE"));
          return;
        }
      }
      memcpy(rows[row], next[row], LCD_COLUMNS);
    }
    Serial.println(F("OK TEXT"));
  } else if (strcmp(command, "CLEAR") == 0) {
    if (lcd.clear() != 0) {
      Serial.println(F("ERR LCD_CLEAR"));
      return;
    }
    emptyRows();
    Serial.println(F("OK CLEAR"));
  } else if (strcmp(command, "LIGHT 0") == 0 || strcmp(command, "LIGHT 1") == 0) {
    const bool enabled = command[6] == '1';
    const int status = enabled ? lcd.backlight() : lcd.noBacklight();
    if (status != 0) {
      Serial.println(F("ERR LCD_BACKLIGHT"));
      return;
    }
    lightOn = enabled;
    Serial.println(F("OK LIGHT"));
  } else if (strcmp(command, "STATUS") == 0) {
    printState();
  } else if (strcmp(command, "VERIFY") == 0) {
    // Read the LCD's actual display RAM through the backpack, rather than only
    // echoing the cached text. The HD44780 controller must support readback.
    for (uint8_t row = 0; row < LCD_ROWS; ++row) {
      if (lcd.setCursor(0, row) != 0) {
        Serial.println(F("ERR LCD_READ"));
        return;
      }
      for (uint8_t col = 0; col < LCD_COLUMNS; ++col) {
        if (lcd.read() != rows[row][col]) {
          Serial.println(F("ERR LCD_VERIFY"));
          return;
        }
      }
    }
    Serial.println(F("OK VERIFY"));
  } else if (strcmp(command, "PING") == 0) {
    Serial.println(F("OK PING"));
  } else {
    Serial.println(F("ERR UNKNOWN_COMMAND"));
  }
}

void setup() {
  Serial.begin(115200);
  Wire.begin();
  Wire.setWireTimeout(25000, true);
  emptyRows();
  printReady();
}

void loop() {
  while (Serial.available()) {
    const char c = Serial.read();
    if (c == '\r') continue;
    if (c == '\n') {
      command[commandLength] = '\0';
      if (discardCommand) Serial.println(F("ERR COMMAND_TOO_LONG"));
      else if (commandLength) handleCommand();
      commandLength = 0;
      discardCommand = false;
    } else if (!discardCommand) {
      if (commandLength < sizeof(command) - 1) command[commandLength++] = c;
      else discardCommand = true;
    }
  }
}
