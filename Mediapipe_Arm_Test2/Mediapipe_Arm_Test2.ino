#include <Servo.h>

Servo servoL;
Servo servoR;

void setup() {
  Serial.begin(9600);
  servoL.attach(11);   // adjust pin numbers as needed
  servoR.attach(10);
  Serial.println("Arduino ready");
  pinMode(13, OUTPUT);
}

void loop() {
  if (Serial.available()) {
    String line = Serial.readStringUntil('\n');

    // echo for debugging
    Serial.print("Received: ");
    Serial.println(line);

    int comma = line.indexOf(',');
    if (comma > 0) {
      int angL = line.substring(0, comma).toInt();
      int angR = line.substring(comma + 1).toInt();

      // constrain to valid range and move servos
      angL = constrain(angL, 0, 180);
      angR = constrain(angR, 0, 180);
      servoL.write(angL);
      servoR.write(angR);

      Serial.print("Mapped to servos L=");
      Serial.print(angL);
      Serial.print(" R=");
      Serial.println(angR);
    }
  } if (Serial.available()) {
  String data = Serial.readStringUntil('\n');
  int lastComma = data.lastIndexOf(',');
    if (lastComma > 0) {
      int gesture = data.substring(lastComma + 1).toInt();
      if (gesture == 0) { // Fist detected
        digitalWrite(13, HIGH);
      } else {
        digitalWrite(13, LOW);
      }
    }
}
}

