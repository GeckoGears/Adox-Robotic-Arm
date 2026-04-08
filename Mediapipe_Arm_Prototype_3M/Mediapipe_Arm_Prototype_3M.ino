#include <Servo.h>

Servo servoL;
Servo servoR;
Servo servoD; // depth angle servo

void setup() {
  Serial.begin(9600);
  servoL.attach(11);   // adjust pin numbers as needed
  servoR.attach(10);
  servoD.attach(6);    // third servo pin
  pinMode(13, OUTPUT);
  Serial.println("Arduino ready");
}

void loop() {
  if (!Serial.available()) return;

  String line = Serial.readStringUntil('\n');
  line.trim();
  if (line.length() == 0) return;

  // debug
  Serial.print("Received: ");
  Serial.println(line);

  // expecting:
  // angle1,angle2,gesture_code,right_depth,depth_diff,depth_angle,motion_angle
  int parts[7] = {0};
  int idx = 0;
  int start = 0;
  for (int i = 0; i < line.length() && idx < 7; i++) {
    if (line.charAt(i) == ',' || i == line.length() - 1) {
      int end = (line.charAt(i) == ',') ? i : i + 1;
      String token = line.substring(start, end);
      token.trim();
      parts[idx++] = token.toInt();
      start = i + 1;
    }
  }

  if (idx < 3) return; // at least angles must exist

  int angL = constrain(parts[0], 0, 180);
  int angR = constrain(parts[1], 0, 180);

  servoL.write(angL);
  servoR.write(angR);

  Serial.print("Mapped servos L=");
  Serial.print(angL);
  Serial.print(" R=");
  Serial.println(angR);

  // gesture LED
  int gesture = parts[2];
  digitalWrite(13, (gesture == 0) ? HIGH : LOW);

  // depth-angle on third servo
  if (idx >= 6) {
    int depthAngle = parts[5]; // depth_angle_deg
    // if this is in range -90..+90, remap to 0..180
    int depthServo = map(constrain(depthAngle, -90, 90), -90, 90, 0, 180);
    depthServo = constrain(depthServo, 0, 180);

    servoD.write(depthServo);
    Serial.print("depthAngle=");
    Serial.print(depthAngle);
    Serial.print(" -> servoD=");
    Serial.println(depthServo);
  }
  milis(10);
}