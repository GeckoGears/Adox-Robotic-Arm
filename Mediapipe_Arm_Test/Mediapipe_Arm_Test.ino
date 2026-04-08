int angle;

void setup() {
  Serial.begin(9600);
}

void loop() {

  if (Serial.available() > 0) {

    angle = Serial.parseInt();

    Serial.print("Received: ");
    Serial.println(angle);

  }

}