#include <ros.h>
#include <std_msgs/Int8.h>
#include <spline_ipp/LRM.h>
#include <BH1750.h>
#include <Wire.h>

BH1750 lightMeter;

ros::NodeHandle nh;
spline_ipp::LRM light_reading_msg;



ros::Publisher light_reading_publisher("light_reading", &light_reading_msg);

void setup() {
  Wire.begin();

  lightMeter.begin();
  
  nh.initNode();
  nh.advertise(light_reading_publisher);
  nh.negotiateTopics();
  light_reading_msg.light_reading = 0;
  

  delay(1000); // if we don't delay here, we start to run into a problem when we start the arduino node. that problem is "topic id 125: Tried to publish before configured"
}

void loop() {
  float lux = lightMeter.readLightLevel();
  

  light_reading_msg.light_reading = lux;
  
  nh.spinOnce();
  light_reading_publisher.publish(&light_reading_msg);
}
