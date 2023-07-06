import time
import rospy
from datetime import datetime
from std_msgs.msg import String

class timer():
    def __init__(self,p):

        self.measurement_publisher = rospy.Publisher('turtlebot_0/measurement_timer', String, queue_size=1)
        self.measurement_period = 1



        rospy.init_node('measurement_timer')
        
        # rospy.Timer(rospy.Duration(3.0/10.0),self.publish_message)
        measurement_period = p['time_step_measurement']
        if p['ground_truth_run']:
            measurement_period = 3.0/10.0
            
        rospy.Timer(rospy.Duration(measurement_period),self.publish_message)
        
        # self.time_since_measurment = 0
        # self.previous_time = time.time_ns()
        self.measurement_num = 0

        rospy.spin()
        # self.loop()
    
    def publish_message(self,event=None):
        self.measurement_publisher.publish("measurement: "+str(self.measurement_num))
        self.time_since_measurment = 0
        self.measurement_num += 1







    def loop(self):
        while True:
            self.time_since_measurment += (time.time_ns() - self.previous_time) / 1000000000
            self.previous_time = time.time_ns()
            if self.time_since_measurment > self.measurement_period:
                self.measurement_publisher.publish("measurement: "+str(self.measurement_num))
                self.time_since_measurment = 0
                self.measurement_num += 1
                    