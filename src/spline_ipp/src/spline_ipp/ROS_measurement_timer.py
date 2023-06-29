import time
import rospy
from datetime import datetime
from std_msgs.msg import String

class timer():
    def __init__(self):

        self.measurement_publisher = rospy.Publisher('turtlebot_0/measurement_timer', String, queue_size=1)
        self.measurement_period = .1



        rospy.init_node('measurement_timer')
        self.time_since_measurment = 0
        self.previous_time = time.time_ns()
        self.measurement_num = 0
        self.loop()







    def loop(self):
        while True:
            self.time_since_measurment += (time.time_ns() - self.previous_time) / 1000000000
            self.previous_time = time.time_ns()
            if self.time_since_measurment > self.measurement_period:
                self.measurement_publisher.publish("measurement: "+str(self.measurement_num))
                self.time_since_measurment = 0
                self.measurement_num += 1
                    