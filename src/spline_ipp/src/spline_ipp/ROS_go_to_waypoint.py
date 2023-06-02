import rospy
import numpy as np
from geometry_msgs.msg import Twist
from geometry_msgs.msg import PoseStamped


class WaypointController():
    def __init__(self, robot_index):
        self.turtlebot_msg = Twist()

        self.turtlebot_publisher =
        rospy.Publisher('turtlebot_'+str(robot_index)+'mobile_base/commands/velocity',
                Twist, queue_size = 1)
        

        self.optitrack_msg = PoseSamped()
        if robot_index == 0:
            robot_name = 'raph_enu'
        
        self.optitrack_subscriber
        
