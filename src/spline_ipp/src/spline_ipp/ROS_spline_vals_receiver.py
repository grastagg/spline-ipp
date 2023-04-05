import rospy
import numpy as np
from spline_ipp.msg import SPL

def do_test():
    spline_control_pts = SPL()
    spline_subscriber = rospy.Subscriber('spline_control_points', SPL, ros_spline_callback)
    rospy.init_node("receiver")
    rospy.spin()

def ros_spline_callback(data):
    print(np.asarray(list(zip(data.spline_x, data.spline_y))))