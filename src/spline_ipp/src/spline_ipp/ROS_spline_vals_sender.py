import rospy
import numpy as np
from spline_ipp.msg import SPL

def do_test():

    pub = rospy.Publisher('spline_control_points', SPL, queue_size=1)
    rospy.init_node('spline_publisher_tester', anonymous=True)
    msg = SPL()

    while True:
        x_inputs = input("what x values (enter as 1,2,3,4,5): ")
        x_inputs = x_inputs.split(',')
        x_inputs = [int(x) for x in x_inputs]
        y_inputs = input("what y values (enter as 1,2,3,4,5): ")
        y_inputs = y_inputs.split(',')
        y_inputs = [int(y) for y in y_inputs]
        compiled_list = np.asarray([[x_inputs[i], y_inputs[i]] for i in range(0, len(x_inputs))])
        print('sending: ', compiled_list)
        print("x_vals will be: ", compiled_list[:, 0].tolist())
        print("y_vals will be: ", compiled_list[:, 1].tolist())
        msg.spline_x = compiled_list[:, 0]
        msg.spline_y = compiled_list[:, 1]
        pub.publish(msg)