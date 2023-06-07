import time
import math
import rospy
import numpy as np
from spline_ipp import SPLINE_EXPERIMENT
from geometry_msgs.msg import PoseStamped
from spline_ipp.msg import SPL

curr_spline_index = 0
x = 0
x_orient = 0
y = 0
y_orient = 0
z = 0
w = 0

def do_test(num_splines):
     while not rospy.is_shutdown():
          global curr_spline_index
          global x
          global y
          global z
          global w
          global x_orient
          global y_orient

          rospy.init_node('ros_cp_sender')
          rospy.Subscriber('Don_enu', PoseStamped, callback)
          time.sleep(1)

          print("x: ", x)
          print("y: ", y)
          print("z: ", z)
          print("w:", w)
          print(euler_from_quaternion(x, y, z, w)[2]*180.0/np.pi)

          cp_x_list, cp_y_list, spline_list = SPLINE_EXPERIMENT.generate_multiple(num_splines, x, y, x_orient, y_orient, z, w);
          pub = rospy.Publisher('spline_cp_1', SPL, queue_size=1)
          msg = SPL()

          msg.spline_x = cp_x_list[0]
          msg.spline_y = cp_y_list[0]

          print("msg.spline_x: ", msg.spline_x)
          print("msg_spline_y: ", msg.spline_y)

          input("tell me when... ")
          pub.publish(msg)

          # while curr_spline_index < (num_splines - 1):
               # if ((x - cp_x_list[curr_spline_index][-1]) < 0.2) and ((y - cp_y_list[curr_spline_index][0])):
                    # msg.spline_x = cp_x_list[curr_spline_index + 1]
                    # msg.spline_y = cp_y_list[curr_spline_index + 1]
                    # pub.publish(msg)
                    # curr_spline_index += 1

def callback(data):
#     print("Incoming Data:")
#     print("\tposition relative to east:       ", data.pose.position.x)
#     print("\tposition relative to north:      ", data.pose.position.y)
    
    # calculate orientation:
    global x
    global y
    global z
    global w
    global x_orient
    global y_orient
    x = data.pose.position.x + 2.4
    x_orient = data.pose.orientation.x
    y = data.pose.position.y + 1.3
    y_orient = data.pose.orientation.y
    z = data.pose.orientation.z
    w = data.pose.orientation.w

#     print("x: ", x)
#     print("y: ", y)
#     print("\notglobal: torientation (degrees) from east: ", euler_from_quaternion(x_orient, y_orient, z, w)[2]*180/math.pi, end='\n\n')

def euler_from_quaternion(x, y, z, w):
        """
        Convert a quaternion into euler angles (roll, pitch, yaw)
        roll is rotation around x in radians (counterclockwise)
        pitch is rotation around y in radians (counterclockwise)
        yaw is rotation around z in radians (counterclockwise)
        """
        t0 = +2.0 * (w * x + y * z)
        t1 = +1.0 - 2.0 * (x * x + y * y)
        roll_x = math.atan2(t0, t1)
     
        t2 = +2.0 * (w * y - z * x)
        t2 = +1.0 if t2 > +1.0 else t2
        t2 = -1.0 if t2 < -1.0 else t2
        pitch_y = math.asin(t2)
     
        t3 = +2.0 * (w * z + x * y)
        t4 = +1.0 - 2.0 * (y * y + z * z)
        yaw_z = math.atan2(t3, t4)
     
        return roll_x, pitch_y, yaw_z # in radians
