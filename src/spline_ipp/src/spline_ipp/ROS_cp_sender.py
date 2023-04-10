import math
import rospy
from spline_ipp import SPLINE_EXPERIMENT
from geometry_msgs.msg import PoseStamped
from spline_ipp.msg import SPL

curr_spline_index = 0
x = 0
y = 0

def do_test(num_splines):
     while not rospy.is_shutdown():
          global curr_spline_index
          global x
          global y

          cp_x_list, cp_y_list, spline_list = SPLINE_EXPERIMENT.generate_multiple(num_splines)
          pub = rospy.Publisher('spline_control_points', SPL, queue_size=1)
          msg = SPL()
          rospy.Subscriber('optitrack_msg_receiver', PoseStamped, callback)
          rospy.init_node('ros_cp_sender')

          msg.spline_x = cp_x_list[0]
          msg.spline_y = cp_y_list[0]

          input("tell me when... ")
          pub.publish(msg)

     #     while curr_spline_index < (num_splines - 1):
          #     if ((x - cp_x_list[curr_spline_index][-1]) < 0.2) and ((y - cp_y_list[curr_spline_index][0])):
               #     msg.spline_x = cp_x_list[curr_spline_index + 1]
               #     msg.spline_y = cp_y_list[next_spline_index + 1]
               #     next_spline_index += 1

def callback(data):
    print("Incoming Data:")
    print("\tposition relative to east:       ", data.pose.position.x)
    print("\tposition relative to north:      ", data.pose.position.y)
    
    # calculate orientation:
    global x
    global y
    x = data.pose.orientation.x
    y = data.pose.orientation.y
    z = data.pose.orientation.z
    w = data.pose.orientation.w
    print("\torientation (degrees) from east: ", euler_from_quaternion(x, y, z, w)[2]*180/math.pi, end='\n\n')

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