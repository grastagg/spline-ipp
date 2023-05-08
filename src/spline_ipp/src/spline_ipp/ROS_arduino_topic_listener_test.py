import rospy
from spline_ipp.msg import LRM

def callback(data):
    print("Light Reading State: ", data.current_st)
    print("Light Reading Receive: ", data.light_reading)
    print("====================================")

def listener(arduino_index):
    rospy.init_node('python_readings_receiver_' + str(arduino_index))
    rospy.Subscriber("light_readings_" + str(arduino_index), LRM, callback)
    rospy.spin()

def do_test(arduino_index):
    try:
        listener(arduino_index)
    except rospy.ROSInterruptException:
        pass