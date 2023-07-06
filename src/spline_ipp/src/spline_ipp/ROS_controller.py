import time
import math
import rospy
import numpy as np
from scipy import interpolate
from datetime import datetime
from geometry_msgs.msg import Twist
from geometry_msgs.msg import PoseStamped
from std_msgs.msg import String
from spline_ipp.msg import SPL
import matplotlib.pyplot as plt
'''
Controller to unicycle model vehicle, takes as input a reference trajectory in the form of a b-spline, the time reference for the trajectory and 
outputs the turnrate and velocity needed to track the b-spline trajectory using: 
https://reader.elsevier.com/reader/sd/pii/S2405896315013890?token=9B03AF1B0F56C7100C25C958EAFD5552C8BFB7761C7B4B011F9EEA0F9EDE40359DA75A48F757D256F655E4CA13E7009A&originRegion=us-east-1&originCreation=20230102192314
The gains can be tuned to enforce min/max velocity and turn rate constraints
'''
class controller():
    def __init__(self, drone_index, p):
        print(p)

        self.printing_flag = True

        # a queue size of 1 ensures that we never buffer the input to the turtlebot in case of a slow connection... I'm not sure how that would mess
        # with the controller, so it's better in my mind to play it safe and set a queue_size for publishing to 1... this means that if we try to re-publish a new command,
        # the turtlebot will forget about the old one and replace the old broadcasted values with the new ones.
        self.turtlebot_msg = Twist()
        # self.turtlebot_publisher = rospy.Publisher('/mobile_base/commands/velocity_' + str(drone_index), Twist, queue_size=1)
        self.turtlebot_publisher = rospy.Publisher('turtlebot_' + str(drone_index)+ '/mobile_base/commands/velocity', Twist, queue_size=1)
        self.measurement_publisher = rospy.Publisher('turtlebot_' + str(drone_index)+ '/measurement_timer', String, queue_size=1)
        self.spline_publisher = rospy.Publisher('turtlebot_' + str(drone_index)+ '/spline_timer', String, queue_size=1)

        self.optitrack_msg = PoseStamped()
        if drone_index == 0:
            drone_name = 'raph_enu'
        elif drone_index == 1:
            drone_name = "Don_enu"
        self.optitrack_subscriber = rospy.Subscriber(drone_name, PoseStamped, self.ros_optitrack_callback)

        self.spline_control_pts = SPL()
        self.spline_subscriber = rospy.Subscriber('spline_cp_' + str(drone_index), SPL, self.ros_spline_callback)

        rospy.init_node('controller_' + str(drone_index))
        # this next line of code (rospy.is_shutdown()) helps gracefully close our program when the terminal that ran "rosrun" is killed... I added this line here, but if this causes errors with shutdown you might be able to
        # place it in the loop() code's while loop instead!
        while not rospy.is_shutdown():

            # will hold the spline the controller calculates for itself based on incoming control_points from the main computer.
            self.spline = None
            self.old_splines = []
            self.spline_t0 = 0
            self.spline_tf = p['look_ahead_time']
            self.spline_replan_time = p['replan_time']
            self.changedSplineFlag = False

            # controller initializations
            self.MAX_SAFE_LIN_VELOCITY = 0.25
            self.MAX_SAFE_ANG_VELOCITY = 2
            self.MIN_SAFE_LIN_VELOCITY = 0
            # self.MIN_SAFE_LIN_VELOCITY = 0.0
            self.gains = [1, 30, 5] # tuned manually
            self.error = []
            self.angles_history = []
            self.reference_angle_history = []
            self.turnRateHistory = []
            self.velocityHistory = []
            self.differenceHistory = []
            self.states = []
            self.x_history_test = []
            self.time = 0 # must be changed
            self.timestep = 0
            self.time_current_spline = 0
            self.time_since_measurment = 0
            self.measurement_period = p['time_step_measurement']
            self.measurement_num = 0

            # wait for the first spline to be sent before entering the continuous controller mode
            while True:
                if self.spline != None:
                    break
                else:
                    print("waiting for the first spline to come through: " + datetime.now().strftime("%H:%M:%S"))
                    rospy.sleep(1)
            self.loop()
            input("finished?")


    def loop(self):
        currentState = self.get_pose()
        debug_previous_time = 0
        while True:
            if self.spline is None:
                print("spline is none waiting for next spline: " + datetime.now().strftime("%H:%M:%S"))
                rospy.sleep(1)
                continue
            # elif self.time_current_spline < self.spline_tf: # this loop is intented to run when the robot is in the middle of completing a given spline
            elif self.time_current_spline < self.spline_replan_time: # this loop is intented to run when the robot is in the middle of completing a given spline
                if self.changedSplineFlag:
                    print("main loop saw a changed spline...")
                    # we didn't run out of time. Reset current spline time to 0
                    self.time_current_spline = 0
                    # self.time = time.time_ns()
                    self.time = rospy.Time.now()
                    self.changedSplineFlag = False

                if self.printing_flag == True:
                    print('sending controls to turtlebot ' + datetime.now().strftime("%H:%M:%S"))
                    self.printing_flag = False
                input = self.get_control(currentState, self.time_current_spline)
                self.send_turtlebot_msg(input)
                currentState = self.get_pose()
                self.states.append(currentState)
                # self.time_current_spline += self.timestep / 1000000000
                # self.time_since_measurment += self.timestep / 1000000000
                self.time_current_spline += self.timestep 
                self.time_since_measurment += self.timestep 
                
                if (self.time_current_spline - debug_previous_time) > 1:
                    print(self.time_current_spline)
                    debug_previous_time = self.time_current_spline
                if self.time_since_measurment > self.measurement_period:
                    self.measurement_publisher.publish("measurement: "+str(self.measurement_num))
                    self.time_since_measurment = 0
                    self.measurement_num += 1
                    
            else:
                # set the spline to None so we just loop, and reset any necesary variables
                self.spline_publisher.publish("replan")
                print("We got here because we ran out of time on the spline..." + datetime.now().strftime("%H:%M:%S"))
                self.measurement_num = 0
                self.old_splines.append(self.spline)
                self.spline = None
                # post_spline_plot_states(self)
                # post_spline_plot_error(self)
                self.time_current_spline = 0

    # should be called publicly
    def get_pose(self):
        """
        Return the turtlebot's last known position generated by the ros_pose_callback in a list with the format: [x, y, theta].
        """
        pos_x = self.optitrack_msg.pose.position.x + 2.5
        pos_y = self.optitrack_msg.pose.position.y + 2.3
        ori_x = self.optitrack_msg.pose.orientation.x
        ori_y = self.optitrack_msg.pose.orientation.y
        ori_z = self.optitrack_msg.pose.orientation.z
        ori_w = self.optitrack_msg.pose.orientation.w
        self.x_history_test.append(pos_x)
        # print("angel from get_pose:",self.euler_from_quaternion(ori_x, ori_y, ori_z, ori_w)[2])

        return [pos_x, pos_y, self.euler_from_quaternion(ori_x, ori_y, ori_z, ori_w)[2]]

    # should never be called publically
    def euler_from_quaternion(self, x, y, z, w):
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
     
        # in radians:
        return roll_x, pitch_y, yaw_z

    # should be called publically
    def send_turtlebot_msg(self, components_dot):
        """
        Assuming the object attribute self.turtlebot_msg has been updated with the new desired trajectory (velocity and angle), publish that velocity through the Publisher
        that talks through the topic cmd_vel.

        the components_dot input is the output of self.get_control()
        """
        self.generate_turtlebot_msg(components_dot)
        self.turtlebot_publisher.publish(self.turtlebot_msg)
        self.turnRateHistory.append(self.turtlebot_msg.angular.z)
        self.velocityHistory.append(self.turtlebot_msg.linear.x)

    # should never be called publically
    def generate_turtlebot_msg(self, components_dot):
        """
        Updates the object's "twist" attribute to contain a new desired trajectory. Only the turtlebot's linear "x" velocity is updated to fit with the dynamics used in
        the controller. This "x" velocity moves the turtlebot forward in the direction it faces. Only the turtlebot's angular "z" is updated (for the turtlebot this is
        the only component that matters).
        """
        # linear velocity constraints
        self.turtlebot_msg.linear.y = 0
        self.turtlebot_msg.linear.z = 0
        if components_dot[1] > self.MAX_SAFE_LIN_VELOCITY:
            self.turtlebot_msg.linear.x = self.MAX_SAFE_LIN_VELOCITY
        elif components_dot[1] < self.MIN_SAFE_LIN_VELOCITY:
            self.turtlebot_msg.linear.x = self.MIN_SAFE_LIN_VELOCITY
        else:
            self.turtlebot_msg.linear.x = components_dot[1]

        # angular velocity constraints
        self.turtlebot_msg.angular.x = 0
        self.turtlebot_msg.angular.y = 0
        if components_dot[0] > self.MAX_SAFE_ANG_VELOCITY:
            self.turtlebot_msg.angular.z = self.MAX_SAFE_ANG_VELOCITY
        elif components_dot[0] < -self.MAX_SAFE_ANG_VELOCITY:
            self.turtlebot_msg.angular.z = -self.MAX_SAFE_ANG_VELOCITY
        else:
            self.turtlebot_msg.angular.z = components_dot[0]

    def get_control(self, state, t):

        # print(state[2])
        """
        input to the controller is called "state" but as an input we always passed in an "np.array(controller.get_pose())" before... not sure if this is needed now but as is it works.
        """

        # updated to keep track of timesteps. The timestep is associated with the lapse in time between calls to this function in order to track
        # the time the turtlebot has been allowed to move
        # self.timestep = time.time_ns() - self.time
        # self.time = time.time_ns()
        self.timestep = (rospy.Time.now() - self.time).to_sec()
        # print("overall time",self.time)
        # print("timestep",self.timestep)
        self.time = rospy.Time.now()
        # print("time", t)


        turnRateReference, velocityReference = self.compute_velocity_and_turn_rate_references(t)
        stateReference = self.compute_reference_state(t)

        self.angles_history.append(state[2])
        self.reference_angle_history.append(stateReference[2])

        # self.angles_history = np.unwrap(self.angles_history)
        # self.reference_angle_history = np.unwrap(self.reference_angle_history)
        
        state[2] = np.unwrap(self.angles_history)[-1]
        stateReference[2] = np.unwrap(self.reference_angle_history)[-1]
        
        #print(turnRateReference)
        stateError = self.compute_state_error(state, stateReference, t)
        xError = stateError[0]
        yError = stateError[1]
        thetaError = stateError[2]
        thetaError = self.map_angle_error(thetaError, -np.pi, np.pi, np.pi)
        stateError[2] = thetaError

        self.error.append(stateError)

        velocityControl = velocityReference + (self.gains[0] * xError) / (np.sqrt(1 + xError**2 + yError**2))
        turnRateControl = turnRateReference + (self.gains[1] * velocityReference * (yError * np.cos(thetaError / 2) - xError * np.sin(thetaError / 2))) / (np.sqrt(1 + xError**2 + yError**2)) + self.gains[2] * np.sin(thetaError / 2)

        self.turnRateHistory.append(turnRateControl)
        self.velocityHistory.append(velocityControl)
        # print("turn rate:", turnRateControl)
        # print("velocity:", velocityControl)
        return [turnRateControl, velocityControl]

    def compute_spline_seg(self):
        '''
        Wrapper function for scipy bspline class, this creates a clamped bpline with evenly spaced knot points (expect for first few and last few which are repeated)
            with control points and start and stop time specified by parameters
        params:
            control_points: control points of the spline
            t0: intial time of the spline (usually 0)
            tf: final time of the spline (this is changed by the optimizer
        returns:
            scipy bspline class
        '''

        #the number of control points
        print(self.spline_control_pts)
        l = len(self.spline_control_pts)

        # lets use a safety protocol to disable the robot's movement: if we send empty lists of control points to the controller via ros, they'll come in as [[], []]
        # at which point we'll get a length of 0... if this happens, set the spline to None... the controller LOOP code will stall as long as spline=None. This way, we can
        # idle the robot and not move unnessesarily.
        if l == 0 and not self.printing_flag:
            plot_spline(self.spline, 100, self.spline_tf, 'g') # 100 is the number of points we use for plotting (this just makes the graph look smooth
            post_spline_plot_error(self)
            post_spline_plot_states(self)
            post_spline_plot_turn_rate(self)
            self.printing_flag = True
            self.spline = None
        else:
            #create evenly spaced knot points
            t = np.linspace(self.spline_t0, self.spline_tf, l - 2, endpoint=True)

            #add repeated knot points at begining and end
            t = np.append([self.spline_t0, self.spline_t0, self.spline_t0], t)
            t = np.append(t, [self.spline_tf, self.spline_tf, self.spline_tf])

            #create scipy bpline object
            self.spline = interpolate.BSpline(t, self.spline_control_pts, 3)

    def compute_velocity_and_turn_rate_references(self, t):
        #find the first derivative of the spline for the differentailly flat model
        out_d1 = self.spline.derivative(1)(t)
        #find the second derivative of the spline
        out_d2 = self.spline.derivative(2)(t)

        #pick out the x and y components of the first and second derivative of the spine
        x1_dot = out_d1[0]
        x2_dot = out_d1[1]
        x1_ddot = out_d2[0]
        x2_ddot = out_d2[1]

        #calculate the turn rate to follow the spline
        u = (np.multiply(x1_dot, x2_ddot) - np.multiply(x2_dot, x1_ddot)) / (np.square(x1_dot) + np.square(x2_dot))
        v = np.sqrt(np.square(x1_dot) + np.square(x2_dot))
        return [u,v]

    def compute_state_error(self, state, referenceState, t):
        theta = state[2]
        transformMatrix = np.array([[np.cos(theta), np.sin(theta), 0],[-np.sin(theta), np.cos(theta), 0], [0, 0, 1]])
        return transformMatrix @ (referenceState - state)
        # theta = state[2]
        # self.angles_history.append(theta)
        # # if (len(self.angles_history) > 80):j
        #     # self.angles_history.pop(0)

        # reference_theta = referenceState[2]
        # self.reference_angle_history.append(reference_theta)
        # # if (len(self.reference_angle_history) > 80):
        # #     self.reference_angle_history.pop(0)

        # difference = referenceState - state
        # self.differenceHistory.append(difference[2])
        # if (len(self.differenceHistory) > 80):
        #     self.differenceHistory.pop(0)

        # theta = np.unwrap(self.angles_history)[-1]
        # reference_theta = np.unwrap(self.reference_angle_history)[-1]
        # difference = np.unwrap(self.differenceHistory)[-1]
        # state[2] = theta
        # referenceState[2] = reference_theta
        # differenceAll = referenceState - state
        # differenceAll[2] = difference
        # transformMatrix = np.array([[np.cos(theta), np.sin(theta), 0],[-np.sin(theta), np.cos(theta), 0], [0, 0, 1]])
        # return transformMatrix @ (differenceAll)
    def map_angle_error(self, angle, min, max, period):
        if angle < min:
            angle += 2*period
        elif angle > max:
            angle -= 2*period
        return angle

    def compute_reference_state(self, t):
        [xRef, yRef] = self.spline(t)

        out_d1 = self.spline.derivative(1)(t)

        #pick out the x and y components of the first and second derivative of the spine
        x1_dot = out_d1[0]
        x2_dot = out_d1[1]

        thetaRef = np.arctan2(x2_dot, x1_dot)
        return np.array([xRef, yRef, thetaRef])

    # should never be called publically
    def ros_optitrack_callback(self, data):
        """
        stores positional data published to the server for access through agent_node class.
        """
        self.optitrack_msg = data
        # pos_x = self.optitrack_msg.pose.position.x + 2.5
        # pos_y = self.optitrack_msg.pose.position.y + 2.3
        # ori_x = self.optitrack_msg.pose.orientation.x
        # ori_y = self.optitrack_msg.pose.orientation.y
        # ori_z = self.optitrack_msg.pose.orientation.z
        # ori_w = self.optitrack_msg.pose.orientation.w
        # print("angel from callback:",self.euler_from_quaternion(ori_x, ori_y, ori_z, ori_w)[2])

    def ros_spline_callback(self, data):
        """
        x and y coordinates come in as separate arrays and must be interpreted pairrwise.
        zip() returns an interable of tuples, but fromiter() can break them apart since it knows the dimensions
        """
        print("incoming spline!")
        print("received spline_x: ", data.spline_x)
        print("received_spline_y: ", data.spline_y)
        if self.spline != None:
            self.old_splines.append(self.spline)
        self.spline_control_pts = np.fromiter(zip(np.array(data.spline_x), np.array(data.spline_y)), dtype=np.dtype(('float', 2))) 
        self.compute_spline_seg()
        self.changedSplineFlag = True

# this spline function pertains to the control package, but should be available apart from the class for ros-interfacing since
# it just graphs a given spline...
def plot_spline(spl,num_points, stop_plotting_time, color):
    t0 = spl.t[0]
    tf = spl.t[-1] # replace stop_plotting_time with this if you want to see the whole thing...
    t = np.linspace(t0, stop_plotting_time, num_points, endpoint=True)
    t_not_followed = np.linspace(stop_plotting_time, tf, num_points, endpoint=True)
    x = spl(t)[:,0]
    x_not_followed = spl(t_not_followed)[:, 0]
    y = spl(t)[:,1]
    y_not_followed = spl(t_not_followed)[:, 1]
    plt.plot(x,y, color=color)
    plt.plot(x_not_followed, y_not_followed, color='0.8')
    # plt.scatter(x,y,)
    control_points = spl.c
    # plt.plot(control_points[:, 0], control_points[:, 1], 'k--', label='Control polygon', marker='o')

def post_spline_plot_error(ros_controller):
    # with open('test.txt', 'wb') as f:
    #     np.savetxt(f,np.unwrap(ros_controller.angles_history))
    plt.figure()
    error = np.array(ros_controller.error)
    plt.plot(np.linspace(ros_controller.spline_t0, ros_controller.spline_tf, len(error[:,0])),error[:,0], label = 'X error')
    plt.plot(np.linspace(ros_controller.spline_t0, ros_controller.spline_tf, len(error[:,0])),error[:,1], label = 'Y error')
    plt.plot(np.linspace(ros_controller.spline_t0, ros_controller.spline_tf, len(error[:,0])),error[:,2], label = 'Theta error')
    plt.plot(np.linspace(ros_controller.spline_t0, ros_controller.spline_tf, len(ros_controller.angles_history)), np.unwrap(ros_controller.angles_history), label = 'angles_history')
    plt.plot(np.linspace(ros_controller.spline_t0, ros_controller.spline_tf, len(ros_controller.reference_angle_history)), np.unwrap(ros_controller.reference_angle_history), label = 'reference_angle_history')
    plt.plot(np.linspace(ros_controller.spline_t0, ros_controller.spline_tf, len(np.asarray(ros_controller.states)[:,0])), np.asarray(ros_controller.states)[:,0], label = 'x history test')

    plt.legend()
    plt.show()

def post_spline_plot_turn_rate(ros_controller):
    plt.figure()
    plt.plot(np.linspace(ros_controller.spline_t0, ros_controller.spline_tf, len(ros_controller.turnRateHistory)), ros_controller.turnRateHistory)
    plt.plot(np.linspace(ros_controller.spline_t0, ros_controller.spline_tf, len(ros_controller.turnRateHistory)), np.ones(len(ros_controller.turnRateHistory))*(-1*ros_controller.MAX_SAFE_ANG_VELOCITY), color = 'r')
    plt.plot(np.linspace(ros_controller.spline_t0, ros_controller.spline_tf, len(ros_controller.turnRateHistory)), np.ones(len(ros_controller.turnRateHistory))*(ros_controller.MAX_SAFE_ANG_VELOCITY), color = 'r')
    plt.title("turn rate")
    plt.show()

def post_spline_plot_velocity(ros_controller):
    plt.figure()
    plt.plot(np.linspace(ros_controller.spline_t0, ros_controller.spline_tf, len(ros_controller.velocityHistory)), ros_controller.velocityHistory)
    plt.plot(np.linspace(ros_controller.spline_t0, ros_controller.spline_tf, len(ros_controller.turnRateHistory)), np.ones(len(ros_controller.turnRateHistory))*ros_controller.MIN_SAFE_LIN_VELOCITY, color = 'r')
    plt.plot(np.linspace(ros_controller.spline_t0, ros_controller.spline_tf, len(ros_controller.turnRateHistory)), np.ones(len(ros_controller.turnRateHistory))*ros_controller.MIN_SAFE_LIN_VELOCITY, color = 'r')
    plt.title("velocity")
    plt.show()

def post_spline_plot_states(ros_controller):
    plt.figure()
    for spline in ros_controller.old_splines:
        plot_spline(spline, 200, 10, 'k')
    print(np.asarray(ros_controller.states)[:, 0])
    print(np.asarray(ros_controller.states)[:, 1])
    plt.plot(np.asarray(ros_controller.states)[:,0], np.asarray(ros_controller.states)[:,1])
    plt.xlim(0, 4)
    plt.ylim(0, 4)
    ax = plt.gca()
    ax.set_aspect('equal', adjustable='box')
    plt.show()
