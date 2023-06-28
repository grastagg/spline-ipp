import math

def create_agents(p):
    # Create Agent Objects
    agents = [Efficient_Agent(p, i) for i in range(p['num_part'])]
    return agents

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

class Efficient_Agent:
    def __init__(self, p, id):
        self.p = p              # params initialized in the utils.py file
        self.id = id            # unique id for each agent

        if self.p['is_hardware_test']:
            import rospy
            from spline_ipp.msg import SPL
            from geometry_msgs.msg import PoseStamped
            from spline_ipp.msg import LRM

            

        self.message_counter = 0                                                                # counts num messages
        self.last_received = -1

        self.current_position = self.p['r_0'][self.id]
        self.current_heading = self.p['theta_d'][self.id]
        self.path_coordsx = []
        self.path_coordsy = []
        self.path_coordsz = []

        # Sparse Methods
        self.all_r, self.all_z = [], []
        self.all_sparse_err, self.all_semi_SGPR_err = [], []
        self.re_cluster_next = False
        self.clustered_at = []
        ''' 
            The reason there is a send_map and a rec_map is because we don't want agents
            sending and receiving with new information in the same timestep, i.e. if agent
            0 sends something new to agent 1, we don't want agent 1 sending out that info
            until the next time step, so, send map will be an untouched variable at each
            sending section, until it is modified after all sending has occurred. It is 
            then modified so that it can send new information next timestep. It is modified
            based off information saved in the rec_map variable.
        '''
        self.all_my_Lambda, self.timestep_Lambdas, self.received_pings, self.query_dict, self.received_queries = [], {}, [], {}, []
        self.other_timestep_Lambdas = {}
        self.query_for_me, self.clustered_last_timestep = False, False
        self.all_timestamps = {}  # key is agent id, value is timestamp
        self.other_Z, self.other_u, self.other_m, self.other_Lambda, self.send_map, self.rec_map = {}, {}, {}, {}, {}, {}
        self.models_to_query = {}  # dictionary of which models to query from who
        self.sent_record, self.memory_list, self.queried_record, self.mem_per_time, self.my_mem, self.my_mem_per_time = [], [], [], [], [], []
        self.temp_other_Z, self.temp_other_m, self.temp_other_Lambda = {}, {}, {}
        self.received_messages, self.message_list_sent = [], []
        self.last_sent_Z, self.last_sent_m, self.last_sent_Lambda, self.last_sent_timestamp = None, None, None, None
        self.all_global_traces = []

        # Time
        self.all_sgpr_times = []
        self.running_time = 0

        self.all_positions = []
        
        #for ode (GRANT)
        self.ode_position = []
        self.ode_heading = []

        self.past_path = []


        # for hardware testing:
        if p["is_hardware_test"]:
            self.hardware_xpos = None
            self.hardware_ypos = None
            self.hardware_theta = None
            self.hardware_light_reading = None


            if self.id == 0:
                rospy.Subscriber('raph_enu', PoseStamped, self.ros_callback_position)
                rospy.init_node('agent_' + str(self.id) + "_node")
            else:
                rospy.Subscriber('Don_enu', PoseStamped, self.ros_callback_position)

            rospy.Subscriber('turtlebot_'+str(self.id) + '/light_reading', LRM, self.ros_callback_light)
            self.spline_publisher = rospy.Publisher("spline_cp_" + str(self.id), SPL, queue_size=1)
            self.spline_msg = SPL()

    def ros_callback_position(self, data):
        self.hardware_xpos = data.pose.position.x- self.p['hardware_origin'][0]
        self.hardware_ypos = data.pose.position.y- self.p['hardware_origin'][1]
        #TODO verify that Grant's code works with radians not degrees
        self.hardware_theta = euler_from_quaternion(data.pose.orientation.x, data.pose.orientation.y, data.pose.orientation.z, data.pose.orientation.w)[2]

    def ros_callback_light(self, data):
        #TODO Grant may want a way to measure light readings in a more permanent fashion!
        self.hardware_light_reading = data.light_reading


    def get_distance(self, p1, p2):
        '''
        p1: comes in as (x,y) tuple
        p2: comes in as (x,y) tuple
        return dist: returns the Euclidean distance between the two points
        '''
        return ((p1[0] - p2[0])**2 + (p1[1] - p2[1])**2)**(1.0 / 2.0)
    # ------------------------------------------------- PATH PLANNING --------------------------------------------------

    # Resetters

    # Getters
    def get_current_position(self):
        return self.current_position
    def get_current_position_as_xy(self):
        return (self.current_position.real, self.current_position.imag)
    def get_current_heading(self):
        return self.current_heading

    def set_current_position(self, pos):
        self.current_position = pos
    def set_current_heading(self, heading):
        self.current_heading = heading
    def set_path_coords(self, path_coords):
        self.path_coords = path_coords
