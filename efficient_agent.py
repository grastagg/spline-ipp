import time
import uuid
import numpy as np
import matplotlib.collections
import matplotlib.pyplot as plt
from utils import get_spaced_X_Y

def create_agents(p):
    # Create Agent Objects
    agents = [Efficient_Agent(p, i) for i in range(p['num_part'])]
    return agents

class Efficient_Agent:
    def __init__(self, p, id):
        self.p = p              # params initialized in the utils.py file
        self.id = id            # unique id for each agent
        self.dec_sgpr_r, self.dec_sgpr_i = None, None
        self.message_counter = 0                                                                # counts num messages
        self.last_received = -1
        # Path Planning
        # self.local_goal_position = self.p['local_goal_positions'][self.id]
        # self.final_goal_position = self.p['final_goals'][self.id]#0+1j*0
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
        # ^^ time_map is a map where the agent.id is the key and the value is a list of a timestamp and a bool
        # ^^ if bool is true then broadcast that agent's info next time, timestamp is the timestamp associated
        # ^^ with the message's model information
        self.all_global_traces = []
        self.sgpr_mess_counter = 0
        self.uuid = uuid.uuid1().int
        print(f"AGENT UUID: {self.uuid}")

        # Time
        self.all_sgpr_times = []
        self.running_time = 0

        self.all_positions = []
        
        #for ode (GRANT)
        self.ode_position = []
        self.ode_heading = []

        self.past_path = []

    def calc_shortened_xy(self, base_xy, long_xy, dist_d):
        ''' base_xy and long_xy are (x,y) tuples and dist_d is an integer '''
        base_x, base_y = base_xy
        long_x, long_y = long_xy
        x_diff = long_x - base_x    # x2 - x1
        y_diff = long_y - base_y    # y2 - y1
        dist_between_points = self.get_distance(base_xy, long_xy)
        short_x = base_x + ( (dist_d / dist_between_points) * x_diff )
        short_y = base_y + ( (dist_d / dist_between_points) * y_diff )
        return (short_x, short_y)
    def get_distance(self, p1, p2):
        '''
        p1: comes in as (x,y) tuple
        p2: comes in as (x,y) tuple
        return dist: returns the Euclidean distance between the two points
        '''
        return ((p1[0] - p2[0])**2 + (p1[1] - p2[1])**2)**(1.0 / 2.0)
    # ------------------------------------------------- PATH PLANNING --------------------------------------------------

    # ------------------------------------------------- ESTIMATION -----------------------------------------------------

    def __str__(self):
        agent_str = "Agent Summary: "
        agent_str = agent_str + "\n\tPosition: " + str(self.r)
        agent_str = agent_str + "\n\tz: " + str(self.z)
        agent_str = agent_str + "\n\tlocal_x_hat2_r: " + str(self.local_x_hat2_r)
        agent_str = agent_str + "\n\tlocal_x_hat2_i: " + str(self.local_x_hat2_i)
        agent_str = agent_str + "\n\tgp_x: " + str(self.gp_x)
        agent_str = agent_str + "\n\tgp_y: " + str(self.gp_y)
        agent_str = agent_str + "\n\tnon parametric error: " + str(self.non_param_error)
        agent_str = agent_str + "\n\tsemi parametric error: " + str(self.semi_error)
        agent_str = agent_str + "\n\tparametric error: " + str(self.param_error)
        return agent_str

    def add_rec_path(self, id, path):
        self.rec_paths[id] = path
        self.curr_rec_paths[id] = path
    def add_known_obstacles(self, obs, rad):
        self.known_obstacles.append(obs)
        self.obstacle_radii.append(rad)

    # Resetters
    def reset_received_gp(self):
        self.rec_gp_x, self.rec_gp_y, self.rec_gp_covariance = [], [], []
    def reset_received_semi_gp(self):
        self.semi_rec_gp_x, self.semi_rec_gp_y, self.semi_rec_gp_covariance = [], [], []
    def reset_dhif_rec(self):
        self.rec_Xi_r, self.rec_Xi_i, self.rec_xi_r, self.rec_xi_i, self.rec_S_r, self.rec_S_i, self.rec_y_r, self.rec_y_i = [], [], [], [], [], [], [], []
    def reset_dhif_local(self):
        self.my_Xi_r, self.my_Xi_i, self.my_xi_r, self.my_xi_i = None, None, None, None
        self.my_S_r, self.my_S_i, self.my_y_r, self.my_y_i = None, None, None, None
    def reset_obstacles(self):
        self.known_obstacles, self.obstacle_radii = [], []
    def reset_received_paths(self):
        self.curr_rec_paths = {}

    # Getters
    def get_current_position(self):
        return self.current_position
    def get_current_position_as_xy(self):
        return (self.current_position.real, self.current_position.imag)
    def get_current_heading(self):
        return self.current_heading
    # def get_path_coords(self):
    #     return self.path_coords
    def get_rec_paths(self):
        return self.rec_paths
    def get_rec_path_by_id(self, id):
        return self.rec_paths[id]
    def get_known_obstacles(self):
        return self.known_obstacles
    def get_obstacle_radii(self):
        return self.obstacle_radii

    def set_my_local_dhif(self, Xi_r, Xi_i, xi_r, xi_i, S_r, S_i, y_r, y_i):
        self.my_Xi_r = Xi_r
        self.my_Xi_i = Xi_i
        self.my_xi_r = xi_r
        self.my_xi_i = xi_i
        self.my_S_r = S_r
        self.my_S_i = S_i
        self.my_y_r = y_r
        self.my_y_i = y_i
    def set_all_gp(self, x, y, cov):
        self.gp_x = x
        self.gp_y = y
        self.gp_covariance = cov
    def set_all_semi_gp(self, x, y, cov):
        self.semi_gp_x = x
        self.semi_gp_y = y
        self.semi_gp_covariance = cov
    def set_current_position(self, pos):
        self.current_position = pos
    def set_current_heading(self, heading):
        self.current_heading = heading
    def set_path_coords(self, path_coords):
        self.path_coords = path_coords