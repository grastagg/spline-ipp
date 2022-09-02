import time
import uuid
import numpy as np
import matplotlib.collections
import matplotlib.pyplot as plt
from utils import get_spaced_X_Y
from metrics.NCI import calc_non_cred_index
from ode import get_beta, get_estimated_beta
from matplotlib.collections import EllipseCollection
from calc_error import non_parametric_error, semi_parametric_error
from cov_intersection.covariance_intersection import CovarianceIntersection
from cov_intersection.improved_fast_ci import ImprovedCovarianceIntersection
from cov_intersection.inverse_covariance_intersection import InverseCovarianceIntersection
from metrics.estimation_metrics import NEES, ANEES, three_sigma_bound, point_wise_std_and_err

def create_agents(p):
    # Create Agent Objects
    agents = [Efficient_Agent(p, i) for i in range(p['num_part'])]
    Y_r, Y_i = p['Y_r_dec'], p['Y_i_dec']
    for agent in agents:
        agent.local_Y_r = Y_r
        agent.local_Y_i = Y_i
        agent.global_Y_r = Y_r
        agent.global_Y_i = Y_i
        agent.t_hat_r = p['t_hat_r_dec']
        agent.t_hat_i = p['t_hat_i_dec']
    return agents

class Efficient_Agent:
    def __init__(self, p, id):
        nb = p['nb']
        self.p = p              # params initialized in the utils.py file
        self.id = id            # unique id for each agent
        self.my_dir = None      # directory where this agent can write information
        self.r, self.z, self.C_i, self.C_r, self.y_i_vec, self.y_r_vec = None, None, None, None, None, None # for filter
        self.param_spatial_cov_r, self.param_spatial_cov_i = None, None                                 # for filter
        self.gp_x, self.gp_y, self.gp_covariance = None, None, None                                     # for GPR
        self.semi_gp_x, self.semi_gp_y, self.semi_gp_covariance = None, None, None                      # for Semi-GPR
        self.dec_sgpr_r, self.dec_sgpr_i = None, None
        self.rec_gp_x, self.rec_gp_y, self.rec_gp_covariance = [], [], []                               # received info
        self.semi_rec_gp_x, self.semi_rec_gp_y, self.semi_rec_gp_covariance = [], [], []                # received info
        self.semi_error, self.param_error, self.non_param_error = "", "", ""  #None, None, None                      # all Errors
        self.t_hat_r, self.t_hat_i = np.zeros((nb,)), np.zeros((nb,))                         # for filter
        self.wind_field_meas = np.asarray([])                                                           # for GPR
        self.wind_field_meas_res = np.asarray([])                                                       # for GPR
        self.added_wind_field = np.asarray([])
        self.message_counter = 0                                                                # counts num messages
        self.last_received = -1
        self.param_err_pre, self.param_err_post, self.semi_err_pre, self.semi_err_post = [], [], [], []
        self.non_param_err_pre, self.non_param_err_post, self.total_cov_sums, self.mean_x_sum_pre = [], [], [], []
        self.mean_y_sum_pre, self.mean_x_sum_post, self.mean_y_sum_post = [], [], []
        # dhif init
        self.rec_Xi_r, self.rec_Xi_i, self.rec_xi_r, self.rec_xi_i, self.rec_S_r = [], [], [], [], []
        self.rec_S_i, self.rec_y_r, self.rec_y_i = [], [], []
        self.my_Xi_r, self.my_Xi_i, self.my_xi_r, self.my_xi_i, self.my_S_r = None, None, None, None, None
        self.my_S_i, self.my_y_r, self.my_y_i = None, None, None
        # Path Planning
        # self.local_goal_position = self.p['local_goal_positions'][self.id]
        # self.final_goal_position = self.p['final_goals'][self.id]#0+1j*0
        self.current_position = self.p['r_0'][self.id]
        self.current_heading = self.p['theta_d'][self.id]
        self.goal_counter = 0
        self.path_coordsx = []
        self.path_coordsy = []
        self.path_coordsz = []
        self.known_obstacles = [] # This is (x,y) coords of where the obstacles are
        self.obstacle_radii = [] # floats that describe the radius of each obstacle
        self.K_xy_points = [] # List of the K xy coords we are wanting to visit to reduce total uncertainty
        self.visited_threshold = self.p['visited_threshold']
        # From Other Agents
        self.rec_paths = {} # this is a dict that has all the received paths from other agents with their id as key
        self.curr_rec_paths = {} # same as above but this one gets reset every time step

        # Decentralized DHIF Stuff
        self.local_x_hat2_r, self.local_x_hat2_i, self.local_Y_r, self.local_Y_i = None, None, None, None
        self.global_x_hat2_r, self.global_x_hat2_i, self.global_Y_r, self.global_Y_i = None, None, None, None
        self.dhif_dict = {} # this is a dictionary of received messages from other agents by agent id

        # Metrics
        self.r_norm_nees_list = []
        self.i_norm_nees_list = []
        self.r_semi_nees_list = []
        self.i_semi_nees_list = []
        self.r_dhif_nees_list = []
        self.i_dhif_nees_list = []
        self.all_dhif_abs_err = []
        self.all_dhif_P = []
        self.all_global_coeff_r, self.all_global_coeff_i, self.all_global_P = [], [], []  # P is inverted, so NOT info form
        self.all_gp_x, self.all_gp_y, self.all_gp_cov = [], [], []
        self.all_semi_x, self.all_semi_y, self.all_semi_cov = [], [], []
        self.semi_cov_means, self.gpr_cov_means, self.param_cov_means = [], [], []
        self.p_a = []
        self.p_abs_err = []

        # Sparse Methods
        self.all_r, self.all_z = [], []
        self.sparse_err, self.semi_SGPR_err = None, None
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

    def parametric_nci(self):
        r_truth = self.p['a_r'].reshape(self.p['a_r'].shape[0], 1)
        i_truth = self.p['a_i'].reshape(self.p['a_i'].shape[0], 1)

        # the_ps = [np.linalg.inv(P_iter) for P_iter in self.all_global_P]
        r_est, i_est, coeff_P = self.prep_for_NCI(self.all_global_coeff_r, self.all_global_coeff_i, self.all_global_P)

        r_nci_1, r_nci_2, r_nci_3 = self.run_NCI_tests(r_truth, r_est, coeff_P, [1, 2, 3])
        i_nci_1, i_nci_2, i_nci_3 = self.run_NCI_tests(i_truth, i_est, coeff_P, [1, 2, 3])

        nci_std = 3 / np.sqrt(len(self.all_global_coeff_r))
        return r_nci_1, r_nci_2, r_nci_3, i_nci_1, i_nci_2, i_nci_3, nci_std

    def non_params_nci(self, semi=False):
        bound = self.p['boundary']
        [X, Y] = get_spaced_X_Y(self.p)
        beta = get_beta(X + Y * 1j, bound, self.p).reshape(X.shape)  # get true wind-field values for Test Set X_*
        gpr_r_truth = (beta.real).flatten().reshape(self.gp_covariance.shape[0], 1)  # flatten and reshape
        gpr_i_truth = (beta.imag).flatten().reshape(self.gp_covariance.shape[0], 1)

        if semi:
            r_est, i_est, cov_P = self.prep_for_NCI( self.all_semi_x, self.all_semi_y, self.all_semi_cov )
        else:
            r_est, i_est, cov_P = self.prep_for_NCI( self.all_gp_x, self.all_gp_y, self.all_gp_cov )

        r_nci_2, r_nci_3 = self.run_NCI_tests(gpr_r_truth, r_est, cov_P, [2, 3])
        i_nci_2, i_nci_3 = self.run_NCI_tests(gpr_i_truth, i_est, cov_P, [2, 3])

        nci_std = 3 / np.sqrt(len(self.all_global_coeff_r))

        return r_nci_2, r_nci_3, i_nci_2, i_nci_3, nci_std

    def run_NCI_tests(self, truth, est, cov, type_list):
        nci = []
        for i in range(len(type_list)):
            nci.append(calc_non_cred_index(truth, est, cov, type_list[i]))
        return nci

    def prep_for_NCI(self, est_r, est_i, cov):
        t_r_est = np.stack(est_r).transpose()
        t_i_est = np.stack(est_i).transpose()
        t_gpr_P = np.stack(cov).transpose()
        return t_r_est, t_i_est, t_gpr_P

    def calc_abs_err_std(self):
        bound = self.p['boundary']
        [X, Y] = get_spaced_X_Y(self.p)
        estimatee = get_beta(X + Y * 1j, bound, self.p).reshape(X.shape)
        est_X = self.semi_gp_x
        est_Y = self.semi_gp_y
        cov = self.semi_gp_covariance
        wind_est = est_X + 1j * est_Y
        estimatee = estimatee.reshape(wind_est.shape)
        plot = self.p['show_plots']
        save_plots = self.p['save_plots']
        if self.id == 0:
            plot = False
            save_plots = False
        point_wise_std_and_err(estimatee, wind_est, cov, self.p, plot=plot, save_plot=save_plots)

    def calc_3_sigma_bound(self):
        comp_truth = (self.p['a_r'] + 1j * self.p['a_i'])
        comp_est = (self.global_x_hat2_r + 1j * self.global_x_hat2_i)
        inv_p = np.linalg.inv(self.global_Y_r)
        abs_err, P_mat = three_sigma_bound(comp_truth, comp_est, inv_p)
        self.all_dhif_abs_err.append(abs_err)
        self.all_dhif_P.append(P_mat)

    def calc_param_nees(self, dhif=True): # must be global because that means dhif has run for this timestep
        comp_truth = (self.p['a_r'] + 1j * self.p['a_i'])
        comp_est = (self.global_x_hat2_r + 1j * self.global_x_hat2_i)
        r_nees, i_nees = NEES(comp_truth, comp_est, self.global_Y_r, invert=False)
        self.r_dhif_nees_list.append(r_nees)
        self.i_dhif_nees_list.append(i_nees)
        return


    def calc_gp_nees(self, semi=False):
        bound = self.p['boundary']
        [X, Y] = get_spaced_X_Y(self.p)
        estimatee = get_beta(X + Y * 1j, bound, self.p).reshape(X.shape)

        est_X = self.gp_x
        est_Y = self.gp_y
        cov = self.gp_covariance

        if semi:
            est_X = self.semi_gp_x
            est_Y = self.semi_gp_y
            cov = self.semi_gp_covariance

        wind_est = est_X + 1j * est_Y
        estimatee = estimatee.reshape(wind_est.shape)
        r_nees, i_nees = NEES( estimatee, wind_est, cov, invert=True)
        if semi:
            self.r_semi_nees_list.append(r_nees)
            self.i_semi_nees_list.append(i_nees)
        else:
            self.r_norm_nees_list.append(r_nees)
            self.i_norm_nees_list.append(i_nees)
        return

    # def calc_param_nees(self): # FIXME: idk if we can do this since we only have the cov matrix for coefficients
    #     bound = self.p['boundary']
    #     [X, Y] = get_spaced_X_Y(self.p)
    #     r_in = X + Y * 1j
    #     estimatee = get_beta(X + Y * 1j, bound, self.p).reshape(X.shape)
    #
    #     estimate = (get_estimated_beta(r_in, self.global_x_hat2_r, bound) + get_estimated_beta(r_in, self.global_x_hat2_i, bound) * 1j)
    #
    #     wind_est = est_X + 1j * est_Y
    #     wind_est_2 = wind_est.reshape(X.shape)
    #     nees = NEES(estimatee, estimate, cov)
    #     return nees

    # ------------------------------------------------- PATH PLANNING --------------------------------------------------
    # def get_local_distance_to_goal(self):
    #     return ( (self.current_position.real - self.local_goal_position.real)**2 + (self.current_position.imag - self.local_goal_position.imag)**2 )**(1.0 / 2.0)
    # def get_final_distance_to_goal(self):
    #     return ( (self.current_position.real - self.final_goal_position.real)**2 + (self.current_position.imag - self.final_goal_position.imag)**2 )**(1.0 / 2.0)
    def update_obstacles(self):
        self.reset_obstacles()
        for key in self.rec_paths.keys():
            path = self.rec_paths[key]
            # if len(path) == 1:
            #     self.add_known_obstacles( path[0], self.p['obs_radius'] )
            # else:
            pos_xy = path[0]
            goal_xy = path[1]
            dist = self.get_distance(pos_xy, goal_xy)
            even_dists_on_line = np.linspace( 0, dist, num=int(dist) ) # so we can make this line an obstacle
            for d in even_dists_on_line:
                line_point_xy = self.calc_shortened_xy( pos_xy, goal_xy, d )
                self.add_known_obstacles( line_point_xy, self.p['obs_radius'] )
        for obs in self.p['preset_obs']:
            self.add_known_obstacles(obs, self.p['obs_radius'])
        return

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
    def update_global_dhif(self):
        '''
        This will turn the dhif dict i.e. memory into the lists of received dhif values to be run on next iteration
        The dhif_dict contains a tuple of eight values (Xi_r, Xi_i, xi_r, xi_i, S_r, S_i, y_r, y_i)
        '''
        self.reset_dhif_rec() # this resets the self.rec_ vars for this agent but does not change the self.dhif_dict var
        self.dhif_dict[self.id] = (self.my_Xi_r, self.my_Xi_i, self.my_xi_r, self.my_xi_i, self.my_S_r, self.my_S_i, self.my_y_r, self.my_y_i)
        for key in self.dhif_dict: # populates the self.rec_ vars for any agents we've received messages from at any time not just the previous time-step
            d_value = self.dhif_dict[key]
            self.rec_Xi_r.append(d_value[0])
            self.rec_Xi_i.append(d_value[1])
            self.rec_xi_r.append(d_value[2])
            self.rec_xi_i.append(d_value[3])
            self.rec_S_r.append(d_value[4])
            self.rec_S_i.append(d_value[5])
            self.rec_y_r.append(d_value[6])
            self.rec_y_i.append(d_value[7])
        self.reset_dhif_local()
        return

    def get_inter_algs(self):
        cov_int_tr = CovarianceIntersection(1) # trace
        cov_int_det = CovarianceIntersection(2) # determinant
        inv_int_tr = InverseCovarianceIntersection(1) # trace
        inv_int_det = InverseCovarianceIntersection(2) # determinant
        return [cov_int_tr, cov_int_det, inv_int_tr, inv_int_det]

    def cov_intersection_update(self):
        # outer_time = time.time()
        fast_ci = ImprovedCovarianceIntersection()  # determinant

        self.rec_gp_x.append(self.gp_x)
        self.rec_gp_y.append(self.gp_y)
        self.rec_gp_covariance.append(self.gp_covariance)
        # fuse_time = time.time()
        fast_x, _ = fast_ci.fuse(self.rec_gp_x, self.rec_gp_covariance)
        fast_y, fast_cov = fast_ci.fuse(self.rec_gp_y, self.rec_gp_covariance)
        # print("Both fuses time: %s seconds" % str(time.time()-fuse_time))
        self.gp_x = fast_x
        self.gp_y = fast_y
        self.gp_covariance = fast_cov
        self.non_param_error = non_parametric_error(self.gp_x, self.gp_y, self.p)
        return

    def semi_cov_intersection_update(self):
        fast_ci = ImprovedCovarianceIntersection()  # determinant
        self.semi_rec_gp_x.append(self.semi_gp_x)
        self.semi_rec_gp_y.append(self.semi_gp_y)
        self.semi_rec_gp_covariance.append(self.semi_gp_covariance)
        fast_x, _ = fast_ci.fuse(self.semi_rec_gp_x, self.semi_rec_gp_covariance)
        fast_y, fast_cov = fast_ci.fuse(self.semi_rec_gp_y, self.semi_rec_gp_covariance)
        self.semi_gp_x = fast_x
        self.semi_gp_y = fast_y
        self.semi_gp_covariance = fast_cov
        self.semi_error = semi_parametric_error(self.semi_gp_x, self.semi_gp_y, self.global_x_hat2_r,
                                                self.global_x_hat2_i, self.p, murphy_check=self.p['murphy_semi'])
        return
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
    # def get_local_goal_position(self):
    #     return self.goal_position
    # def get_local_goal_position_as_xy(self):
    #     return (self.local_goal_position.real, self.local_goal_position.imag)
    # def get_final_goal_position_as_xy(self):
    #     return (self.final_goal_position.real, self.final_goal_position.imag)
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

    # def set_goal_position(self, pos):
    #     self.goal_position = pos
    # def set_local_goal_position_from_xy_tup(self, xy_tup):
    #     self.local_goal_position = (xy_tup[0] + 1j * xy_tup[1])
    # def set_final_goal_position_from_xy_tup(self, xy_tup):
    #     self.final_goal_position = (xy_tup[0] + 1j * xy_tup[1])
    def set_current_position(self, pos):
        self.current_position = pos
    def set_current_heading(self, heading):
        self.current_heading = heading
    def set_path_coords(self, path_coords):
        self.path_coords = path_coords






# -------------------------------------------------- PLOTS -------------------------------------------------------------

    def error_plot(self, est_X, est_Y, type_):
        bound = self.p['boundary']
        alen = bound.real
        alen_linspace = np.linspace(0, alen, self.p['n_2'])
        [X, Y] = np.meshgrid(alen_linspace, alen_linspace)
        beta = get_beta(X + Y * 1j, bound, self.p).reshape(X.shape)

        wind_est = est_X + 1j * est_Y
        wind_est_2 = wind_est.reshape(X.shape)
        data = np.abs(beta - wind_est_2)

        plt.pcolor(X, Y, data, shading='auto')#, vmax=.25)
        title_ = type_ + " Error Plot Agent " + str(self.get_id()) + " " + str(self.p['counter_'])
        plt.title(title_)
        plt.colorbar()

        plt.xlabel('East (m)')
        plt.ylabel('North (m)')

        if self.p['save_plots']:
            if type_ == 'Non-Parametric':
                name_ = self.p['runs_dir'] + self.p['run_name'] + '/' + self.get_my_dir() + '/Non/Error/' + str(self.p['counter_']) + '.png'
            elif type_ == 'Parametric':
                name_ = self.p['runs_dir'] + self.p['run_name'] + '/' + self.get_my_dir() + '/Param/Error/' + str(self.p['counter_']) + '.png'
            elif type_ == 'Semi-Parametric':
                name_ = self.p['runs_dir'] + self.p['run_name'] + '/' + self.get_my_dir() + '/Semi/Error/' + str(self.p['counter_']) + '.png'
            plt.savefig(name_)

        if self.p['show_plots']:
            plt.show()
        plt.clf()

    # ----------------------------------------------- PLOTS ------------------------------------------------------------
    def quiver_plots(self, est_x, est_y, cov, type_, cov_on=True, semi=False):
        want_x = self.p['want'][:, 0]
        want_y = self.p['want'][:, 1]
        r = np.asarray( self.r )
        bound = self.p['boundary']
        alen = bound.real
        alen_linspace = np.linspace(0, alen, self.p['n_2'])
        [X, Y] = np.meshgrid(alen_linspace, alen_linspace)
        beta = get_beta(X + Y * 1j, bound, self.p).reshape(X.shape)
        q_len = 7
        U = q_len * beta.real + 0 * X
        V = q_len * beta.imag + 0 * Y

        if semi:
            wind_est = est_x + 1j * est_y
            wind_est_2 = wind_est.reshape(X.shape)
            r_in = X + Y * 1j
            f_param_2 = (get_estimated_beta(r_in, self.global_x_hat2_r, bound) + get_estimated_beta(r_in, self.global_x_hat2_i, bound) * 1j)
            wind_param = (wind_est_2 + f_param_2).reshape((wind_est_2.shape[0] * f_param_2.shape[0]))
            est_x = wind_param.real
            est_y = wind_param.imag

        fig, ax = plt.subplots()
        t = type_ + ' Field Estimate Agent ' + str(self.id) + ' ' + str(self.p['counter_'])
        plt.title(t)
        plt.quiver(X, Y, U, V, color='grey', pivot='tip')  # , scale=wind_scalar)
        Qv = ax.quiver(want_x, want_y, est_x, est_y, color='blue', pivot='tip')  # , scale=wind_scalar)

        if len(r.shape) == 0:
            plt.plot(r.real, r.imag, color='white', marker='o', markeredgecolor='red', markeredgewidth=2,markersize=12)
        else:
            for i in range(r.shape[0]):
                plt.plot(r.real[i], r.imag[i], color='white', marker='o', markeredgecolor='red', markeredgewidth=2, markersize=12)

        plt.xlabel('East (m)')
        plt.ylabel('North (m)')

        # Those two plot commands I have skipped --- problem?????
        if cov_on:
            x_tips = []
            y_tips = []
            for i in range(want_x.shape[0]):
                x_tips.append(want_x[i])  # + est_x_slot[i] )
                y_tips.append(want_y[i])  # + est_y_slot[i])
            x_np = np.asarray(x_tips)
            y_np = np.asarray(y_tips)
            diags = cov.diagonal()

            # Note that the patches won't be added to the axes, instead a collection will
            patches = [plt.Circle((x, y), r, color='black', fill=False) for x, y, r in zip(x_np, y_np, diags)]

            coll = matplotlib.collections.PatchCollection(patches, facecolors='none', edgecolors='black')
            ax.add_collection(coll)

            ax.margins(0.01)

        if self.p['save_plots']:
            if type_ == 'Non-Parametric':
                name_ = self.p['runs_dir'] + self.p['run_name'] + '/' + self.my_dir + '/Non/Quiver/' + str(self.p['counter_']) + '.png'
            elif type_ == 'Parametric':
                name_ = self.p['runs_dir'] + self.p['run_name'] + '/' + self.my_dir + '/Param/Quiver/' + str(self.p['counter_']) + '.png'
            elif type_ == 'Semi-Parametric':
                name_ = self.p['runs_dir'] + self.p['run_name'] + '/' + self.my_dir + '/Semi/Quiver/' + str(self.p['counter_']) + '.png'
            fig.savefig(name_, format="png", dpi=fig.dpi)

        if self.p['show_plots']:
            plt.show()

        plt.clf()
        plt.close(fig)

    def cov_heatmap(self, cov, type_, diag=True):
        title_ = 'Covariance Matrix for ' + type_ + ' ' + str(self.p['counter_'])
        if diag:
            d = np.diag(cov)
        else:
            d= cov
        d_shape = d.reshape(self.p['flow_x'].shape)
        plt.pcolor(self.p['flow_x'][0, :], self.p['flow_y'][:, 0], d_shape, shading='auto')  # , vmax=.25)
        plt.title(title_)
        plt.colorbar()
        plt.xlabel('East (m)')
        plt.ylabel('North (m)')

        if self.p['save_plots']:
            if type_ == 'Non-Parametric':
                name_ = self.p['runs_dir'] + self.p['run_name'] + '/' + self.get_my_dir() + '/Non/Heat/' + str(self.p['counter_']) + '.png'
            elif type_ == 'Parametric':
                name_ = self.p['runs_dir'] + self.p['run_name'] + '/' + self.get_my_dir() + '/Param/Heat/' + str(self.p['counter_']) + '.png'
            elif type_ == 'Semi-Parametric':
                name_ = self.p['runs_dir'] + self.p['run_name'] + '/' + self.get_my_dir() + '/Semi/Heat/' + str(self.p['counter_']) + '.png'
            plt.savefig(name_)
        if self.p['show_plots']:
            plt.show()

        plt.clf()

    def show(self, save_plots=False):
        want_x = self.p['want'][:, 0]
        want_y = self.p['want'][:, 1]
        # r = np.asarray( self.r )
        r = np.array(self.get_current_position_as_xy())
        bound = self.p['boundary']
        b_x = bound
        b_y = bound
        alen = bound
        alen_linspace = np.linspace(0, alen, self.p['n_2'])
        [X, Y] = np.meshgrid(alen_linspace, alen_linspace)
        beta = get_beta(X + Y * 1j, bound, self.p).reshape(X.shape)
        q_len = 7
        U = q_len * beta.real + 0 * X
        V = q_len * beta.imag + 0 * Y

        if self.p['run_dec_semi_exact']:
            est_x = self.semi_gp_x
            est_y = self.semi_gp_y

        fig, ax = plt.subplots()
        ax.set_xlim((-2, b_x + 2))
        ax.set_ylim((-2, b_y + 2))
        t = 'Show Agent ' + str(self.id) + ' ' + str(self.p['counter_'])
        plt.title(t)
        plt.quiver(X, Y, U, V, color='grey', pivot='tip')  # , scale=wind_scalar)
        if self.p['run_dec_semi_exact']:
            Qv = ax.quiver(want_x, want_y, est_x, est_y, color='blue', pivot='tip')  # , scale=wind_scalar)

        # # Plot Path to Goal
        # for coords in self.path_coords:
        #     plt.plot(coords[0], coords[1], color='white', marker='o', markeredgecolor='green' , markeredgewidth=2, markersize=12)

        circles = []
        if len(r.shape) == 0:
            # Plot Current Position
            plt.plot(r[0], r[1], color='white',marker='o',markeredgecolor='red',markeredgewidth=2,markersize=12)
            circles.append(plt.Circle((r[0], r[1]), self.p['neighbor_radius'], color='firebrick', fill=False))
            if self.p['greedy_path_planning']:
                circles.append(plt.Circle((r[0], r[1]), self.p['greedy_radius'], color='lime', fill=False))
            # Plot Final Goal Position
            # f = self.final_goal_position
            # plt.plot(f.real, f.imag, color='white',marker='o',markeredgecolor='gold',markeredgewidth=2,markersize=12)
        else:
            for i in range(r.shape[0]):
                plt.plot(r[i][0], r[i][1], color='white', marker='o', markeredgecolor='red', markeredgewidth=2, markersize=12)

        for circle in circles:
            ax.add_patch(circle)

        # Plot obstacles
        for obs, rad in zip(self.known_obstacles, self.obstacle_radii):
            plt.plot(obs[0], obs[1], color='black', marker='o', markeredgewidth=2, markersize=12)
        # Plot K points
        for point in self.K_xy_points:
            plt.plot(point[0], point[1], color='white', marker='o', markeredgecolor='magenta', markeredgewidth=1, markersize=6)

        plt.xlabel('East (m)')
        plt.ylabel('North (m)')

        # # Those two plot commands I have skipped --- problem?????
        # x_tips = []
        # y_tips = []
        # for i in range(want_x.shape[0]):
        #     x_tips.append(want_x[i])  # + est_x_slot[i] )
        #     y_tips.append(want_y[i])  # + est_y_slot[i])
        # x_np = np.asarray(x_tips)
        # y_np = np.asarray(y_tips)
        # diags = self.semi_gp_covariance.diagonal()
        #
        # # Note that the patches won't be added to the axes, instead a collection will
        # patches = [plt.Circle((x, y), r, color='black', fill=False) for x, y, r in zip(x_np, y_np, diags)]
        #
        # coll = matplotlib.collections.PatchCollection(patches, facecolors='none', edgecolors='black')
        # ax.add_collection(coll)

        ax.margins(0.01)

        # if self.p['save_plots']:
        #     if type_ == 'Non-Parametric':
        #         name_ = self.p['runs_dir'] + self.p['run_name'] + '/' + self.my_dir + '/Non/Quiver/' + str(self.p['counter_']) + '.png'
        #     elif type_ == 'Parametric':
        #         name_ = self.p['runs_dir'] + self.p['run_name'] + '/' + self.my_dir + '/Param/Quiver/' + str(self.p['counter_']) + '.png'
        #     elif type_ == 'Semi-Parametric':
        #         name_ = self.p['runs_dir'] + self.p['run_name'] + '/' + self.my_dir + '/Semi/Quiver/' + str(self.p['counter_']) + '.png'
        #     fig.savefig(name_, format="png", dpi=fig.dpi)

        if save_plots:
            agent_name = "Agent_" + str(self.id)
            name_ = self.p['runs_dir'] + self.p['run_name'] + '/' + self.my_dir + '/Semi/Quiver/' + str(self.p['counter_']) + '.png'
            fig.savefig(name_, format="png", dpi=fig.dpi)
        else:
            plt.show()

        plt.clf()
        plt.close(fig)
