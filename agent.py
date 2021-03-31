import time
import numpy as np
import matplotlib.collections
import matplotlib.pyplot as plt
from ode import get_beta, get_estimated_beta
from matplotlib.collections import EllipseCollection
from calc_error import non_parametric_error, semi_parametric_error
from cov_intersection.covariance_intersection import CovarianceIntersection
from cov_intersection.improved_fast_ci import ImprovedCovarianceIntersection
from cov_intersection.inverse_covariance_intersection import InverseCovarianceIntersection

def create_agents(p):
    # Create Agent Objects
    agents = [Agent(p, i) for i in range(p['num_part'])]
    for agent in agents:
        # agent.set_y_i(p['Y_i_dec'])
        # agent.set_y_r(p['Y_r_dec'])
        agent.set_local_Y_i(p['Y_i_dec'])
        agent.set_local_Y_r(p['Y_r_dec'])
        agent.set_global_Y_i(p['Y_i_dec'])
        agent.set_global_Y_r(p['Y_r_dec'])
        agent.set_t_hat_i(p['t_hat_i_dec'])
        agent.set_t_hat_r(p['t_hat_r_dec'])
    return agents

class Agent:
    def __init__(self, p, id):
        self.p = p
        self.id = id
        self.r, self.z, self.C_i, self.C_r, self.y_i_vec, self.y_r_vec = None, None, None, None, None, None
        # self.x_hat2_r, self.x_hat2_i, self.param_spatial_cov_r, self.param_spatial_cov_i = None, None, None, None
        self.param_spatial_cov_r, self.param_spatial_cov_i = None, None
        self.gp_x, self.gp_y, self.gp_covariance = None, None, None
        self.semi_gp_x, self.semi_gp_y, self.semi_gp_covariance = None, None, None
        self.rec_gp_x, self.rec_gp_y, self.rec_gp_covariance = [], [], []
        self.semi_rec_gp_x, self.semi_rec_gp_y, self.semi_rec_gp_covariance = [], [], []
        self.semi_error, self.param_error, self.non_param_error = None, None, None
        # self.Y_r = np.eye(p['nb']) * 0.01 # parametric prior for (P)^-1 matrix
        # self.Y_i = np.eye(p['nb']) * 0.01
        self.t_hat_r = np.zeros((p['nb'],))
        self.t_hat_i = np.zeros((p['nb'],))
        self.wind_field_meas = np.asarray([])
        self.wind_field_meas_res = np.asarray([])
        self.added_wind_field = np.asarray([])
        self.message_counter = 0
        self.last_received = -1
        self.param_err_pre, self.param_err_post, self.semi_err_pre, self.semi_err_post = [], [], [], []
        self.non_param_err_pre, self.non_param_err_post, self.total_cov_sums, self.mean_x_sum_pre = [], [], [], []
        self.mean_y_sum_pre, self.mean_x_sum_post, self.mean_y_sum_post = [], [], []
        self.my_dir = None
        # dhif init
        self.rec_Xi_r, self.rec_Xi_i, self.rec_xi_r, self.rec_xi_i, self.rec_S_r = [], [], [], [], []
        self.rec_S_i, self.rec_y_r, self.rec_y_i = [], [], []
        self.my_Xi_r, self.my_Xi_i, self.my_xi_r, self.my_xi_i, self.my_S_r = None, None, None, None, None
        self.my_S_i, self.my_y_r, self.my_y_i = None, None, None
        # Path Planning
        self.goal_position = self.p['goal_positions'][self.id]
        self.current_position = self.p['r_0'][self.id]
        self.current_heading = self.p['theta_d'][self.id]
        self.path_coords = []
        self.known_obstacles = [] # This is (x,y) coords of where the obstacles are
        self.obstacle_radii = [] # floats that describe the radius of each obstacle
        # From Other Agents
        self.rec_paths = {} # this is a dict that has all the received paths from other agents with their id as key

        # Decentralized DHIF Stuff
        self.local_x_hat2_r, self.local_x_hat2_i, self.local_Y_r, self.local_Y_i = None, None, None, None
        self.global_x_hat2_r, self.global_x_hat2_i, self.global_Y_r, self.global_Y_i = None, None, None, None
        self.dhif_dict = {} # this is a dictionary of received messages from other agents by agent id


    # ------------------------------------------------- PATH PLANNING --------------------------------------------------
    def get_distance_to_goal(self):
        return ( (self.current_position.real - self.goal_position.real)**2 + (self.current_position.imag - self.goal_position.imag)**2 )**(1 / 2)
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
        return ((p1[0] - p2[0])**2 + (p1[1] - p2[1])**2)**(1 / 2)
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
            self.rec_Xi_r.append(self.dhif_dict[key][0])
            self.rec_Xi_i.append(self.dhif_dict[key][1])
            self.rec_xi_r.append(self.dhif_dict[key][2])
            self.rec_xi_i.append(self.dhif_dict[key][3])
            self.rec_S_r.append(self.dhif_dict[key][4])
            self.rec_S_i.append(self.dhif_dict[key][5])
            self.rec_y_r.append(self.dhif_dict[key][6])
            self.rec_y_i.append(self.dhif_dict[key][7])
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

        if self.p['all_intersection_algs']:
            inter_algs = self.get_inter_algs()
            inter_err, inter_results = [], []
            for inter in inter_algs:
                est_x = self.gp_x
                est_y = self.gp_y
                cov = self.gp_covariance
                inner_time = time.time()
                for i in range(len(self.rec_gp_x)):
                    old_cov = cov
                    rec_x, rec_y, rec_cov = self.rec_gp_x[i], self.rec_gp_y[i], self.rec_gp_covariance[i]
                    est_x, cov_x = inter.fuse(est_x, old_cov, rec_x, rec_cov)
                    est_y, cov = inter.fuse(est_y, old_cov, rec_y, rec_cov)
                inter_err.append( non_parametric_error( est_x, est_y, self.p ) )
                inter_results.append( (est_x, est_y, cov) )
                print("Inner time: %s" % str(time.time()-inner_time))

            # Fast CI Portion
            inner_time = time.time()
            self.rec_gp_x.append(self.gp_x)
            self.rec_gp_y.append(self.gp_y)
            self.rec_gp_covariance.append(self.gp_covariance)
            fast_x, _ = fast_ci.fuse( self.rec_gp_x, self.rec_gp_covariance )
            fast_y, fast_cov = fast_ci.fuse(self.rec_gp_y, self.rec_gp_covariance)
            inter_err.append( non_parametric_error( fast_x, fast_y, self.p) )
            inter_results.append( ( fast_x, fast_y, fast_cov ) )
            print("Inner time: %s" % str(time.time() - inner_time))

            inter_algs.append(fast_ci)
            for err, result, alg in zip(inter_err, inter_results, inter_algs):
                if alg.performance_version == 1:
                    inter_type = 'Trace'
                else:
                    inter_type = 'Determinant'
                print("Covariance Intersection version: %s %s" % (alg.algorithm_name, inter_type))
                print("Error: %s" % str(err))

            self.set_gp_x(inter_results[self.p['intersection']][0])
            self.set_gp_y(inter_results[self.p['intersection']][1])
            self.set_gp_covariance(inter_results[self.p['intersection']][2])
            self.non_param_error = non_parametric_error(self.get_gp_x(), self.get_gp_y(), self.p)

        else:
            self.rec_gp_x.append(self.gp_x)
            self.rec_gp_y.append(self.gp_y)
            self.rec_gp_covariance.append(self.gp_covariance)
            fast_x, _ = fast_ci.fuse(self.rec_gp_x, self.rec_gp_covariance)
            fast_y, fast_cov = fast_ci.fuse(self.rec_gp_y, self.rec_gp_covariance)
            self.set_gp_x(fast_x)
            self.set_gp_y(fast_y)
            self.set_gp_covariance(fast_cov)
            self.non_param_error = non_parametric_error(self.get_gp_x(), self.get_gp_y(), self.p)
            # print("Covariance Intersection version: %s %s" % (fast_ci.algorithm_name, 'Determinant'))
            # print("Error: %s" % str(self.non_param_error))
        # print("Outer time: %s\n" % str(time.time()-outer_time))
        return

    def semi_cov_intersection_update(self):
        fast_ci = ImprovedCovarianceIntersection()  # determinant
        self.semi_rec_gp_x.append(self.semi_gp_x)
        self.semi_rec_gp_y.append(self.semi_gp_y)
        self.semi_rec_gp_covariance.append(self.semi_gp_covariance)
        fast_x, _ = fast_ci.fuse(self.semi_rec_gp_x, self.semi_rec_gp_covariance)
        fast_y, fast_cov = fast_ci.fuse(self.semi_rec_gp_y, self.semi_rec_gp_covariance)
        self.set_semi_gp_x(fast_x)
        self.set_semi_gp_y(fast_y)
        self.set_semi_gp_covariance(fast_cov)
        # self.semi_error = semi_parametric_error(self.get_semi_gp_x(), self.get_semi_gp_y(), self.get_x_hat2_r(), self.get_x_hat2_i(), self.p, murphy_check=self.p['murphy_semi'])
        self.semi_error = semi_parametric_error(self.get_semi_gp_x(), self.get_semi_gp_y(), self.get_global_x_hat2_r(),
                                                self.get_global_x_hat2_i(), self.p, murphy_check=self.p['murphy_semi'])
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


    def increment_message_counter(self):
        self.message_counter += 1
    def append_pre_param(self, err):
        self.param_err_pre.append(err)
    def append_post_param(self, err):
        self.param_err_post.append(err)
    def append_pre_semi(self, err):
        self.semi_err_pre.append(err)
    def append_post_semi(self, err):
        self.semi_err_post.append(err)
    def append_pre_non_param(self, err):
        self.non_param_err_pre.append(err)
    def append_post_non_param(self, err):
        self.non_param_err_post.append(err)
    def append_received_gp_x(self, x):
        self.rec_gp_x.append(x)
    def append_received_gp_y(self, y):
        self.rec_gp_y.append(y)
    def append_received_gp_cov(self, cov):
        self.rec_gp_covariance.append(cov)
    def append_received_semi_gp_x(self, x):
        self.semi_rec_gp_x.append(x)
    def append_received_semi_gp_y(self, y):
        self.semi_rec_gp_y.append(y)
    def append_received_semi_gp_cov(self, cov):
        self.semi_rec_gp_covariance.append(cov)
    def reset_received_gp(self):
        self.rec_gp_x, self.rec_gp_y, self.rec_gp_covariance = [], [], []
    def reset_received_semi_gp(self):
        self.semi_rec_gp_x, self.semi_rec_gp_y, self.semi_rec_gp_covariance = [], [], []
    def reset_dhif_rec(self):
        self.rec_Xi_r, self.rec_Xi_i, self.rec_xi_r, self.rec_xi_i, self.rec_S_r, self.rec_S_i, self.rec_y_r, self.rec_y_i = [], [], [], [], [], [], [], []
    def reset_dhif_local(self):
        self.my_Xi_r, self.my_Xi_i, self.my_xi_r, self.my_xi_i = None, None, None, None
        self.my_S_r, self.my_S_i, self.my_y_r, self.my_y_i = None, None, None, None
    def add_rec_path(self, id, path):
        self.rec_paths[id] = path
    def add_known_obstacles(self, obs, rad):
        self.known_obstacles.append(obs)
        self.obstacle_radii.append(rad)
    def reset_obstacles(self):
        self.known_obstacles, self.obstacle_radii = [], []

    # Getters
    def get_id(self):
        return self.id
    # def get_y_r(self):
    #     return self.Y_r
    # def get_y_i(self):
    #     return self.Y_i
    def get_t_hat_r(self):
        return self.t_hat_r
    def get_t_hat_i(self):
        return self.t_hat_i
    def get_position(self):
        return self.r
    def get_z(self):
        return self.z
    # def get_x_hat2_r(self):
    #     return self.x_hat2_r
    # def get_x_hat2_i(self):
    #     return self.x_hat2_i
    def get_param_spatial_cov_r(self):
        return self.param_spatial_cov_r
    def get_param_spatial_cov_i(self):
        return self.param_spatial_cov_i
    def get_semi_error(self):
        return self.semi_error
    def get_param_error(self):
        return self.param_error
    def get_non_param_error(self):
        return self.non_param_error
    def get_gp_x(self):
        return self.gp_x
    def get_gp_y(self):
        return self.gp_y
    def get_gp_covariance(self):
        return self.gp_covariance
    def get_semi_gp_x(self):
        return self.semi_gp_x
    def get_semi_gp_y(self):
        return self.semi_gp_y
    def get_semi_gp_covariance(self):
        return self.semi_gp_covariance
    def get_wind_field_meas(self):
        return self.wind_field_meas
    def get_wind_field_meas_res(self):
        return self.wind_field_meas_res
    def get_added_wind_field(self):
        return self.added_wind_field
    def get_message_counter(self):
        return self.message_counter
    def get_C_i(self):
        return self.C_i
    def get_C_r(self):
        return self.C_r
    def get_y_i_vec(self):
        return self.y_i_vec
    def get_y_r_vec(self):
        return self.y_r_vec
    def get_last_received(self):
        return self.last_received
    def get_param_err_pre_list(self):
        return self.param_err_pre
    def get_param_err_post_list(self):
        return self.param_err_post
    def get_semi_param_err_pre_list(self):
        return self.semi_err_pre
    def get_semi_param_err_post_list(self):
        return self.semi_err_post
    def get_non_param_err_pre_list(self):
        return self.non_param_err_pre
    def get_non_param_err_post_list(self):
        return self.non_param_err_post
    def get_my_dir(self):
        return self.my_dir
    def get_goal_position(self):
        return self.goal_position
    def get_goal_position_as_xy(self):
        return (self.goal_position.real, self.goal_position.imag)
    def get_current_position(self):
        return self.current_position
    def get_current_position_as_xy(self):
        return (self.current_position.real, self.current_position.imag)
    def get_current_heading(self):
        return self.current_heading
    def get_path_coords(self):
        return self.path_coords
    def get_rec_paths(self):
        return self.rec_paths
    def get_rec_path_by_id(self, id):
        return self.rec_paths[id]
    def get_known_obstacles(self):
        return self.known_obstacles
    def get_obstacle_radii(self):
        return self.obstacle_radii
    # Decentralized DHIF
    def get_local_x_hat2_r(self):
        return self.local_x_hat2_r
    def get_local_x_hat2_i(self):
        return self.local_x_hat2_i
    def get_global_x_hat2_r(self):
        return self.global_x_hat2_r
    def get_global_x_hat2_i(self):
        return self.global_x_hat2_i
    def get_local_Y_r(self):
        return self.local_Y_r
    def get_local_Y_i(self):
        return self.local_Y_i
    def get_global_Y_r(self):
        return self.global_Y_r
    def get_global_Y_i(self):
        return self.global_Y_i


    # Setters
    # def set_y_r(self, y_r):
    #     self.Y_r = y_r
    # def set_y_i(self, y_i):
    #     self.Y_i = y_i
    def set_t_hat_r(self, t_hat_r):
        self.t_hat_r = t_hat_r
    def set_t_hat_i(self, t_hat_i):
        self.t_hat_i = t_hat_i
    def set_position(self, r):
        self.r = r
    def set_z(self, z):
        self.z = z
    # def set_x_hat2_r(self, x_hat2_r):
    #     self.x_hat2_r = x_hat2_r
    # def set_x_hat2_i(self, x_hat2_i):
    #     self.x_hat2_i = x_hat2_i
    def set_param_spatial_cov_r(self, param_spatial_cov_r):
        self.param_spatial_cov_r = param_spatial_cov_r
    def set_param_spatial_cov_i(self, param_spatial_cov_i):
        self.param_spatial_cov_i = param_spatial_cov_i
    def set_semi_error(self, semi_error):
        self.semi_error = semi_error
    def set_param_error(self, param_error):
        self.param_error = param_error
    def set_non_param_error(self, non_param_error):
        self.non_param_error = non_param_error
    def set_gp_x(self, gp_x):
        self.gp_x = gp_x
    def set_gp_y(self, gp_y):
        self.gp_y = gp_y
    def set_gp_covariance(self, gp_covariance):
        self.gp_covariance = gp_covariance
    def set_semi_gp_x(self, semi_gp_x):
        self.semi_gp_x = semi_gp_x
    def set_semi_gp_y(self, semi_gp_y):
        self.semi_gp_y = semi_gp_y
    def set_semi_gp_covariance(self, semi_gp_covariance):
        self.semi_gp_covariance = semi_gp_covariance
    def set_wind_field_meas(self, wind_field_meas):
        self.wind_field_meas = wind_field_meas
    def set_wind_field_meas_res(self, wind_field_meas_res):
        self.wind_field_meas_res = wind_field_meas_res
    def set_added_wind_field(self, added_wind_field):
        self.added_wind_field = added_wind_field
    def set_C_i(self, C_i):
        self.C_i = C_i
    def set_C_r(self, C_r):
        self.C_r = C_r
    def set_y_i_vec(self, y_i_vec):
        self.y_i_vec = y_i_vec
    def set_y_r_vec(self, y_r_vec):
        self.y_r_vec = y_r_vec
    def set_my_local_dhif(self, Xi_r, Xi_i, xi_r, xi_i, S_r, S_i, y_r, y_i):
        self.my_Xi_r = Xi_r
        self.my_Xi_i = Xi_i
        self.my_xi_r = xi_r
        self.my_xi_i = xi_i
        self.my_S_r = S_r
        self.my_S_i = S_i
        self.my_y_r = y_r
        self.my_y_i = y_i
    def set_last_received(self, seq):
        self.last_received = seq
    def set_all_gp(self, x, y, cov):
        self.set_gp_x(x)
        self.set_gp_y(y)
        self.set_gp_covariance(cov)
    def set_all_semi_gp(self, x, y, cov):
        self.set_semi_gp_x(x)
        self.set_semi_gp_y(y)
        self.set_semi_gp_covariance(cov)
    def set_my_dir(self, dir):
        self.my_dir = dir
    def set_goal_position(self, pos):
        self.goal_position = pos
    def set_goal_position_from_xy_tup(self, xy_tup):
        self.goal_position = (xy_tup[0] + 1j * xy_tup[1])
    def set_current_position(self, pos):
        self.current_position = pos
    def set_current_heading(self, heading):
        self.current_heading = heading
    def set_path_coords(self, path_coords):
        self.path_coords = path_coords

    # Decentralized DHIF
    def set_local_x_hat2_r(self, local_x_hat_r):
        self.local_x_hat2_r = local_x_hat_r
    def set_local_x_hat2_i(self, local_x_hat_i):
        self.local_x_hat2_i = local_x_hat_i
    def set_global_x_hat2_r(self, global_x_hat_r):
        self.global_x_hat2_r = global_x_hat_r
    def set_global_x_hat2_i(self, global_x_hat_i):
        self.global_x_hat2_i = global_x_hat_i
    def set_local_Y_r(self, local_Y_r):
        self.local_Y_r = local_Y_r
    def set_local_Y_i(self, local_Y_i):
        self.local_Y_i = local_Y_i
    def set_global_Y_r(self, global_Y_r):
        self.global_Y_r = global_Y_r
    def set_global_Y_i(self, global_Y_i):
        self.global_Y_i = global_Y_i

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
        r = np.asarray( self.get_position() )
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
            f_param_2 = (get_estimated_beta(r_in, self.get_global_x_hat2_r(), bound) + get_estimated_beta(r_in, self.get_global_x_hat2_i(), bound) * 1j)
            wind_param = (wind_est_2 + f_param_2).reshape((wind_est_2.shape[0] * f_param_2.shape[0]))
            est_x = wind_param.real
            est_y = wind_param.imag

        fig, ax = plt.subplots()
        t = type_ + ' Field Estimate Agent ' + str(self.get_id()) + ' ' + str(self.p['counter_'])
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
                name_ = self.p['runs_dir'] + self.p['run_name'] + '/' + self.get_my_dir() + '/Non/Quiver/' + str(self.p['counter_']) + '.png'
            elif type_ == 'Parametric':
                name_ = self.p['runs_dir'] + self.p['run_name'] + '/' + self.get_my_dir() + '/Param/Quiver/' + str(self.p['counter_']) + '.png'
            elif type_ == 'Semi-Parametric':
                name_ = self.p['runs_dir'] + self.p['run_name'] + '/' + self.get_my_dir() + '/Semi/Quiver/' + str(self.p['counter_']) + '.png'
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