import time
import numpy as np
from covariance_intersection import CovarianceIntersection
from improved_fast_ci import ImprovedCovarianceIntersection
from calc_error import non_parametric_error, semi_parametric_error
from inverse_covariance_intersection import InverseCovarianceIntersection

def create_agents(p):
    # Create Agent Objects
    agents = [Agent(p, i) for i in range(p['num_part'])]
    for agent in agents:
        agent.set_y_i(p['Y_i_dec'])
        agent.set_y_r(p['Y_r_dec'])
        agent.set_t_hat_i(p['t_hat_i_dec'])
        agent.set_t_hat_r(p['t_hat_r_dec'])
    return agents

class Agent:
    def __init__(self, p, id):
        self.p = p
        self.id = id
        self.r = None
        self.z = None
        self.C_i = None
        self.C_r = None
        self.y_i_vec = None
        self.y_r_vec = None
        self.x_hat2_r = None
        self.x_hat2_i = None
        self.gp_x = None
        self.gp_y = None
        self.gp_covariance = None
        self.rec_gp_x = []
        self.rec_gp_y = []
        self.rec_gp_covariance = []
        self.semi_gp_x = None
        self.semi_gp_y = None
        self.semi_gp_covariance = None
        self.semi_rec_gp_x = []
        self.semi_rec_gp_y = []
        self.semi_rec_gp_covariance = []
        self.semi_error = None
        self.param_error = None
        self.non_param_error = None
        self.Y_r = np.eye(p['nb']) * 0.01
        self.Y_i = np.eye(p['nb']) * 0.01
        self.t_hat_r = np.zeros((p['nb'],))
        self.t_hat_i = np.zeros((p['nb'],))
        self.wind_field_meas = np.asarray([])
        self.wind_field_meas_res = np.asarray([])
        self.message_counter = 0
        self.last_received = -1
        self.param_err_pre = []
        self.param_err_post = []
        self.semi_err_pre = []
        self.semi_err_post = []
        self.non_param_err_pre = []
        self.non_param_err_post = []
        self.total_cov_sums = []
        self.mean_x_sum_pre = []
        self.mean_y_sum_pre = []
        self.mean_x_sum_post = []
        self.mean_y_sum_post = []

    def get_inter_algs(self):
        cov_int_tr = CovarianceIntersection(1) # trace
        cov_int_det = CovarianceIntersection(2) # determinant
        inv_int_tr = InverseCovarianceIntersection(1) # trace
        inv_int_det = InverseCovarianceIntersection(2) # determinant
        return [cov_int_tr, cov_int_det, inv_int_tr, inv_int_det]

    # fast_mu_appended, fast_cov_appended = fast_ci.fuse([fast_mu_fused, mu_appended], [fast_cov_fused, cov_appended])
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
        self.semi_error = semi_parametric_error(self.get_semi_gp_x(), self.get_semi_gp_y(), self.get_x_hat2_r(), self.get_x_hat2_i(), self.p)
        return


    def __str__(self):
        agent_str = "Agent Summary: "
        agent_str = agent_str + "\n\tPosition: " + str(self.r)
        agent_str = agent_str + "\n\tz: " + str(self.z)
        agent_str = agent_str + "\n\tx_hat2_r: " + str(self.x_hat2_r)
        agent_str = agent_str + "\n\tx_hat2_i: " + str(self.x_hat2_i)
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

    # Getters
    def get_id(self):
        return self.id
    def get_y_r(self):
        return self.Y_r
    def get_y_i(self):
        return self.Y_i
    def get_t_hat_r(self):
        return self.t_hat_r
    def get_t_hat_i(self):
        return self.t_hat_i
    def get_position(self):
        return self.r
    def get_z(self):
        return self.z
    def get_x_hat2_r(self):
        return self.x_hat2_r
    def get_x_hat2_i(self):
        return self.x_hat2_i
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

    # Setters
    def set_y_r(self, y_r):
        self.Y_r = y_r
    def set_y_i(self, y_i):
        self.Y_i = y_i
    def set_t_hat_r(self, t_hat_r):
        self.t_hat_r = t_hat_r
    def set_t_hat_i(self, t_hat_i):
        self.t_hat_i = t_hat_i
    def set_position(self, r):
        self.r = r
    def set_z(self, z):
        self.z = z
    def set_x_hat2_r(self, x_hat2_r):
        self.x_hat2_r = x_hat2_r
    def set_x_hat2_i(self, x_hat2_i):
        self.x_hat2_i = x_hat2_i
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
    def set_C_i(self, C_i):
        self.C_i = C_i
    def set_C_r(self, C_r):
        self.C_r = C_r
    def set_y_i_vec(self, y_i_vec):
        self.y_i_vec = y_i_vec
    def set_y_r_vec(self, y_r_vec):
        self.y_r_vec = y_r_vec
    def set_last_received(self, seq):
        self.last_received = seq
    def set_all_gp(self, x, y, cov):
        self.set_gp_x(x)
        self.set_gp_y(y)
        self.set_gp_covariance(cov)