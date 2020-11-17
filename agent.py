import numpy as np

class Agent:
    def __init__(self, p):
        self.p = p
        self.r = None
        self.z = None
        self.x_hat2_r = None
        self.x_hat2_i = None
        self.gp_x = None
        self.gp_y = None
        self.gp_covariance = None
        self.semi_gp_x = None
        self.semi_gp_y = None
        self.semi_gp_covariance = None
        self.semi_error = None
        self.param_error = None
        self.non_param_error = None
        self.Y_r = np.eye(p['nb']) * 0.01
        self.Y_i = np.eye(p['nb']) * 0.01
        self.t_hat_r = np.zeros((p['nb'],))
        self.t_hat_i = np.zeros((p['nb'],))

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



    # Getters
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