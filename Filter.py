import numpy as np


class Filter(object):
    def __init__(self, p, type_):
        self.nb = p['nb']
        self.F_i = p['F_i']
        self.F_r = p['F_r']
        self.Q_i = p['Q_i']
        self.Q_r = p['Q_r']
        self.R_i = p['R_i']
        self.Y_i_cen = p['Y_i_cen']
        self.Y_r_cen = p['Y_r_cen']
        self.num_part = p['num_part']
        self.boundary = p['boundary']
        self.t_hat_r_cen = p['t_hat_r_cen']
        self.t_hat_i_cen = p['t_hat_i_cen']
        self.type_ = type_

    def update_y(self, p, C_imag, y_imag, Y_i, t_hat_i):
        Y_tilda_i = np.linalg.inv(np.matmul(np.matmul(p['F_i'], np.linalg.inv(Y_i)), p['F_i'].transpose()) + p['Q_i'])
        t_tilda_hat_i = np.matmul(Y_tilda_i, (np.matmul(np.matmul(p['F_i'], np.linalg.inv(Y_i)), t_hat_i)))
        Y_i = Y_tilda_i + C_imag
        t_hat_i = t_tilda_hat_i + y_imag
        P_i = np.linalg.inv(Y_i)

        x_hat2_i = np.matmul(P_i, t_hat_i)  # estimated imag (y) coefficients of the flowfield estimate
        return x_hat2_i, Y_i, t_hat_i

    def update_x(self, p, C_real, y_real, Y_r, t_hat_r):
        Y_tilda_r = np.linalg.inv(np.matmul(np.matmul(p['F_r'], np.linalg.inv(Y_r)), p['F_r'].transpose()) + p['Q_r'])
        t_tilda_hat_r = np.matmul(Y_tilda_r, (np.matmul(np.matmul(p['F_r'], np.linalg.inv(Y_r)), t_hat_r)))
        Y_r = Y_tilda_r + C_real
        t_hat_r = t_tilda_hat_r + y_real
        P_r = np.linalg.inv(Y_r)

        x_hat2_r = np.matmul(P_r, t_hat_r)  # estimated imag (y) coefficients of the flowfield estimate
        return x_hat2_r, Y_r, t_hat_r