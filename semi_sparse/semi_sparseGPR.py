import math
import scipy
import numpy as np
from calc_error import get_cos_vector
from semi_sparse.parameter_optimization import opt_main

'''
    Some code adapted from http://krasserm.github.io/2020/12/12/gaussian-processes-sparse/
    had to use jax == 1.77 and jaxlib == 1.57
'''

class semi_SGPR:
    def __init__(self, p, id, title=""):
        self.p = p
        self.num_inducing_points = p['num_inducing_points']
        self.theta = [1.0, 1.0]
        self.theta_r = [1.0, 1.0]
        self.theta_i = [1.0, 1.0]
        self.X_r, self.X_i, self.y_r, self.y_i = None, None, None, None
        self.mean_r, self.mean_i, self.cov_r, self.cov_i, self.cov = None, None, None, None, None
        self.wind_sensor_error = p['wind_sensor_error'] #0.2
        self.X_ur = np.linspace(0, p['boundary'].real, self.num_inducing_points).reshape(-1, 1)
        self.X_ui = np.linspace(0, p['boundary'].imag, self.num_inducing_points).reshape(-1, 1)
        self.X_ur = np.asarray([])
        self.X_ui = np.asarray([])
        self.id = id
        self.theta = [self.p['sigma_f'], self.p['length_scale']]

        if title == "":
            self.title = "Agent " + str(self.id) + " Semi SGPR"
        else:
            self.title = title

    def update_data(self, X, y, change_U=True):
        self.X_r = np.asarray( X ).reshape(-1, 1).real
        self.X_i = np.asarray( X ).reshape(-1, 1).imag
        self.y_r = np.asarray( y ).reshape(-1, 1).real
        self.y_i = np.asarray( y ).reshape(-1, 1).imag

        # if self.X_ur.shape[0] < self.num_inducing_points:  # meaning we haven't optimized points yet
        if self.p['counter_'] < self.num_inducing_points:
            self.X_ur = self.X_r.copy()
            self.X_ui = self.X_i.copy()

        # if change_U:
        #     if self.X_r.shape[0] >= self.num_inducing_points:
        #         # randomly choose x,y points that we've measured from as our initial inducing points
        #         combined = np.concatenate((self.X_r, self.X_i), axis=1)
        #         indices = np.random.choice(combined.shape[0], size=self.num_inducing_points, replace=False)
        #         sample = combined[indices]
        #         self.X_ur, self.X_ui = np.split(sample, 2, axis=1)
        #         # self.X_ur = np.asarray(rnd.sample(list(self.X_r), self.num_inducing_points))
        #         # self.X_ui = np.asarray(rnd.sample(list(self.X_i), self.num_inducing_points))
        #     else:
        #         self.X_ur = self.X_r.copy()
        #         self.X_ui = self.X_i.copy()

    def add_temp_inducing(self, new_X, new_y):
        self.X_ur = np.asarray( self.X_ur.flatten().tolist() + new_X ).reshape(-1, 1).real
        self.X_ui = np.asarray( self.X_ui.flatten().tolist() + new_X ).reshape(-1, 1).imag

    def random_point_samples(self):
        combined = np.concatenate((self.X_r, self.X_i), axis=1)
        indices = np.random.choice(combined.shape[0], size=self.num_inducing_points, replace=False)
        sample = combined[indices]
        self.X_ur, self.X_ui = np.split(sample, 2, axis=1)

    def optimize_params_and_inducing(self, seeds=None):
        Xs = [self.X_r, self.X_i]
        ys = [self.y_r, self.y_i]

        if seeds is None:
            self.random_point_samples()  # this choose a random spread of points throughout all the data points we have
            Us = [np.asarray(self.X_ur), np.asarray(self.X_ui)]
            theta, X_ur, X_ui = opt_main(Xs, ys, Us, list(self.theta), self.p, title=self.title)
            theta, X_ur, X_ui = np.asarray(theta), np.asarray(X_ur), np.asarray(X_ui)

            self.X_ur = np.asarray(X_ur)
            self.X_ui = np.asarray(X_ui)

        else:
            Us = [seeds[:, 0].reshape(-1, 1), seeds[:, 1].reshape(-1, 1)]
            self.X_ur = np.asarray(Us[0])
            self.X_ui = np.asarray(Us[1])

        # theta, X_ur, X_ui = opt_main(Xs, ys, Us, list(self.theta), self.p, title=self.title)
        # theta, X_ur, X_ui = np.asarray(theta), np.asarray(X_ur), np.asarray(X_ui)
        #
        # self.X_ur = np.asarray(X_ur)
        # self.X_ui = np.asarray(X_ui)

        # self.theta = theta
        self.theta = np.asarray([self.p['sigma_f'], self.p['length_scale']])

    def semi_prediction(self, b_coeffs_r, b_coeffs_i, G_inv_r, G_inv_i, X_test=None):
        '''
            This is the prediction step as outlined in
            https://gpflow.readthedocs.io/en/master/notebooks/theory/SGPR_notes.html#Marginal-likelihood-bound
            We follow their choices for stability and scalability
            Calculates Lambda, m, K_uu, inv_K_uu, K_uf, K_fu, K_su, K_us, A, B, L_B, c, and the mean
        '''
        if X_test is None:
            X_test = self.p['want']

        # ---- Combine x and y ----
        X_u_comb = np.concatenate((self.X_ur, self.X_ui), axis=1)
        X_comb = np.concatenate((self.X_r, self.X_i), axis=1)

        # ---- Compute both phi matrices ----
        complex_u = (self.X_ur + 1j * self.X_ui)  # gets complex value for the positions we've been
        phi = self.get_phi(complex_u, b_coeffs_r, self.p)                               # m x nb shape
        phi_s = self.get_phi_s(b_coeffs_r, X_test, self.p)                              # test_points x nb shape

        # ---- Build K_mm ----
        w_sensor_err = self.p['wind_sensor_error']
        K_mm = self.vectorized(X_u_comb, self.p) + self.jitter(self.X_ur.shape[0]) #+ (w_sensor_err * np.eye(self.X_ur.shape[0]))      # m x m
        L = np.linalg.cholesky(K_mm)                                                   # m x m

        # ---- Build K_mn ----
        K_mn = self.create_Ks_matrix(X_u_comb, X_comb, self.p)                          # m x n
        K_nm = K_mn.T

        # ---- Build K_su and K_ss ----
        K_su = self.create_Ks_matrix(X_test, X_u_comb, self.p)                          # s x m
        K_us = K_su.T                                                                   # m x s
        K_ss = self.vectorized(X_test, self.p)                                          # s x s

        # ---- Build c vectors ----
        A = scipy.linalg.solve_triangular(L, K_mn, lower=True) / self.wind_sensor_error   # m x n
        AAT = A @ A.T  # m x m
        B = np.eye(self.X_ur.shape[0]) + AAT  # m x m
        LB = np.linalg.cholesky(B)  # m x m
        c_r = scipy.linalg.solve_triangular(LB, A.dot(self.y_r), lower=True) / self.wind_sensor_error     # m x 1
        c_i = scipy.linalg.solve_triangular(LB, A.dot(self.y_i), lower=True) / self.wind_sensor_error     # m x 1
        # ---- Build c vectors ----

        # ---- Build K_mm_inv pieces ----
        inv_L = np.linalg.inv(L)                                                                   # m x m
        K_mm_inv = inv_L.T @ inv_L                                                                  # m x m
        left_helper = np.linalg.inv(L).T @ np.linalg.inv(LB)                                      # m x m
        K_mm_inv_m_r = left_helper @ c_r                                                            # m x 1
        K_mm_inv_m_i = left_helper @ c_i                                                            # m x 1

        # ---- Build m and Lamda ----
        Sigma = np.linalg.inv(K_mm + K_mn @ K_nm)
        self.Lambda = K_mm @ Sigma @ K_mm

        self.m_r = K_mm @ Sigma @ K_mn @ self.y_r
        self.m_i = K_mm @ Sigma @ K_mn @ self.y_i
        # self.Lambda = K_mm_inv + K_mm_inv @ K_mn @ K_nm @ K_mm_inv / self.wind_sensor_error    # m x m
        # m_left = np.linalg.inv(self.Lambda) @ K_mm_inv @ K_mn                                      # m x n
        # self.m_r = m_left @ self.y_r / self.wind_sensor_error                                  # m x 1
        # self.m_i = m_left @ self.y_i / self.wind_sensor_error                                  # m x 1

        # ---- Beta Bar Calculations ----
        B_bar_left = np.linalg.inv(G_inv_r + phi.T @ K_mm_inv @ phi)                               # nb x nb
        B_bar_right_r = phi.T @ K_mm_inv_m_r + G_inv_r @ b_coeffs_r.reshape(-1, 1)                  # nb x 1
        B_bar_right_i = phi.T @ K_mm_inv_m_i + G_inv_i @ b_coeffs_i.reshape(-1, 1)                  # nb x 1

        B_bar_r = B_bar_left @ B_bar_right_r                                                        # nb x 1
        B_bar_i = B_bar_left @ B_bar_right_i                                                        # nb x 1

        # ---- Mean Calculations ----
        mean_r = phi_s @ B_bar_r + K_su @ K_mm_inv @ (self.m_r - phi @ B_bar_r)                     # s x 1
        mean_i = phi_s @ B_bar_i + K_su @ K_mm_inv @ (self.m_i - phi @ B_bar_i)                     # s x 1

        # ---- R Calculation ----
        R = phi_s.T - phi.T @ K_mm_inv @ K_us                                                       # nb x s

        # ---- Covariance Calculation ----
        # cov_left = K_ss - K_su @ inv_L @ (np.eye(B.shape[0]) - np.linalg.inv(B)) @ inv_L @ K_us   # s x s
        # new attempt
        left = K_ss
        mid = K_su @ K_mm_inv @ K_us
        right = K_su @ K_mm_inv @ self.Lambda @ K_mm_inv @ K_us
        cov_left = left - mid + right
        # new attempt
        cov_right = R.T @ np.linalg.inv(G_inv_r + phi.T @ K_mm_inv @ phi) @ R                      # s x s
        cov = cov_left + cov_right                                                                  # s x s

        mean_r, mean_i = mean_r.flatten(), mean_i.flatten()

        self.mean_r = mean_r        # s x 1
        self.mean_i = mean_i        # s x 1
        self.cov = cov              # s x s

        return mean_r, mean_i, cov

    def prep_to_send(self):
        inv_Lambda = np.linalg.inv(self.Lambda)
        self.send_m_r = inv_Lambda @ self.m_r
        self.send_m_i = inv_Lambda @ self.m_i
        # self.send_m_r = self.Lambda @ self.m_r
        # self.send_m_i = self.Lambda @ self.m_i

    # ------------------------------------------------- PHI ------------------------------------------------------------
    def get_phi_s(self, b_coeffs_r, test_points, p):
        '''
        b_coeffs_r: this is the x_hat_r values that are the coefficients from the parametric model, only need the SHAPE
        return: the basis vectors for our want points or **test points
        '''
        bound = p['boundary']
        factor_r = math.pi / bound.real
        factor_i = math.pi / bound.imag

        r_in = np.asarray([w[0] + w[1] * 1j for w in test_points])

        phi_s_lst = []
        for rr in r_in:  # np.reshape(r_in, (X.shape[0] * X.shape[1])):
            cos_vec = get_cos_vector(rr, factor_r, factor_i, b_coeffs_r.shape[0])
            phi_s_lst.append(cos_vec)
        return np.stack(phi_s_lst)

    def get_phi(self, i_points, b_coeffs_r, p):
        '''
        i_points: needs to come in as a np array of complex numbers that represent the inducing points
        b_coeffs_r: this is the x_hat_r values that are the coefficients from the parametric model, only need the SHAPE
        return: the basis vectors that represent the positions of our inducing points
        '''
        bound = p['boundary']
        factor_r = math.pi / bound.real
        factor_i = math.pi / bound.imag
        phi_lst = []
        for r in i_points:
            cos_vec = get_cos_vector(r, factor_r, factor_i, b_coeffs_r.shape[0])
            phi_lst.append(cos_vec)
        return np.stack(phi_lst).squeeze(axis=-1)
    # ------------------------------------------------- PHI ------------------------------------------------------------

    # ------------------------------------------------- KERNELS --------------------------------------------------------
    def create_Ks_matrix(self, wind, want, p):
        if p['vectorize_kernel']:
            a = want[:, 0]
            b = wind[:, 0]
            ab_diff = a[np.newaxis, :] - b[:, np.newaxis]

            c = want[:, 1]
            d = wind[:, 1]
            cd_diff = c[np.newaxis, :] - d[:, np.newaxis]
            vec_Ks = self.vec_laplace_kernel(ab_diff, cd_diff, p)

            return vec_Ks
        else:
            Ks = [p['kernel'](want[:, 0], wind[i][0], want[:, 1], wind[i][1], p) for i in
                  range(wind.shape[0])]
            Ks = np.stack(Ks)
            return Ks

    def laplace_kernel(self, real_left, real_right, imag_left, imag_right, p):
        '''
        Implementation of the Laplacian Kernel Function (very similar to SE kernel except uses L1 Norm and no 1/2)
        '''
        k = p['sigma_f'] * (np.exp(-p['length_scale'] * np.abs(np.sqrt((real_left - real_right) ** 2 + (
                    imag_left - imag_right) ** 2))))
        return k

    def vec_laplace_kernel(self, reals, imags, p):
        '''
        Vectorized implementation of the Laplacian Kernel Function (very similar to SE kernel except uses L1 Norm and no 1/2)
        '''
        k = p['sigma_f'] * (np.exp(-p['length_scale'] * np.abs(self.f(reals, imags))))
        return k

    def f(self, x, y):
        return np.sqrt((x) ** 2 + (y) ** 2)

    def vectorized(self, both, p):
        reals = both[:, 0]
        imags = both[:, 1]
        r_diff = reals[np.newaxis, :] - reals[:, np.newaxis]
        i_diff = imags[np.newaxis, :] - imags[:, np.newaxis]
        vec_K_GPR = self.vec_laplace_kernel(r_diff, i_diff, p)
        return vec_K_GPR

    def normal_kern(self, both, p):
        K_GPR = []
        for i in range(both.shape[0]):
            row = [self.laplace_kernel(both[i][0], both[j][0], both[i][1], both[j][1], p) for j in range(both.shape[0])]
            K_GPR.append(row)
        K_GPR = np.asarray(K_GPR)
        return K_GPR

    def kernel(self, X1, X2, theta):
        """
        Isotropic squared exponential kernel.

        Args:
            X1: Array of m points (m, d).
            X2: Array of n points (n, d).
            theta: kernel parameters (2,)
        """

        sqdist = np.sum(X1 ** 2, 1).reshape(-1, 1) + np.sum(X2 ** 2, 1) - 2 * np.dot(X1, X2.T)
        return theta[1] ** 2 * np.exp(-0.5 / theta[0] ** 2 * sqdist)

    def kernel_diag(self, d, theta):
        """
        Isotropic squared exponential kernel (computes diagonal elements only).
        """
        return np.full(shape=d, fill_value=theta[1] ** 2)
    # ------------------------------------------------- KERNELS --------------------------------------------------------

    def jitter(self, d, value=1e-6):
        return np.eye(d) * value

    def softplus(self, X):  # this is a smoothed version of ReLu
        return np.log(1 + np.exp(X))

    def softplus_inv(self, X):
        return np.log(np.exp(X) - 1)

    def pack_params(self, theta, X_ur, X_ui):
        return np.concatenate([self.softplus_inv(theta), X_ur.ravel(), X_ui.ravel()])

    def unpack_params(self, params):
        num = self.num_inducing_points + 2
        return self.softplus(params[:2]), np.array(params[2:num].reshape(-1, 1)), np.array(params[num:].reshape(-1, 1))