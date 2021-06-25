import time
import copy
import math
import numpy as np
import random as rnd
import jax.numpy as jnp
import jax.scipy as jsp
import matplotlib.pyplot as plt

from semi_sparse.parameter_optimization import opt_main

import jax
from jax import custom_jvp
from jax import random, jit, value_and_grad
from jax.config import config
from scipy.optimize import minimize

from ode import get_beta
from calc_error import get_cos_vector
# from sklearn.gaussian_process.kernels import RBF
# from sparse.my_kernels import RBF

config.update("jax_enable_x64", True)
# config.update("jax_debug_nans", True)

'''
    Some code adapted from http://krasserm.github.io/2020/12/12/gaussian-processes-sparse/
    had to use jax == 1.77 and jaxlib == 1.57
'''

class semi_SGPR:
    def __init__(self, p, id):
        self.p = p
        self.num_inducing_points = p['num_inducing_points']
        self.theta = [1.0, 1.0]
        self.theta_r = [1.0, 1.0]
        self.theta_i = [1.0, 1.0]
        self.X_r, self.X_i, self.y_r, self.y_i = None, None, None, None
        self.mean_r, self.mean_i, self.cov_r, self.cov_i, self.cov = None, None, None, None, None
        self.wind_sensor_error = 0.2 #p['wind_sensor_error']
        self.X_ur = jnp.linspace(0, p['boundary'].real, self.num_inducing_points).reshape(-1, 1)
        self.X_ui = jnp.linspace(0, p['boundary'].imag, self.num_inducing_points).reshape(-1, 1)
        self.id = id

    def update_data(self, X, y):
        self.X_r = jnp.asarray( X ).reshape(-1, 1).real
        self.X_i = jnp.asarray( X ).reshape(-1, 1).imag
        self.y_r = jnp.asarray( y ).reshape(-1, 1).real
        self.y_i = jnp.asarray( y ).reshape(-1, 1).imag

        combined = np.concatenate((self.X_r, self.X_i), axis=1)
        indices = np.random.choice(combined.shape[0], size=self.num_inducing_points, replace=False)
        sample = combined[indices]
        self.X_ur, self.X_ui = np.split(sample, 2, axis=1)
        # self.X_ur = jnp.asarray(rnd.sample(list(self.X_r), self.num_inducing_points))
        # self.X_ui = jnp.asarray(rnd.sample(list(self.X_i), self.num_inducing_points))


    def optimize_params_and_inducing(self):
        Xs = [self.X_r, self.X_i]
        ys = [self.y_r, self.y_i]
        Us = [self.X_ur, self.X_ui]

        if self.X_r is None or self.y_r is None or self.X_i is None or self.y_i is None:
            raise Exception("No data to optimize over...update X and y in sparse_gpr class")
        # Run optimization
        print("Minimizing...")
        if self.p['torch_opt']:
            Xs = [np.asarray(self.X_r), np.asarray(self.X_i)]
            ys = [np.asarray(self.y_r), np.asarray(self.y_i)]
            Us = [np.asarray(self.X_ur), np.asarray(self.X_ui)]
            result = opt_main(Xs, ys, Us, self.theta, self.p)
            theta, X_ur, X_ui = result
        else:
            start = time.time()
            hypers = [(0, 1), (0, 1)]
            m_bounds = [ (-0.9, self.p['boundary'].real + 0.1) for _ in range(self.X_ur.shape[0]) ]
            mi_bounds = [(-0.9, self.p['boundary'].real + 0.1) for _ in range(self.X_ur.shape[0])]
            all_bounds = tuple(hypers + m_bounds + mi_bounds)
            res = minimize(fun=self.nlb_fn(Xs, ys, self.wind_sensor_error), # res = minimize(fun=self.nlb_fn(X, y, self.wind_sensor_error),
                           x0=self.pack_params(jnp.array(self.theta), self.X_ur, self.X_ui),
                           bounds=all_bounds,
                           method='L-BFGS-B', #'L-BFGS-B',
                           jac=True,
                           options={'disp':False, 'maxiter':1000})
            print("Time for minimization: %s seconds" % str(time.time() - start))

            # Optimized kernel parameters and inducing inputs
            theta, X_ur, X_ui = self.unpack_params(res.x)

        self.X_ur = X_ur
        self.X_ui = X_ui

        self.theta = theta
        # self.plot_inducing_points()

    def nlb_fn(self, X_, y_, sigma_y):
        X_r = X_[0]
        X_i = X_[1]
        y_r = y_[0]
        y_i = y_[1]
        n = X_r.shape[0]

        def nlb(params):
            """
            Negative lower bound on log marginal likelihood.

            Args:
                params: kernel parameters `theta` and inducing inputs `X_u`
            """

            theta, X_ur, X_ui = self.unpack_params(params)

            X_u_comb = jnp.concatenate((X_ur, X_ui), axis=1)

            X_comb = jnp.concatenate((X_r, X_i), axis=1)

            K_mm = self.vectorized(X_u_comb, self.p) + self.jitter(X_ur.shape[0])

            K_mn = self.create_Ks_matrix(X_u_comb, X_comb, self.p)

            L = jnp.linalg.cholesky(K_mm)  # m x m

            A = jsp.linalg.solve_triangular(L, K_mn, lower=True) / sigma_y  # m x n

            AAT = A @ A.T  # m x m

            B = jnp.eye(X_ur.shape[0]) + AAT  # m x m

            LB = jnp.linalg.cholesky(B)  # m x m
            c_r = jsp.linalg.solve_triangular(LB, A.dot(y_r), lower=True) / sigma_y  # m x 1
            c_i = jsp.linalg.solve_triangular(LB, A.dot(y_i), lower=True) / sigma_y  # m x 1


            # Equation (13) for r
            lb_r = - n / 2 * jnp.log(2 * jnp.pi)
            lb_r -= jnp.sum(jnp.log(jnp.diag(LB)))
            lb_r -= n / (2 * jnp.log(sigma_y ** 2))
            lb_r -= (1 / (2 * sigma_y ** 2)) * y_r.T.dot(y_r)
            lb_r += 0.5 * c_r.T.dot(c_r)
            lb_r -= 0.5 / sigma_y ** 2 * jnp.sum(self.kernel_diag(n, theta))
            lb_r += 0.5 * jnp.trace(AAT)

            # Equation (13) for i
            lb_i = - n / 2 * jnp.log(2 * jnp.pi)
            lb_i -= jnp.sum(jnp.log(jnp.diag(LB)))
            lb_i -= n / (2 * jnp.log(sigma_y ** 2))
            lb_i -= (1 / (2 * sigma_y ** 2)) * y_i.T.dot(y_i)
            lb_i += 0.5 * c_i.T.dot(c_i)
            lb_i -= 0.5 / sigma_y ** 2 * jnp.sum(self.kernel_diag(n, theta))
            lb_i += 0.5 * jnp.trace(AAT)

            final_lb = (lb_r[0, 0] + lb_i[0, 0]) / 2

            return -final_lb

        # nlb_grad returns the negative lower bound and
        # its gradient w.r.t. params i.e. theta and X_u.
        nlb_grad = jit(value_and_grad(nlb))#, static_argnums=(0,))
        # nlb_grad = value_and_grad(nlb)

        def nlb_grad_wrapper(params):
            value, grads = nlb_grad(params)
            # scipy.optimize.minimize cannot handle
            # JAX DeviceArray directly. a conversion
            # to Numpy ndarray is needed.
            return np.array(value), np.array(grads)

        return nlb_grad_wrapper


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
        X_u_comb = jnp.concatenate((self.X_ur, self.X_ui), axis=1)
        X_comb = jnp.concatenate((self.X_r, self.X_i), axis=1)

        # ---- Compute both phi matrices ----
        complex_u = (self.X_ur + 1j * self.X_ui)  # gets complex value for the positions we've been
        phi = self.get_phi(complex_u, b_coeffs_r, self.p)                               # m x nb shape
        phi_s = self.get_phi_s(b_coeffs_r, X_test, self.p)                              # test_points x nb shape

        # ---- Build K_mm ----
        K_mm = self.vectorized(X_u_comb, self.p) + self.jitter(self.X_ur.shape[0])      # m x m
        L = jnp.linalg.cholesky(K_mm)                                                   # m x m

        # ---- Build K_mn ----
        K_mn = self.create_Ks_matrix(X_u_comb, X_comb, self.p)                          # m x n
        K_nm = K_mn.T

        # ---- Build K_su and K_ss ----
        K_su = self.create_Ks_matrix(X_test, X_u_comb, self.p)                          # s x m
        K_us = K_su.T                                                                   # m x s
        K_ss = self.vectorized(X_test, self.p)                                          # s x s

        # ---- Build c vectors ----
        A = jsp.linalg.solve_triangular(L, K_mn, lower=True) / self.wind_sensor_error   # m x n
        AAT = A @ A.T  # m x m
        B = jnp.eye(self.X_ur.shape[0]) + AAT  # m x m
        LB = jnp.linalg.cholesky(B)  # m x m
        c_r = jsp.linalg.solve_triangular(LB, A.dot(self.y_r), lower=True) / self.wind_sensor_error     # m x 1
        c_i = jsp.linalg.solve_triangular(LB, A.dot(self.y_i), lower=True) / self.wind_sensor_error     # m x 1
        # ---- Build c vectors ----

        # ---- Build K_mm_inv pieces ----
        inv_L = jnp.linalg.inv(L)                                                                   # m x m
        K_mm_inv = inv_L.T @ inv_L                                                                  # m x m
        left_helper = jnp.linalg.inv(L).T @ jnp.linalg.inv(LB)                                      # m x m
        K_mm_inv_m_r = left_helper @ c_r                                                            # m x 1
        K_mm_inv_m_i = left_helper @ c_i                                                            # m x 1

        # ---- Build m and Lamda ----
        self.Lambda = K_mm_inv + K_mm_inv @ K_mn @ K_nm @ K_mm_inv / self.wind_sensor_error ** 2    # m x m
        m_left = jnp.linalg.inv(self.Lambda) @ K_mm_inv @ K_mn                                      # m x n
        self.m_r = m_left @ self.y_r / self.wind_sensor_error ** 2                                  # m x 1
        self.m_i = m_left @ self.y_i / self.wind_sensor_error ** 2                                  # m x 1

        # ---- Beta Bar Calculations ----
        B_bar_left = jnp.linalg.inv(G_inv_r + phi.T @ K_mm_inv @ phi)                               # nb x nb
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
        cov_left = K_ss - K_su @ inv_L @ (jnp.eye(B.shape[0]) - jnp.linalg.inv(B)) @ inv_L @ K_us   # s x s
        cov_right = R.T @ jnp.linalg.inv(G_inv_r + phi.T @ K_mm_inv @ phi) @ R                      # s x s
        cov = cov_left + cov_right                                                                  # s x s

        mean_r, mean_i = mean_r.flatten(), mean_i.flatten()

        self.mean_r = mean_r        # s x 1
        self.mean_i = mean_i        # s x 1
        self.cov = cov              # s x s

        return mean_r, mean_i, cov

    def prep_to_send(self):
        inv_Lambda = jnp.linalg.inv(self.Lambda)
        self.send_m_r = inv_Lambda @ self.m_r
        self.send_m_i = inv_Lambda @ self.m_i

    # ------------------------------------------------- PHI ------------------------------------------------------------
    def get_phi_s(self, b_coeffs_r, test_points, p):
        '''
        b_coeffs_r: this is the x_hat_r values that are the coefficients from the parametric model, only need the SHAPE
        return: the basis vectors for our want points or **test points
        '''
        bound = p['boundary']
        factor_r = math.pi / bound.real
        factor_i = math.pi / bound.imag

        r_in = jnp.asarray([w[0] + w[1] * 1j for w in test_points])

        phi_s_lst = []
        for rr in r_in:  # np.reshape(r_in, (X.shape[0] * X.shape[1])):
            cos_vec = get_cos_vector(rr, factor_r, factor_i, b_coeffs_r.shape[0])
            phi_s_lst.append(cos_vec)
        return jnp.stack(phi_s_lst)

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
        return jnp.stack(phi_lst).squeeze(axis=-1)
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
        k = p['sigma_f'] * (jnp.exp(-p['length_scale'] * jnp.abs(jnp.sqrt((real_left - real_right) ** 2 + (
                    imag_left - imag_right) ** 2))))
        return k

    def vec_laplace_kernel(self, reals, imags, p):
        '''
        Vectorized implementation of the Laplacian Kernel Function (very similar to SE kernel except uses L1 Norm and no 1/2)
        '''
        k = p['sigma_f'] * (jnp.exp(-p['length_scale'] * jnp.abs(jax.lax.stop_gradient(self.f(reals, imags)))))
        # we put a stop gradient around the square root because it's not differentiable, jax treats as identity
        return k

    def f(self, x, y):
        return jnp.sqrt((x) ** 2 + (y) ** 2)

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
        K_GPR = jnp.asarray(K_GPR)
        return K_GPR

    def kernel(self, X1, X2, theta):
        """
        Isotropic squared exponential kernel.

        Args:
            X1: Array of m points (m, d).
            X2: Array of n points (n, d).
            theta: kernel parameters (2,)
        """

        sqdist = jnp.sum(X1 ** 2, 1).reshape(-1, 1) + jnp.sum(X2 ** 2, 1) - 2 * jnp.dot(X1, X2.T)
        return theta[1] ** 2 * jnp.exp(-0.5 / theta[0] ** 2 * sqdist)

    def kernel_diag(self, d, theta):
        """
        Isotropic squared exponential kernel (computes diagonal elements only).
        """
        return jnp.full(shape=d, fill_value=theta[1] ** 2)
    # ------------------------------------------------- KERNELS --------------------------------------------------------

    def jitter(self, d, value=1e-6):
        return jnp.eye(d) * value

    def softplus(self, X):  # this is a smoothed version of ReLu
        return jnp.log(1 + jnp.exp(X))

    def softplus_inv(self, X):
        return jnp.log(jnp.exp(X) - 1)

    def pack_params(self, theta, X_ur, X_ui):
        return jnp.concatenate([self.softplus_inv(theta), X_ur.ravel(), X_ui.ravel()])

    def unpack_params(self, params):
        num = self.num_inducing_points + 2
        return self.softplus(params[:2]), jnp.array(params[2:num].reshape(-1, 1)), jnp.array(params[num:].reshape(-1, 1))

    def plot_inducing_points(self):
        fig, ax = plt.subplots()
        plt.scatter(self.X_ur, np.zeros(self.X_ur.shape), label='Inducing X variables', c='m')
        plt.scatter(np.zeros(self.X_ui.shape), self.X_ui, label='Inducing Y variables', c='lime')
        plt.plot(self.X_r[-1], self.X_i[-1], color='white', marker='o', markeredgecolor='red', markeredgewidth=2,
                 markersize=12)

        if self.p['counter_'] > 0:
            bound = self.p['boundary']
            b_x = bound.real
            b_y = bound.imag
            alen = bound.real
            alen_linspace = np.linspace(0, alen, self.p['n_2'])
            [X, Y] = np.meshgrid(alen_linspace, alen_linspace)
            beta = get_beta(X + Y * 1j, bound, self.p).reshape(X.shape)
            q_len = 7
            U = q_len * beta.real + 0 * X
            V = q_len * beta.imag + 0 * Y
            true_x = self.p['want'][:, 0]
            true_y = self.p['want'][:, 1]
            plt.quiver(X, Y, U, V, color='grey', pivot='tip')
            Qv = ax.quiver(true_x, true_y, self.mean_r, self.mean_i, color='blue', pivot='tip')

        the_title = 'Agent ' + str(self.id) + ' Optimized inducing variables'
        plt.title(the_title)
        plt.xlabel('x')
        plt.ylabel('y')
        plt.legend()
        plt.show()

        # agent_ = "/Agent_" + str(self.id)
        # name_ = self.p['runs_dir'] + self.p['run_name'] + agent_ + '/Sparse/Inducing/' + str(
        #     self.p['counter_']) + '.png'
        # plt.savefig(name_)
        plt.clf()
        plt.close(fig)

    # For Testing Purposes Only
    def func(self, x):
        """Latent function i.e. function we are trying to approximate with our GPR"""
        return 1.0 * jnp.sin(x * 3 * jnp.pi) + \
               0.3 * jnp.cos(x * 9 * jnp.pi) + \
               0.5 * jnp.sin(x * 7 * jnp.pi)

    # def get_all_data(self, n, m, sigma_y):
    #     # --- Noisy Training Data ---
    #     X = jnp.linspace(-1.0, 1.0, n).reshape(-1, 1)
    #     y = self.func(X) + sigma_y * random.normal(random.PRNGKey(0), shape=(n, 1))
    #     # --- Noisy Training Data ---
    #     # --- Noisy Test Data ---
    #     X_test = np.linspace(-1.5, 1.5, 1000).reshape(-1, 1)
    #     f_true = self.func(X_test)
    #     # --- Noisy Test Data ---
    #     # Inducing inputs...randomly chosen at this state
    #     X_m = jnp.linspace(-0.4, 0.4, m).reshape(-1, 1)
    #     return X, y, X_test, f_true, X_m

