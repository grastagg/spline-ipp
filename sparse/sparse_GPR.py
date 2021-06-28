import time
import copy
import numpy as np
import jax.numpy as jnp
import jax.scipy as jsp
import matplotlib.pyplot as plt

from semi_sparse.parameter_optimization import opt_main

import jax
from jax import random, jit, value_and_grad
from jax.config import config
from scipy.optimize import minimize

from ode import get_beta

config.update("jax_enable_x64", True)

'''
    All code adapted from http://krasserm.github.io/2020/12/12/gaussian-processes-sparse/
    had to use jax == 1.77 and jaxlib == 1.57
'''

# IMPORTANT: Get the covariance to match the sgpr_test.py version...


class sparse_gpr:
    def __init__(self, p, id, title=""):
        self.p = p
        self.num_inducing_points = p['num_inducing_points']
        self.theta_r = [1.0, 1.0]
        self.theta_i = [1.0, 1.0]

        self.X_r, self.X_i, self.y_r, self.y_i = None, None, None, None
        self.mean_r, self.mean_i, self.cov_r, self.cov_i, self.cov = None, None, None, None, None
        self.wind_sensor_error = p['wind_sensor_error'] #0.2
        self.X_ur = jnp.linspace(0, p['boundary'].real, self.num_inducing_points).reshape(-1, 1)
        self.X_ui = jnp.linspace(0, p['boundary'].imag, self.num_inducing_points).reshape(-1, 1)
        self.id = id
        self.theta = [self.p['sigma_f'], self.p['length_scale']]

        if title == "":
            self.title = "Agent " + str(self.id) + " Sparse GPR"
        else:
            self.title = title


    def update_data(self, X, y):
        self.X_r = jnp.asarray( X ).reshape(-1, 1).real
        self.X_i = jnp.asarray( X ).reshape(-1, 1).imag
        self.y_r = jnp.asarray( y ).reshape(-1, 1).real
        self.y_i = jnp.asarray( y ).reshape(-1, 1).imag

        if self.X_r.shape[0] >= self.num_inducing_points:
            # randomly choose x,y points that we've measured from as our initial inducing points
            combined = np.concatenate((self.X_r, self.X_i), axis=1)
            indices = np.random.choice(combined.shape[0], size=self.num_inducing_points, replace=False)
            sample = combined[indices]
            self.X_ur, self.X_ui = np.split(sample, 2, axis=1)
        else:
            self.X_ur = self.X_r.copy()
            self.X_ui = self.X_i.copy()



    def optimize_params_and_inducing(self):
        Xs = [np.asarray(self.X_r), np.asarray(self.X_i)]
        ys = [np.asarray(self.y_r), np.asarray(self.y_i)]
        Us = [np.asarray(self.X_ur), np.asarray(self.X_ui)]
        theta, X_ur, X_ui = opt_main(Xs, ys, Us, list(self.theta), self.p, title=self.title)
        theta, X_ur, X_ui = jnp.asarray(theta), jnp.asarray(X_ur), jnp.asarray(X_ui)

        self.X_ur = jnp.asarray( X_ur )
        self.X_ui = jnp.asarray( X_ui )

        # self.theta = theta
        self.theta = jnp.asarray( [self.p['sigma_f'], self.p['length_scale']] )


    def prediction(self, X_test=None):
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

        # ---- Build K_mm ----
        w_sensor_err = self.p['wind_sensor_error']
        K_uu = self.vectorized(X_u_comb, self.p) + self.jitter(self.X_ur.shape[0]) #+ (w_sensor_err * np.eye(self.X_ur.shape[0])) # m x m
        L_u = jnp.linalg.cholesky(K_uu)  # m x m

        # ---- Build K_mn ----
        K_uf = self.create_Ks_matrix(X_u_comb, X_comb, self.p)  # m x n
        K_fu = K_uf.T

        # ---- Build K_su and K_ss ----
        K_su = self.create_Ks_matrix(X_test, X_u_comb, self.p)  # s x m
        K_us = K_su.T  # m x s
        K_ss = self.vectorized(X_test, self.p)  # s x s

        # for i, (X, y, X_u, theta) in enumerate(zip(Xs, ys, Us, thetas)):
        #     # theta = [0.1, 1]
        #
        #     # ------ Kernel Calculations ------
        #     K_uu = self.kernel( X_u, X_u, theta ) + self.jitter(X_u.shape[0])  # m x m
        #     L_u = jnp.linalg.cholesky(K_uu)
        #     assert jnp.allclose( K_uu, (L_u @ L_u.T) )
        #
        #     K_uf = self.kernel( X_u, X, theta )  # m x n
        #
        #     x_test_points = X_test[:, i].reshape(-1, 1)
        #     K_su = self.kernel( x_test_points, X_u, theta )  # s x m
        #     K_us = K_su.T
        #
        #     K_ss = self.kernel( x_test_points, x_test_points, theta )
        #     # ------ Kernel Calculations ------


        A = jsp.linalg.solve_triangular(L_u, K_uf, lower=True) / self.wind_sensor_error

        AAT = A @ A.T                       # m x m
        B = jnp.eye(self.X_ur.shape[0]) + AAT     # m x m
        LB = jnp.linalg.cholesky(B)         # m x m
        c_r = jsp.linalg.solve_triangular(LB, A.dot(self.y_r), lower=True) / self.wind_sensor_error  # m x 1
        c_i = jsp.linalg.solve_triangular(LB, A.dot(self.y_i), lower=True) / self.wind_sensor_error  # m x 1


        # --------------------------------------------- MEAN -------------------------------------------------------
        self.mean_r = K_su @ jnp.linalg.inv(L_u).T.dot(jnp.linalg.inv(LB).T.dot(c_r))
        self.mean_i = K_su @ jnp.linalg.inv(L_u).T.dot(jnp.linalg.inv(LB).T.dot(c_i))
        # --------------------------------------------- MEAN -------------------------------------------------------


        # --------------------------------------------- COV --------------------------------------------------------
        inner_B = (jnp.eye(B.shape[0]) - jnp.linalg.inv(B))
        inv_L = jnp.linalg.inv(L_u)
        temp_cov = K_su @ inv_L @ inner_B @ inv_L @ K_us
        final_cov = K_ss - temp_cov
        self.cov = final_cov
            # --------------------------------------------- COV --------------------------------------------------------

        self.mean_r = self.mean_r.flatten()
        self.mean_i = self.mean_i.flatten()
        return self.mean_r, self.mean_i, self.cov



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
    # ------------------------------------------------- KERNELS --------------------------------------------------------

    def jitter(self, d, value=1e-6):
        return jnp.eye(d) * value

    def softplus(self, X):  # this is a smoothed version of ReLu
        return jnp.log(1 + jnp.exp(X))

    def softplus_inv(self, X):
        return jnp.log(jnp.exp(X) - 1)

    def pack_params(self, theta, X_u):
        return jnp.concatenate([self.softplus_inv(theta), X_u.ravel()])

    def unpack_params(self, params):
        return self.softplus(params[:2]), jnp.array(params[2:].reshape(-1, 1))













    # def prediction(self, X_test=None):
    #     '''
    #         This is the prediction step as outlined in
    #         https://gpflow.readthedocs.io/en/master/notebooks/theory/SGPR_notes.html#Marginal-likelihood-bound
    #         We follow their choices for stability and scalability
    #         Calculates Lambda, m, K_uu, inv_K_uu, K_uf, K_fu, K_su, K_us, A, B, L_B, c, and the mean
    #     '''
    #     if X_test is None:
    #         X_test = self.p['want']
    #
    #     Xs = [self.X_r, self.X_i]
    #     ys = [self.y_r, self.y_i]
    #     Us = [self.X_ur, self.X_ui]
    #     thetas = [self.theta_r, self.theta_i]
    #
    #     means, covs = [], []
    #
    #     for i, (X, y, X_u, theta) in enumerate(zip(Xs, ys, Us, thetas)):
    #         # theta = [0.1, 1]
    #
    #         # ------ Kernel Calculations ------
    #         K_uu = self.kernel( X_u, X_u, theta ) + self.jitter(X_u.shape[0])  # m x m
    #         L_u = jnp.linalg.cholesky(K_uu)
    #         assert jnp.allclose( K_uu, (L_u @ L_u.T) )
    #
    #         K_uf = self.kernel( X_u, X, theta )  # m x n
    #         K_fu = K_uf.T
    #
    #         x_test_points = X_test[:, i].reshape(-1, 1)
    #         K_su = self.kernel( x_test_points, X_u, theta )  # s x m
    #         K_us = K_su.T
    #
    #         K_ss = self.kernel( x_test_points, x_test_points, theta )
    #         # ------ Kernel Calculations ------
    #
    #
    #
    #
    #         A = jsp.linalg.solve_triangular(L_u, K_uf, lower=True) / self.wind_sensor_error
    #         # assert np.allclose( A.T @ A, K_fu @ jnp.linalg.inv(K_uu) @ K_uf )
    #         # assert np.allclose( A.T, K_fu @ jnp.linalg.inv(L_u.T) )
    #         # assert np.allclose( A, jnp.linalg.inv(L_u) @ K_uf )
    #
    #         AAT = A @ A.T                       # m x m
    #         B = jnp.eye(X_u.shape[0]) + AAT     # m x m
    #         LB = jnp.linalg.cholesky(B)         # m x m
    #         c = jsp.linalg.solve_triangular(LB, A.dot(y), lower=True) / self.wind_sensor_error  # m x 1
    #
    #         # --------------------------------------------- MEAN -------------------------------------------------------
    #         curr_mean = K_su @ jnp.linalg.inv(L_u).T.dot(jnp.linalg.inv(LB).T.dot(c))
    #         # quick_mean = K_su @ (jsp.linalg.solve_triangular(L_u.T, jsp.linalg.solve_triangular(LB.T, c, lower=True), lower=True))
    #         # iLB = jnp.linalg.cholesky(LB)
    #         # tester = jsp.linalg.solve_triangular(iLB.T, jsp.linalg.solve_triangular(iLB, c, lower=True), lower=True)
    #         # print(jnp.allclose(iLB, jnp.linalg.inv(LB).T.dot(c)))
    #         means.append( curr_mean )
    #
    #         # TESTING
    #
    #         # precision = (1.0 / self.wind_sensor_error ** 2)
    #         # K_mm = kernel(X_u, X_u, theta) + jitter(X_u.shape[0])
    #         # K_mm_inv = jnp.linalg.inv(K_mm)
    #         # K_nm = kernel(X, X_u, theta)
    #         # K_mn = K_nm.T
    #         # Sigma = jnp.linalg.inv(K_mm + precision * K_mn @ K_nm)
    #         # mu_m = precision * (K_mm @ Sigma @ K_mn).dot(y)
    #         #
    #         # assert jnp.allclose(K_mm_inv.dot(mu_m), jnp.linalg.inv(L_u).T.dot(jnp.linalg.inv(LB).T.dot(c)))
    #         # assert jnp.allclose( K_su @ K_mm_inv.dot(mu_m), K_su @ jnp.linalg.inv(L_u).T.dot(jnp.linalg.inv(LB).T.dot(c)))
    #
    #         # TESTING
    #
    #         # --------------------------------------------- MEAN -------------------------------------------------------
    #
    #
    #         # --------------------------------------------- COV --------------------------------------------------------
    #         inner_B = (jnp.eye(B.shape[0]) - jnp.linalg.inv(B))
    #         inv_L = jnp.linalg.inv(L_u)
    #         temp_cov = K_su @ inv_L @ inner_B @ inv_L @ K_us
    #         final_cov = K_ss - temp_cov
    #         covs.append( final_cov )
    #         # --------------------------------------------- COV --------------------------------------------------------
    #
    #     # self.mean_r = means[0]  # don't flatten for test dataset
    #     # self.mean_i = means[1]
    #     self.mean_r = means[0].flatten()
    #     self.mean_i = means[1].flatten()
    #     self.cov_r = covs[0]
    #     self.cov_i = covs[1]
    #     return self.mean_r, self.mean_i, self.cov_r, self.cov_i