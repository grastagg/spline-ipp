import time
import copy
import numpy as np
import jax.numpy as jnp
import jax.scipy as jsp
import matplotlib.pyplot as plt

from jax import random, jit, value_and_grad
from jax.config import config
from scipy.optimize import minimize

config.update("jax_enable_x64", True)

'''
    All code adapted from http://krasserm.github.io/2020/12/12/gaussian-processes-sparse/
    had to use jax == 1.77 and jaxlib == 1.57
'''

class sparse_gpr:
    def __init__(self, p):
        self.p = p
        self.num_inducing_points = p['num_inducing_points']
        self.theta_r = [1.0, 1.0]
        self.theta_i = [1.0, 1.0]
        self.X_r, self.X_i, self.y_r, self.y_i = None, None, None, None
        self.wind_sensor_error = 0.2 #p['wind_sensor_error']
        self.X_ur = jnp.linspace(0, p['boundary'].real, self.num_inducing_points).reshape(-1, 1)
        self.X_ui = jnp.linspace(0, p['boundary'].imag, self.num_inducing_points).reshape(-1, 1)


    def update_data(self, X, y):
        self.X_r = jnp.asarray( X ).reshape(-1, 1).real
        self.y_r = jnp.asarray( y ).reshape(-1, 1).real
        self.X_i = jnp.asarray( X ).reshape(-1, 1).imag
        self.y_i = jnp.asarray( y ).reshape(-1, 1).imag

    def optimize_params_and_inducing(self):
        Xs = [self.X_r, self.X_i]
        ys = [self.y_r, self.y_i]
        Us = [self.X_ur, self.X_ui]
        new_u = []
        new_theta = []
        for X, y, u in zip(Xs, ys, Us):  # this accounts for real and imaginary
            if X is None or y is None:
                raise Exception("No data to optimize over...update X and y in sparse_gpr class")
            # Run optimization
            print("Minimizing...")
            start = time.time()
            res = minimize(fun=self.nlb_fn(X, y, self.wind_sensor_error),
                           x0=self.pack_params(jnp.array([1.0, 1.0]), u),
                           method='L-BFGS-B',
                           jac=True)
            print("Time for minimization: %s seconds" % str(time.time() - start))

            # Optimized kernel parameters and inducing inputs
            theta, X_u = self.unpack_params(res.x)
            new_u.append(X_u)
            new_theta.append(theta)
        print("New Theta: %s" % str(new_theta))
        print("New X_u shapes: %s" % str(new_u[0].shape))
        self.X_ur = new_u[0]
        self.X_ui = new_u[1]
        self.theta_r = new_theta[0]
        self.theta_i = new_theta[1]

    def nlb_fn(self, X, y, sigma_y):
        n = X.shape[0]

        def nlb(params):
            """
            Negative lower bound on log marginal likelihood.

            Args:
                params: kernel parameters `theta` and inducing inputs `X_u`
            """

            theta, X_u = self.unpack_params(params)

            K_mm = self.kernel(X_u, X_u, theta) + self.jitter(X_u.shape[0])
            K_mn = self.kernel(X_u, X, theta)

            L = jnp.linalg.cholesky(K_mm)  # m x m
            A = jsp.linalg.solve_triangular(L, K_mn, lower=True) / sigma_y  # m x n
            AAT = A @ A.T  # m x m
            B = jnp.eye(X_u.shape[0]) + AAT  # m x m
            LB = jnp.linalg.cholesky(B)  # m x m
            c = jsp.linalg.solve_triangular(LB, A.dot(y), lower=True) / sigma_y  # m x 1

            # Equation (13)
            lb = - n / 2 * jnp.log(2 * jnp.pi)
            lb -= jnp.sum(jnp.log(jnp.diag(LB)))
            lb -= n / 2 * jnp.log(sigma_y ** 2)
            lb -= 0.5 / sigma_y ** 2 * y.T.dot(y)
            lb += 0.5 * c.T.dot(c)
            lb -= 0.5 / sigma_y ** 2 * jnp.sum(self.kernel_diag(n, theta))
            lb += 0.5 * jnp.trace(AAT)

            return -lb[0, 0]

        # nlb_grad returns the negative lower bound and
        # its gradient w.r.t. params i.e. theta and X_u.
        nlb_grad = jit(value_and_grad(nlb))

        def nlb_grad_wrapper(params):
            value, grads = nlb_grad(params)
            # scipy.optimize.minimize cannot handle
            # JAX DeviceArray directly. a conversion
            # to Numpy ndarray is needed.
            return np.array(value), np.array(grads)

        return nlb_grad_wrapper

        # # remember that alpha = K_GPR_inv * wind[:,2]
        # # remember that v = Ks.transpose() * L.transpose().inverse()
        # # remember that v.transpose() * v = Ks.transpose() * K_GPR_inv * Ks
        # L = np.linalg.cholesky((K_GPR + w_sensor_err * np.eye(K_GPR.shape[0])))
        # alpha_r = np.linalg.solve(L.transpose(), np.linalg.solve(L, wind[:, 2]))  # wind[:, 2] is the real measurements
        # alpha_i = np.linalg.solve(L.transpose(), np.linalg.solve(L, wind[:, 3]))  # wind[:, 3] is the imag measurements
        # v = np.linalg.solve(L, Ks)


    def mean_prediction(self, X_test=None):
        '''
            This is the prediction step as outlined in
            https://gpflow.readthedocs.io/en/master/notebooks/theory/SGPR_notes.html#Marginal-likelihood-bound
            We follow their choices for stability and scalability
            Calculates Lambda, m, K_uu, inv_K_uu, K_uf, K_fu
        '''
        Xs = [self.X_r, self.X_i]
        ys = [self.y_r, self.y_i]
        Us = [self.X_ur, self.X_ui]
        thetas = [self.theta_r, self.theta_i]
        if X_test is None:
            X_test = copy.deepcopy(self.X)

        K_uu = self.kernel( self.X_u, self.X_u, self.theta ) + self.jitter(self.X_u.shape[0])  # m x m
        L_u = jnp.linalg.cholesky(K_uu)
        assert jnp.allclose( K_uu, (L_u @ L_u.T) )

        K_su = self.kernel( X_test, self.X_u, self.theta )  # s x m
        K_us = K_su.T
        assert np.allclose(K_su.T, K_us)

        # V_kk = np.linalg.solve(L_u, K_us) #/ self.wind_sensor_error
        A = jsp.linalg.solve_triangular(L_u, K_us, lower=True) #/ self.wind_sensor_error
        assert np.allclose( A.T @ A, K_su @ jnp.linalg.inv(K_uu) @ K_us )
        assert np.allclose( A.T, K_su @ jnp.linalg.inv(L_u.T) )
        assert np.allclose( A, jnp.linalg.inv(L_u) @ K_us )

        AAT = A @ A.T  # m x m
        B = jnp.eye(self.X_u.shape[0]) + AAT  # m x m
        LB = jnp.linalg.cholesky(B)  # m x m
        c = jsp.linalg.solve_triangular(LB, A.dot(self.y), lower=True) #/ sigma_y  # m x 1

        print("Passed all asserts so far")

        # --------------------------------------------- MEAN -----------------------------------------------------------
        # alpha_r = np.linalg.solve(L.transpose(), np.linalg.solve(L, wind[:, 2]))
        LB_c = jsp.linalg.solve_triangular(LB, jsp.linalg.solve_triangular(LB.T, c, lower=True), lower=True) # m x s
        Lu_LB_c = jsp.linalg.solve_triangular(L_u, jsp.linalg.solve_triangular(L_u.T, LB_c, lower=True), lower=True)  # m x s
        self.mean = K_su @ Lu_LB_c  # s
        print("\n~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~ MEAN SHAPE: %s ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~" % str(self.mean.shape))
        # --------------------------------------------- MEAN -----------------------------------------------------------

    # ------------------------------------------------- KERNELS --------------------------------------------------------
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

    def pack_params(self, theta, X_u):
        return jnp.concatenate([self.softplus_inv(theta), X_u.ravel()])

    def unpack_params(self, params):
        return self.softplus(params[:2]), jnp.array(params[2:].reshape(-1, 1))