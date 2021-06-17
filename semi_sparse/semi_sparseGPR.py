import time
import copy
import math
import numpy as np
import jax.numpy as jnp
import jax.scipy as jsp
import matplotlib.pyplot as plt

from jax import random, jit, value_and_grad
from jax.config import config
from scipy.optimize import minimize

from ode import get_beta
from calc_error import get_cos_vector

config.update("jax_enable_x64", True)

'''
    Some code adapted from http://krasserm.github.io/2020/12/12/gaussian-processes-sparse/
    had to use jax == 1.77 and jaxlib == 1.57
'''

class semi_SGPR:
    def __init__(self, p, id):
        self.p = p
        self.num_inducing_points = p['num_inducing_points']
        self.theta_r = [1.0, 1.0]
        self.theta_i = [1.0, 1.0]
        self.X_r, self.X_i, self.y_r, self.y_i = None, None, None, None
        self.mean_r, self.mean_i, self.cov_r, self.cov_i = None, None, None, None
        self.wind_sensor_error = 0.2 #p['wind_sensor_error']
        self.X_ur = jnp.linspace(0, p['boundary'].real, self.num_inducing_points).reshape(-1, 1)
        self.X_ui = jnp.linspace(0, p['boundary'].imag, self.num_inducing_points).reshape(-1, 1)
        self.id = id

    def update_data(self, X, y):
        self.X_r = jnp.asarray( X ).reshape(-1, 1).real
        self.X_i = jnp.asarray( X ).reshape(-1, 1).imag
        self.y_r = jnp.asarray( y ).reshape(-1, 1).real
        self.y_i = jnp.asarray( y ).reshape(-1, 1).imag


    def optimize_params_and_inducing(self):
        Xs = [self.X_r, self.X_i]
        ys = [self.y_r, self.y_i]
        Us = [self.X_ur, self.X_ui]
        thetas = [self.theta_r, self.theta_i]
        new_u = []
        new_theta = []
        for X, y, u, theta in zip(Xs, ys, Us, thetas):  # this accounts for real and imaginary
            if X is None or y is None:
                raise Exception("No data to optimize over...update X and y in sparse_gpr class")
            # Run optimization
            print("Minimizing...")
            start = time.time()
            hypers = [(0, 1), (0, 1)]
            m_bounds = [ (0, self.p['boundary'].real) for _ in range(u.shape[0]) ]
            all_bounds = tuple(hypers + m_bounds)
            res = minimize(fun=self.nlb_fn(X, y, self.wind_sensor_error),
                           x0=self.pack_params(jnp.array(theta), u),
                           bounds=all_bounds,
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
        # self.plot_inducing_points()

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


    def prediction(self, X_test=None):
        '''
            This is the prediction step as outlined in
            https://gpflow.readthedocs.io/en/master/notebooks/theory/SGPR_notes.html#Marginal-likelihood-bound
            We follow their choices for stability and scalability
            Calculates Lambda, m, K_uu, inv_K_uu, K_uf, K_fu, K_su, K_us, A, B, L_B, c, and the mean
        '''
        if X_test is None:
            X_test = self.p['want']

        Xs = [self.X_r, self.X_i]
        ys = [self.y_r, self.y_i]
        Us = [self.X_ur, self.X_ui]
        thetas = [self.theta_r, self.theta_i]

        means, covs = [], []

        for i, (X, y, X_u, theta) in enumerate(zip(Xs, ys, Us, thetas)):
            # theta = [0.1, 1]

            # ------ Kernel Calculations ------
            K_uu = self.kernel( X_u, X_u, theta ) + self.jitter(X_u.shape[0])  # m x m
            L_u = jnp.linalg.cholesky(K_uu)
            assert jnp.allclose( K_uu, (L_u @ L_u.T) )

            K_uf = self.kernel( X_u, X, theta )  # m x n
            K_fu = K_uf.T

            x_test_points = X_test[:, i].reshape(-1, 1)
            K_su = self.kernel( x_test_points, X_u, theta )  # s x m
            K_us = K_su.T

            K_ss = self.kernel( x_test_points, x_test_points, theta )
            # ------ Kernel Calculations ------

            A = jsp.linalg.solve_triangular(L_u, K_uf, lower=True) / self.wind_sensor_error

            AAT = A @ A.T                       # m x m
            B = jnp.eye(X_u.shape[0]) + AAT     # m x m
            LB = jnp.linalg.cholesky(B)         # m x m
            c = jsp.linalg.solve_triangular(LB, A.dot(y), lower=True) / self.wind_sensor_error  # m x 1

            # --------------------------------------------- MEAN -------------------------------------------------------
            curr_mean = K_su @ jnp.linalg.inv(L_u).T.dot(jnp.linalg.inv(LB).T.dot(c))
            means.append( curr_mean )
            # --------------------------------------------- MEAN -------------------------------------------------------


            # --------------------------------------------- COV --------------------------------------------------------
            inner_B = (jnp.eye(B.shape[0]) - jnp.linalg.inv(B))
            inv_L = jnp.linalg.inv(L_u)
            temp_cov = K_su @ inv_L @ inner_B @ inv_L @ K_us
            final_cov = K_ss - temp_cov
            covs.append( final_cov )
            # --------------------------------------------- COV --------------------------------------------------------

        self.mean_r = means[0].flatten()
        self.mean_i = means[1].flatten()
        self.cov_r = covs[0]
        self.cov_i = covs[1]
        return self.mean_r, self.mean_i, self.cov_r, self.cov_i

    # get_phi_s(b_coeffs_r, p['want'], p)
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

        # [X, Y] = get_spaced_X_Y(p)
        # r_in = X + Y * 1j
        phi_s_lst = []
        for rr in r_in:  # np.reshape(r_in, (X.shape[0] * X.shape[1])):
            cos_vec = get_cos_vector(rr, factor_r, factor_i, b_coeffs_r.shape[0])
            phi_s_lst.append(cos_vec)
        return np.stack(phi_s_lst)

    def get_phi(self, positions, b_coeffs_r, p):
        '''
        positions: needs to come in as a np array of complex numbers that represent positions
        b_coeffs_r: this is the x_hat_r values that are the coefficients from the parametric model, only need the SHAPE
        return: the basis vectors that represent the positions we've already been to
        '''
        bound = p['boundary']
        factor_r = math.pi / bound.real
        factor_i = math.pi / bound.imag
        phi_lst = []
        for r in positions:
            cos_vec = get_cos_vector(r, factor_r, factor_i, b_coeffs_r.shape[0])
            phi_lst.append(cos_vec)
        return np.stack(phi_lst)
    # ------------------------------------------------- PHI ------------------------------------------------------------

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
        # plt.show()

        agent_ = "/Agent_" + str(self.id)
        name_ = self.p['runs_dir'] + self.p['run_name'] + agent_ + '/Sparse/Inducing/' + str(
            self.p['counter_']) + '.png'
        plt.savefig(name_)
        plt.clf()
        plt.close(fig)

    # For Testing Purposes Only
    def func(self, x):
        """Latent function i.e. function we are trying to approximate with our GPR"""
        return 1.0 * jnp.sin(x * 3 * jnp.pi) + \
               0.3 * jnp.cos(x * 9 * jnp.pi) + \
               0.5 * jnp.sin(x * 7 * jnp.pi)

    def get_all_data(self, n, m, sigma_y):
        # --- Noisy Training Data ---
        X = jnp.linspace(-1.0, 1.0, n).reshape(-1, 1)
        y = self.func(X) + sigma_y * random.normal(random.PRNGKey(0), shape=(n, 1))
        # --- Noisy Training Data ---
        # --- Noisy Test Data ---
        X_test = np.linspace(-1.5, 1.5, 1000).reshape(-1, 1)
        f_true = self.func(X_test)
        # --- Noisy Test Data ---
        # Inducing inputs...randomly chosen at this state
        X_m = jnp.linspace(-0.4, 0.4, m).reshape(-1, 1)
        return X, y, X_test, f_true, X_m

