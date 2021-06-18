import time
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

# ------------------------------------------------- PLOTS --------------------------------------------------------------
def plot_data(X, y, X_test, f_true, X_m):
    # Plot our noisy data
    plt.scatter(X, y, label='Training examples', marker='x', color='blue', alpha=0.1)
    plt.plot(X_test, f_true, label='Latent function', c='k', lw=0.5)
    plt.scatter(X_m, jnp.zeros(X_m.shape), label='Initial Inducing Points', marker='.', s=1, c='r')
    plt.title('Dataset')
    plt.xlabel('x')
    plt.ylabel('y')
    plt.legend()
    plt.show()

def plot_optimized_results(X_test, f_true, X_m_opt, mu_m_opt, A_m_opt, K_mm_inv):
    plt.plot(X_test, f_true, label='Latent function', c='k', lw=0.5)
    plt.scatter(X_m_opt, mu_m_opt, label='Inducing variables', c='m')
    plt.title('Optimized inducing variables')
    plt.xlabel('x')
    plt.ylabel('y')
    plt.xlim(-1.5, 1.5)
    plt.legend()
    plt.show()

def plot_prediction(X_test, f_true, f_test, f_test_std):
    plt.plot(X_test, f_true, label='Latent function', c='k', lw=0.5)
    plt.plot(X_test, f_test, label='Prediction', c='b')
    plt.fill_between(X_test.ravel(),
                     f_test.ravel() + 2 * f_test_std,
                     f_test.ravel() - 2 * f_test_std,
                     label='Epistemic uncertainty',
                     color='r', alpha=0.1)
    plt.title('Approximate posterior')
    plt.xlabel('x')
    plt.ylabel('y')
    plt.ylim(None, 3.0)
    plt.legend()
    plt.show()
# ------------------------------------------------- PLOTS --------------------------------------------------------------

# ------------------------------------------------- DATA ---------------------------------------------------------------
# We draw n noisy training examples from func with Gaussian noise sigma_y
def func(x):
    """Latent function i.e. function we are trying to approximate with our GPR"""
    return 1.0 * jnp.sin(x * 3 * jnp.pi) + \
           0.3 * jnp.cos(x * 9 * jnp.pi) + \
           0.5 * jnp.sin(x * 7 * jnp.pi)

def get_all_data(n, m, sigma_y):
    # --- Noisy Training Data ---
    X = jnp.linspace(-1.0, 1.0, n).reshape(-1, 1)
    y = func(X) + sigma_y * random.normal(random.PRNGKey(0), shape=(n, 1))
    # --- Noisy Training Data ---
    # --- Noisy Test Data ---
    X_test = np.linspace(-1.5, 1.5, 1000).reshape(-1, 1)
    f_true = func(X_test)
    # --- Noisy Test Data ---
    # Inducing inputs...randomly chosen at this state
    X_m = jnp.linspace(-0.4, 0.4, m).reshape(-1, 1)
    return X, y, X_test, f_true, X_m
# ------------------------------------------------- DATA ---------------------------------------------------------------

# ------------------------------------------------- KERNELS ------------------------------------------------------------
def kernel(X1, X2, theta):
    """
    Isotropic squared exponential kernel.

    Args:
        X1: Array of m points (m, d).
        X2: Array of n points (n, d).
        theta: kernel parameters (2,)
    """

    sqdist = jnp.sum(X1 ** 2, 1).reshape(-1, 1) + jnp.sum(X2 ** 2, 1) - 2 * jnp.dot(X1, X2.T)
    return theta[1] ** 2 * jnp.exp(-0.5 / theta[0] ** 2 * sqdist)

def kernel_diag(d, theta):
    """
    Isotropic squared exponential kernel (computes diagonal elements only).
    """
    return jnp.full(shape=d, fill_value=theta[1] ** 2)
# ------------------------------------------------- KERNELS ------------------------------------------------------------

# ------------------------------------------------- OPTIMIZE -----------------------------------------------------------
def jitter(d, value=1e-6):
    return jnp.eye(d) * value

def softplus(X):  # this is a smoothed version of ReLu
    return jnp.log(1 + jnp.exp(X))

def softplus_inv(X):
    return jnp.log(jnp.exp(X) - 1)

def pack_params(theta, X_m):
    return jnp.concatenate([softplus_inv(theta), X_m.ravel()])

def unpack_params(params):
    return softplus(params[:2]), jnp.array(params[2:].reshape(-1, 1))


def nlb_fn(X, y, sigma_y):
    n = X.shape[0]

    def nlb(params):
        """
        Negative lower bound on log marginal likelihood.

        Args:
            params: kernel parameters `theta` and inducing inputs `X_m`
        """

        theta, X_m = unpack_params(params)

        K_mm = kernel(X_m, X_m, theta) + jitter(X_m.shape[0])
        K_mn = kernel(X_m, X, theta)

        L = jnp.linalg.cholesky(K_mm)  # m x m
        A = jsp.linalg.solve_triangular(L, K_mn, lower=True) / sigma_y  # m x n
        AAT = A @ A.T  # m x m
        B = jnp.eye(X_m.shape[0]) + AAT  # m x m
        LB = jnp.linalg.cholesky(B)  # m x m
        c = jsp.linalg.solve_triangular(LB, A.dot(y), lower=True) / sigma_y  # m x 1

        # Equation (13)
        lb = - n / 2 * jnp.log(2 * jnp.pi)
        lb -= jnp.sum(jnp.log(jnp.diag(LB)))
        lb -= n / 2 * jnp.log(sigma_y ** 2)
        lb -= 0.5 / sigma_y ** 2 * y.T.dot(y)
        lb += 0.5 * c.T.dot(c)
        lb -= 0.5 / sigma_y ** 2 * jnp.sum(kernel_diag(n, theta))
        lb += 0.5 * jnp.trace(AAT)
        # print('-LB: %s' % str(-lb[0, 0]))
        return -lb[0, 0]

    # nlb_grad returns the negative lower bound and
    # its gradient w.r.t. params i.e. theta and X_m.
    nlb_grad = jit(value_and_grad(nlb))#, static_argnums=(0,))

    def nlb_grad_wrapper(params):
        value, grads = nlb_grad(params)
        # scipy.optimize.minimize cannot handle
        # JAX DeviceArray directly. a conversion
        # to Numpy ndarray is needed.
        return np.array(value), np.array(grads)

    return nlb_grad_wrapper

@jit
def phi_opt(theta, X_m, X, y, sigma_y):
    """Optimize mu_m and A_m using Equations (11) and (12)."""
    precision = (1.0 / sigma_y ** 2)

    K_mm = kernel(X_m, X_m, theta) + jitter(X_m.shape[0])
    K_mm_inv = jnp.linalg.inv(K_mm)
    K_nm = kernel(X, X_m, theta)
    K_mn = K_nm.T

    Sigma = jnp.linalg.inv(K_mm + precision * K_mn @ K_nm)

    mu_m = precision * (K_mm @ Sigma @ K_mn).dot(y)
    A_m = K_mm @ Sigma @ K_mm

    return mu_m, A_m, K_mm_inv
# ------------------------------------------------- OPTIMIZE -----------------------------------------------------------

# ------------------------------------------------- PREDICTION ---------------------------------------------------------
@jit
def q(X_test, theta, X_m, mu_m, A_m, K_mm_inv):
    """
    Approximate posterior.

    Computes mean and covariance of latent
    function values at test inputs X_test.
    """

    K_ss = kernel(X_test, X_test, theta)
    K_sm = kernel(X_test, X_m, theta)
    K_ms = K_sm.T

    f_q = (K_sm @ K_mm_inv).dot(mu_m)
    f_q_cov = K_ss - K_sm @ K_mm_inv @ K_ms + K_sm @ K_mm_inv @ A_m @ K_mm_inv @ K_ms

    return f_q, f_q_cov, K_sm, K_ss
# ------------------------------------------------- PREDICTION ---------------------------------------------------------


def main():
    show_plots = False
    n = 200                                                                     # Number of training examples
    m = 30                                                                      # Number of inducing variables
    sigma_y = 0.2                                                               # Noise
    X, y, X_test, f_true, X_m = get_all_data(n, m, sigma_y)
    if show_plots:
        plot_data(X, y, X_test, f_true, X_m)


    # Run optimization
    print("Minimizing...")
    start = time.time()
    res = minimize(fun=nlb_fn(X, y, sigma_y),
                   x0=pack_params(jnp.array([1.0, 1.0]), X_m),
                   method='L-BFGS-B',
                   jac=True)
    print("Time for minimization: %s seconds" % str(time.time() - start ))

    # Optimized kernel parameters and inducing inputs
    theta_opt, X_m_opt = unpack_params(res.x)
    print("Optimal theta: %s" % str(theta_opt))
    print("Optimal X_m inducing points: \n%s" % str(X_m_opt.flatten()))

    mu_m_opt, A_m_opt, K_mm_inv = phi_opt(theta_opt, X_m_opt, X, y, sigma_y)
    if show_plots:
        plot_optimized_results(X_test, f_true, X_m_opt, mu_m_opt, A_m_opt, K_mm_inv)

    f_test, f_test_cov, K_sm, K_ss = q(X_test, theta_opt, X_m_opt, mu_m_opt, A_m_opt, K_mm_inv)
    f_test_var = np.diag(f_test_cov)
    f_test_std = np.sqrt(f_test_var)
    if show_plots:
        plot_prediction(X_test, f_true, f_test, f_test_std)

    diff = (f_true - f_test)
    summed = np.sum(np.sqrt(diff.real ** 2 + diff.imag ** 2))
    mse = summed / (f_true.shape[0] * f_true.shape[1])
    print("MSE between f_true and f_test: %s" % str(mse))


    K_mm = kernel(X_m_opt, X_m_opt, theta_opt) + jitter(X_m.shape[0])
    K_mn = kernel(X_m_opt, X, theta_opt)

    L = jnp.linalg.cholesky(K_mm)  # m x m
    A = jsp.linalg.solve_triangular(L, K_mn, lower=True) / sigma_y  # m x n
    AAT = A @ A.T  # m x m
    B = jnp.eye(X_m.shape[0]) + AAT  # m x m
    LB = jnp.linalg.cholesky(B)  # m x m
    c = jsp.linalg.solve_triangular(LB, A.dot(y), lower=True) / sigma_y  # m x 1

    print("BHUR")


if __name__ == "__main__":
    main()