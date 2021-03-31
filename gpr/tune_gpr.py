import time
import csaps
import bezier
import random
import numpy as np
from gpr.gp_regression_utils import plot_gp


def universal_data( float_interval, list_ ):
    X_new = np.arange(-5, 5, float_interval).reshape(-1, 1)
    X_train = np.array(list_).reshape(-1, 1)
    Y_train = np.sin(X_train).squeeze()
    return X_new, X_train, Y_train

def generate_noisy_points(n=10, noise_variance=1e-6):
    np.random.seed(777)
    X = np.random.uniform(-3., 3., (n, 1))
    y = np.sin(X) + np.random.randn(n, 1) * noise_variance**0.5
    return X, y

def k_kernel(X1, X2, l=1.0, sigma_f=1.0):
    """
    Isotropic squared exponential kernel.

    Args:
        X1: Array of m points (m x d).
        X2: Array of n points (n x d).

    Returns:
        (m x n) matrix.
    """
    sqdist = np.sum(X1 ** 2, 1).reshape(-1, 1) + np.sum(X2 ** 2, 1) - 2 * np.dot(X1, X2.T)
    return sigma_f ** 2 * np.exp(-0.5 / l ** 2 * sqdist)


def posterior(X_s, X_train, Y_train, sigma_y, l=1.0, sigma_f=1.0):
    """
    Computes the suffifient statistics of the posterior distribution
    from m training data X_train and Y_train and n new inputs X_s.

    Args:
        X_s: New input locations (n x d).
        X_train: Training locations (m x d).
        Y_train: Training targets (m x 1).
        l: Kernel length parameter.
        sigma_f: Kernel vertical variation parameter.
        sigma_y: Noise parameter.

    Returns:
        Posterior mean vector (n x d) and covariance matrix (n x n).
    """
    K = k_kernel(X_train, X_train, l, sigma_f) + sigma_y ** 2 * np.eye(len(X_train))
    K_s = k_kernel(X_train, X_s, l, sigma_f)
    K_ss = k_kernel(X_s, X_s, l, sigma_f) + 1e-8 * np.eye(len(X_s))
    K_inv = np.linalg.inv(K)

    # Equation (7)
    mu_s = K_s.T.dot(K_inv).dot(Y_train)

    # Equation (8)
    cov_s = K_ss - K_s.T.dot(K_inv).dot(K_s)

    return mu_s, cov_s

def gp_calc( X, X_train, Y_train, n_samples, noise, length, sigma_f, title, plot_plots ):
    # Compute mean and covariance of the posterior distribution
    mu_s, cov_s = posterior(X, X_train, Y_train, noise, l=length, sigma_f=sigma_f)

    # samples = np.random.multivariate_normal(mu_s.ravel(), cov_s, n_samples)
    # samples=samples
    if plot_plots:
        plot_gp(mu_s, cov_s, X, X_train=X_train, Y_train=Y_train, title_=title)
    return mu_s, cov_s

def versions_main(plot_plots):
    # START of CODE
    np.random.seed(1)
    n_samples = 2

    add_noise = False
    if add_noise:
        noise = 0.4
    else:
        noise = 1e-8

    noise, length, sigma_f = 0.2, 1, 1
    float_interval = 0.9 #0.2

    X_new, X_train, Y_train = universal_data( float_interval, [-4, -3, -2, -1] )

    X_train = np.array([-4, -3.6, -3.2, -3, -2.6, -2.2, -2, -1, 1, 2, 3, 4]).reshape(-1, 1)
    Y_train = np.sin(X_train).squeeze()
    mu_all, cov_all = gp_calc(X_new, X_train, Y_train, n_samples, noise, length, sigma_f, "All", plot_plots)

    Y_new = np.sin(X_new).squeeze()
    mse_all = np.mean( ( Y_new - mu_all )**2 )
    print("No Tuning MSE: %s" % str(mse_all))


if __name__ == '__main__':
    plot_plots = True
    versions_main(plot_plots)












# def sample_prior( X, n_samples ):
#     # Mean and covariance of the prior
#     mu = np.zeros(X.shape)
#     cov = k_kernel(X, X)
#     # Draw n samples from the prior
#     samples = np.random.multivariate_normal(mu.ravel(), cov, n_samples)
#     # Plot GP mean, confidence interval and samples
#     plot_gp(mu, cov, X, samples=samples)