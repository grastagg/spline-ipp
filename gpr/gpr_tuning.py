import time
import random
import numpy as np
from numpy.linalg import inv
from numpy.linalg import cholesky, det
from scipy.linalg import solve_triangular
from gpr.gp_regression_utils import plot_gp
from scipy.optimize import dual_annealing, minimize

def lots_of_data( float_interval, num_train=100, list_=None, boundary=(-20, 20) ): # get random data in boundary
    X_new = np.arange(boundary[0], boundary[1], float_interval).reshape(-1, 1) # get test points
    if list_ is None:
        X_train = np.asarray( [random.randrange(boundary[0], boundary[1]) for _ in range(num_train)] ).reshape(-1,1) # choose random data points
    else:
        X_train = np.array(list_).reshape(-1, 1)
    Y_train = np.sin(X_train).squeeze() # this simulates measured values from X_train positions, no noise added for toy example
    return X_new, X_train, Y_train

def k_kernel(X1, X2, l=1.0, sigma_f=1.0):
    """
    Isotropic squared exponential kernel.

    Args:
        X1: Array of m points (m x d).
        X2: Array of n points (n x d).

    Returns:
        (m x n) matrix.
    """
    # sqdist = np.sum(X1 ** 2, 1).reshape(-1, 1) + np.sum(X2 ** 2, 1) - 2 * np.dot(X1, X2.T)
    # return sigma_f ** 2 * np.exp(-0.5 / l ** 2 * sqdist)
    return sigma_f ** 2 * np.exp(-0.5 / l ** 2 * (np.sum(X1 ** 2, 1).reshape(-1, 1) + np.sum(X2 ** 2, 1) - 2 * np.dot(X1, X2.T)))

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
    # K = k_kernel(X_train, X_train, l, sigma_f) + sigma_y ** 2 * np.eye(len(X_train))
    # K = get_K(X_train, l, sigma_f, sigma_y)
    K = (sigma_f ** 2 * np.exp(-0.5 / l ** 2 * (np.sum(X_train ** 2, 1).reshape(-1, 1) + np.sum(X_train ** 2, 1) - 2 * np.dot(X_train, X_train.T)))) + sigma_y ** 2 * np.eye(len(X_train))
    K_s = k_kernel(X_train, X_s, l, sigma_f)
    K_ss = k_kernel(X_s, X_s, l, sigma_f) + 1e-8 * np.eye(len(X_s))
    K_inv = np.linalg.inv(K)

    # Equation (7)
    mu_s = K_s.T.dot(K_inv).dot(Y_train)

    # Equation (8)
    cov_s = K_ss - K_s.T.dot(K_inv).dot(K_s)

    return mu_s, cov_s

def get_K(X_train, length, sigma_f, sigma_y):
    # return k_kernel(X_train, X_train, length, sigma_f) + sigma_y ** 2 * np.eye(len(X_train))
    return (sigma_f ** 2 * np.exp(-0.5 / length ** 2 * (np.sum(X_train ** 2, 1).reshape(-1, 1) + np.sum(X_train ** 2, 1) - 2 * np.dot(X_train, X_train.T)))) + sigma_y ** 2 * np.eye(len(X_train))

def is_pos_def(x):
    return np.all(np.linalg.eigvals(x) > 0)

def gp_calc( X, X_train, Y_train, n_samples, noise, length, sigma_f, title, plot_plots ):
    # Compute mean and covariance of the posterior distribution
    mu_s, cov_s = posterior(X, X_train, Y_train, noise, l=length, sigma_f=sigma_f)

    # samples = np.random.multivariate_normal(mu_s.ravel(), cov_s, n_samples)
    # samples=samples
    if plot_plots:
        plot_gp(mu_s, cov_s, X, X_train=X_train, Y_train=Y_train, title_=title)
    return mu_s, cov_s

# ------------------------------------------------ DUDE ----------------------------------------------------------------
def nll_fn(X_train, Y_train, noise, naive=True):
    """
    Returns a function that computes the negative log marginal
    likelihood for training data X_train and Y_train and given
    noise level.

    Args:
        X_train: training locations (m x d).
        Y_train: training targets (m x 1).
        noise: known noise level of Y_train.
        naive: if True use a naive implementation of Eq. (11), if
               False use a numerically more stable implementation.

    Returns:
        Minimization objective function handle.
    """

    Y_train = Y_train.ravel()

    def nll_naive(theta):
        # Naive implementation of Eq. (11). Works well for the examples
        # in this article but is numerically less stable compared to
        # the implementation in nll_stable below.
        K = get_K(X_train, theta[0], theta[1], noise)
        # K = kernel(X_train, X_train, l=theta[0], sigma_f=theta[1]) + \
        #     noise ** 2 * np.eye(len(X_train))
        return 0.5 * np.log(det(K)) + \
               0.5 * Y_train.dot(inv(K).dot(Y_train)) + \
               0.5 * len(X_train) * np.log(2 * np.pi)

    def nll_stable(theta):
        # Numerically more stable implementation of Eq. (11) as described
        # in http://www.gaussianprocess.org/gpml/chapters/RW2.pdf, Section
        # 2.2, Equation 2.30

        # K = kernel(X_train, X_train, l=theta[0], sigma_f=theta[1]) + \
        #     noise ** 2 * np.eye(len(X_train))
        # start = time.time()
        # K = get_K(X_train, theta[0], theta[1], noise)
        K = (theta[1] ** 2 * np.exp(-0.5 / theta[0] ** 2 * (np.sum(X_train ** 2, 1).reshape(-1, 1) + np.sum(X_train ** 2, 1) - 2 * np.dot(X_train, X_train.T)))) + noise ** 2 * np.eye(len(X_train))
        L = cholesky(K)

        S1 = solve_triangular(L, Y_train, lower=True)
        S2 = solve_triangular(L.T, S1, lower=False)
        # print("Time inside nll_stable: %s" % str(time.time() - start))

        return np.sum(np.log(np.diagonal(L))) + \
               0.5 * Y_train.dot(S2) + \
               0.5 * len(X_train) * np.log(2 * np.pi)

    if naive:
        return nll_naive
    else:
        return nll_stable


def min_func(initials, *params):
    '''
    initials: the intial hyper-parameter values that we are wanting to tune
    *params: is just a tuple that we need to get the GPR to work (X_train, Y_train, noise, X_new, Y_new, n_samples)
    return mse: Returns the mse of our approximation compared to a true sin function (Y_new)
    '''
    X_train, Y_train, noise, X_new, Y_new, n_samples = params
    res = minimize(nll_fn(X_train, Y_train, noise, naive=False), initials,
                   bounds=((1e-5, None), (1e-5, None)),
                   method='L-BFGS-B')
    l_opt, sigma_f_opt = res.x

    # Compute posterior mean and covariance with optimized kernel parameters and plot the results
    mu_all, cov_all = gp_calc(X_new, X_train, Y_train, n_samples, noise, l_opt, sigma_f_opt, "NEW All", False)
    mse_all = np.mean((Y_new - mu_all) ** 2)
    return mse_all#, l_opt, sigma_f_opt

def min_func_with_ret(initials, *params):
    '''
    Same as above except we return the hyper params with it...can't return them for the simulated annealing
    '''
    X_train, Y_train, noise, X_new, Y_new, n_samples = params
    res = minimize(nll_fn(X_train, Y_train, noise, naive=False), initials,
                   bounds=((1e-5, None), (1e-5, None)),
                   method='L-BFGS-B') # local minimizer
    l_opt, sigma_f_opt = res.x
    # print("\nRes.fun: %s" % str(res.fun))

    # Compute posterior mean and covariance with optimized kernel parameters and plot the results
    mu_all, cov_all = gp_calc(X_new, X_train, Y_train, n_samples, noise, l_opt, sigma_f_opt, "NEW All", False)
    mse_all = np.mean((Y_new - mu_all) ** 2)
    # print("Mse all: %s" % str(mse_all))
    return mse_all, l_opt, sigma_f_opt, res.fun

def tuning_main(plot_plots):
    # START of CODE
    ss = 94
    np.random.seed(ss)
    random.seed(ss)
    n_samples = 2

    noise, length, sigma_f = 0.5, 1, 1
    print("initial hypers noise, l, sigma_f: %s" % str([noise,length,sigma_f]))
    float_interval = 0.9 #0.2

    X_new, X_train, Y_train = lots_of_data( float_interval )

    mu_all, cov_all = gp_calc(X_new, X_train, Y_train, n_samples, noise, length, sigma_f, "All", plot_plots)
    Y_new = np.sin(X_new).squeeze()
    before_mse = np.mean((Y_new - mu_all) ** 2)
    print("No Tuning MSE: %s" % str(before_mse))

    # ------------ Random Restart ------------
    # noise = 0.5
    # lowest = math.inf
    # best_l, best_f, best_func = None, None, None
    # Y_new = np.sin(X_new).squeeze()
    # lower_b, upper_b = (1e-5, 10.12)
    #
    # for i in range(1000):
    #     # print("\nIteration: %s" % str(i))
    #     l__, s_f = ( random.uniform(lower_b, upper_b), random.uniform(lower_b, upper_b) )
    #     initials = np.asarray([l__, s_f])
    #
    #     mse_all, l_opt, sigma_f_opt, func_out = min_func_with_ret(initials, X_train, Y_train, noise, X_new, Y_new, n_samples)
    #
    #     if mse_all < lowest:
    #         print("---- NEW LOWEST: %s" % str(mse_all))
    #         best_l = l_opt
    #         best_f = sigma_f_opt
    #         best_func = func_out
    #         lowest = mse_all
    #
    # print("\nBefore lowest: %s" % str(before_mse))
    # print("Overall Lowest: %s" % str(lowest))
    # print("Best l: %s" % str(best_l))
    # print("Best f: %s" % str(best_f))
    # print("Best func: %s" % str(best_func))
    # mu_all, cov_all = gp_calc(X_new, X_train, Y_train, n_samples, noise, best_l, best_f, "NEW All", True)
    # ------------ Random Restart ------------

    # ------------------------ ANNEALING ------------------------
    start = time.time()
    params = (X_train, Y_train, noise, X_new, Y_new, n_samples)
    l_init = [1e-5] * 2
    u_init = [10.12] * 2
    print("-----Starting Profiling----\n\n\n\n\n")
    # import cProfile, pstats
    # p = cProfile.Profile()
    # # Enable profiling
    # p.enable()

    ret = dual_annealing( min_func, bounds=list(zip(l_init, u_init)), seed=1234, args=params)

    # # Disable profiling
    # p.disable()
    # # Print the stats
    # # p.print_stats()
    # stats = pstats.Stats(p).sort_stats('tottime')
    # # Print the stats report
    # stats.print_stats()
    #
    # # Dump the stats to a file
    # p.dump_stats("Fixed_Aneal_profile_results.prof")

    print("\nFull Ret: %s" % str(ret))
    print("ret.x: %s" % str(ret.x))
    print("ret.fun: %s" % str(ret.fun))

    mse_all, l_opt, sigma_f_opt, func_val = min_func_with_ret(ret.x, X_train, Y_train, noise, X_new, Y_new, n_samples)
    print("Annealing overall Lowest: %s" % str(mse_all))
    print("Anneal Best l: %s" % str(l_opt))
    print("Anneal Best f: %s" % str(sigma_f_opt))
    print("Func Val: %s" % str(func_val))
    mu_all, cov_all = gp_calc(X_new, X_train, Y_train, n_samples, noise, l_opt, sigma_f_opt, "Annealed All", True)
    print("Time for Annealing Tuning: %s" % str(time.time() - start))
    # ------------------------ ANNEALING ------------------------

if __name__ == '__main__':
    plot_plots = True
    tuning_main(plot_plots)

