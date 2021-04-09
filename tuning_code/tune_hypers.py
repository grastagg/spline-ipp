import time
import random
import numpy as np
from numpy.linalg import inv
from termcolor import colored
from numpy.linalg import cholesky, det
from scipy.linalg import solve_triangular
from calc_error import non_parametric_error
from gpr.gp_regression_utils import plot_gp
from gpr.gp import GPR_calc, create_K_GPR_matrix
from scipy.optimize import least_squares, dual_annealing, minimize

def k_kernel(X1, X2, l=1.0, sigma_f=1.0):
    return sigma_f ** 2 * np.exp(-0.5 / l ** 2 * (np.sum(X1 ** 2, 1).reshape(-1, 1)
                                                  + np.sum(X2 ** 2, 1) - 2 * np.dot(X1, X2.T)))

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
    K = (sigma_f ** 2 * np.exp(-0.5 / l ** 2 * (np.sum(X_train ** 2, 1).reshape(-1, 1) + np.sum(X_train ** 2, 1) - 2
                                                * np.dot(X_train, X_train.T)))) + sigma_y ** 2 * np.eye(len(X_train))
    K_s = k_kernel(X_train, X_s, l, sigma_f)
    K_ss = k_kernel(X_s, X_s, l, sigma_f) + 1e-8 * np.eye(len(X_s))
    K_inv = np.linalg.inv(K)

    mu_s = K_s.T.dot(K_inv).dot(Y_train)
    cov_s = K_ss - K_s.T.dot(K_inv).dot(K_s)
    return mu_s, cov_s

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

def nll_fn(data, p):
    """
    Returns a function that computes the negative log marginal
    likelihood for training data X_train and Y_train and given
    noise level.
    Explanation: Intuitively, the marginal likelihood captures how likely the targets y are given the data X, after
    marginalizing out all possible function f. p(y|X) = integrall( p(y|f,X)p(f|X)df )
    Args:
        X_train: training locations (m x d).
        Y_train: training targets (m x 1).
        noise: known noise level of Y_train.
        naive: if True use a naive implementation of Eq. (11), if
               False use a numerically more stable implementation.
    Returns:
        Minimization objective.
    """
    X_train = data[0]
    Y_train = data[1]
    wind = get_wind(X_train, Y_train)
    def nll_stable(theta):
        # Numerically more stable implementation of Eq. (11) as described
        # in http://www.gaussianprocess.org/gpml/chapters/RW2.pdf, Section
        # 2.2, Equation 2.30
        # K = (theta[1] ** 2 * np.exp(-0.5 / theta[0] ** 2 * (np.sum(X_train ** 2, 1).reshape(-1, 1) +
        #                                                     np.sum(X_train ** 2, 1) - 2 * np.dot(X_train, X_train.T))))\
        #                                                     + noise ** 2 * np.eye(len(X_train))
        p['length_scale'] = theta[0]
        p['sigma_f'] = theta[1]
        K = create_K_GPR_matrix(wind, p)
        K = (K + p['wind_sensor_error'] * np.eye(K.shape[0]))
        L = cholesky(K)

        S1_r = solve_triangular(L, Y_train.real, lower=True)
        S1_i = solve_triangular(L, Y_train.imag, lower=True)
        S2_r = solve_triangular(L.T, S1_r, lower=False)
        S2_i = solve_triangular(L.T, S1_i, lower=False)

        nll_r = np.sum(np.log(np.diagonal(L))) + 0.5 * Y_train.real.dot(S2_r) + 0.5 * len(X_train) * np.log(2 * np.pi)
        nll_i = np.sum(np.log(np.diagonal(L))) + 0.5 * Y_train.imag.dot(S2_i) + 0.5 * len(X_train) * np.log(2 * np.pi)
        avg_nll = (nll_r + nll_i) / 2
        return avg_nll
    return nll_stable

def concat_pos_meas(pos_meas):
    pos, meas = [], []
    for pm in pos_meas:
        pos.append(pm[0])
        meas.append(pm[1])
    pos = np.stack(pos).reshape(-1)
    meas = np.stack(meas).reshape(-1)
    return pos, meas

def min_func(initials, *params):
    data, p = params
    all_l, all_f, all_e = [], [], []
    for i, d in enumerate(data):
        # data[0][1][0][0] is the first coefficient round and the first simulation at that round and grabs the positions, [1] at the end would be grabbing the measurements
        [field, pos_meas] = d
        all_r, all_z = concat_pos_meas(pos_meas)
        X_train = all_r
        Y_train = all_z
        train = [X_train, Y_train]
        # start = time.time()
        res = minimize(nll_fn(train, p), initials,
                       bounds=((1e-5, None), (1e-5, None)),
                       method='L-BFGS-B')
        # print("Time for L-BFGS-B: %s" % str(time.time()-start))
        l_opt, sigma_f_opt = res.x
        all_l.append(l_opt)
        all_f.append(sigma_f_opt)
        # print("Min func res: %s" % str(res))
        p['length_scale'] = l_opt
        p['sigma_f'] = sigma_f_opt
        mu_x, mu_y, cov = calc_GPR(X_train, Y_train, p)
        err = non_parametric_error(mu_x, mu_y, p)
        all_e.append(err)
    avg_l = sum(all_l) / len(all_l)
    avg_f = sum(all_f) / len(all_f)
    avg_e = sum(all_e) / len(all_e)
    p['length_scale'] = avg_l
    p['sigma_f'] = avg_f
    return avg_e

def get_wind(r, z):
    wind = np.vstack((np.asarray([r.real, r.imag, z.real, z.imag]).transpose()))
    return wind

def calc_GPR( r, z, p ):
    wind_f_m = get_wind(r, z)
    estimate_X, estimate_Y, wind_variance = GPR_calc(p, wind_f_m)
    return estimate_X, estimate_Y, wind_variance

def tune(data, p):
    print(colored("Tuning...", 'magenta'))

    train_data = data[:len(data)//2]
    test_data = data[len(data)//2:]
    start = time.time()
    # --------------------------------------------- FIRST ATTEMPT ------------------------------------------------------
    initials = [0.1, 1]
    err_out = min_func( initials, train_data, p )

    print("Averge error for train data: %s" % str(err_out))

    errors = []
    for d in test_data:
        [field, pos_meas] = d
        all_r, all_z = concat_pos_meas(pos_meas)
        X_train = all_r
        Y_train = all_z
        mu_x, mu_y, cov = calc_GPR(X_train, Y_train, p)
        err = non_parametric_error(mu_x, mu_y, p)
        errors.append(err)
        print("Test Set error: %s" % str(err))
    print("Average Test set error: %s" % str(sum(errors)/len(errors)))
    print("Total time for first attempt: %s seconds" % str(time.time()-start))
    # --------------------------------------------- FIRST ATTEMPT ------------------------------------------------------

    # ------------------------ ANNEALING ------------------------
    print(colored("\nTuning with Annealing...", 'magenta'))
    start = time.time()
    params = (train_data, p)
    l_init = [1e-5] * 2
    u_init = [10.12] * 2

    ret = dual_annealing(min_func, bounds=list(zip(l_init, u_init)), seed=1234, args=params)

    print("Full Ret: %s" % str(ret))
    print("ret.x: %s" % str(ret.x))
    print("ret.fun: %s" % str(ret.fun))

    initials = ret.x
    err_out = min_func(initials, train_data, p)
    print("Averge error for train data: %s" % str(err_out))
    errors = []
    for d in test_data:
        [field, pos_meas] = d
        all_r, all_z = concat_pos_meas(pos_meas)
        X_train = all_r
        Y_train = all_z
        mu_x, mu_y, cov = calc_GPR(X_train, Y_train, p)
        err = non_parametric_error(mu_x, mu_y, p)
        errors.append(err)
        print("Test Set error: %s" % str(err))
    print("Average Test set error: %s" % str(sum(errors) / len(errors)))

    print("Time for Annealing Tuning: %s seconds" % str(time.time() - start))
    # ------------------------ ANNEALING ------------------------