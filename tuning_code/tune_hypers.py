import sys
import time
import random
import numpy as np
from numpy.linalg import inv
from termcolor import colored
from numpy.linalg import cholesky, det
from scipy.linalg import solve_triangular
from calc_error import non_parametric_error
from ode import get_beta, get_estimated_beta
from gpr.gp import GPR_calc, create_K_GPR_matrix
from plot_code.visualize import simple_quiver_plot, quiver_plot
from scipy.optimize import least_squares, dual_annealing, minimize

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
        if len(theta) > 1:
            p['length_scale'] = theta[0]
            p['sigma_f'] = theta[1]
        else:
            p['length_scale'] = theta[0]

        ##
        w_s = p['want'].shape[0]  # k_ss is the result of the kernel function on the test data
        p['k_ss'] = p['kernel'](p['want'][:, 0].reshape(w_s, 1).transpose(), p['want'][:, 0].reshape(w_s, 1),
                                p['want'][:, 1].reshape(w_s, 1).transpose(), p['want'][:, 1].reshape(w_s, 1), p)
        ##

        K = create_K_GPR_matrix(wind, p)
        K = (K + p['wind_sensor_error'] * np.eye(K.shape[0]))
        L = cholesky(K)

        S1_r = solve_triangular(L, Y_train.real, lower=True)
        S1_i = solve_triangular(L, Y_train.imag, lower=True)
        S2_r = solve_triangular(L.T, S1_r, lower=False)
        S2_i = solve_triangular(L.T, S1_i, lower=False)
        ''' 
        The complexity term helps the minimizing function to not let length and sigma allow too large of numbers
        for K because then the diagonals of K will be high and i.e. be more complex, those high numbers cause a higher
        weight to be added to the chosen parameters
        '''
        nll_r = np.sum(np.log(np.diagonal(L))) + 0.5 * Y_train.real.dot(S2_r) + 0.5 * len(X_train) * np.log(2 * np.pi) # the negative log marginal likelihood equation seems good and correct
        nll_i = np.sum(np.log(np.diagonal(L))) + 0.5 * Y_train.imag.dot(S2_i) + 0.5 * len(X_train) * np.log(2 * np.pi)
        #       ^^ the square root of K and then that turns the variances into STDs and that becomes kind of the volume of the error ellipsoid, then we take the trace of K basically and we want to minize this so we have more certainty


        # nll_r = 0.5 * Y_train.real.dot(S2_r) + 0.5 * len(X_train) * np.log(2 * np.pi)  # the negative log marginal likelihood equations seems good and correct
        # nll_i = 0.5 * Y_train.imag.dot(S2_i) + 0.5 * len(X_train) * np.log(2 * np.pi)
        avg_nll = (nll_r + nll_i) / 2
        # print("AVG: %s" % str(avg_nll))
        return avg_nll # not negative because we have nll_r and nll_i signs switched
    '''
    Reasons why nll might not just minimize the error we are calculating from https://stats.stackexchange.com/questions/
    346245/comparability-of-the-negative-log-marginal-likelihood-in-gaussian-processes Kevin Yang's response was quote,
        The log marginal likelihood has three terms:
        The first one penalizes wrong predictions, the second one penalizes model complexity, and the third is a 
        normalization term. How it compares to your loss function depends on what your loss function is. 
        For example, squared error loss only penalizes wrong predictions without accounting for model complexity.
        The marginal likelihood is the probability of getting your observations from the functions in your GP prior 
        (which is defined by the kernel). When you minimize the negative log marginal likelihood over θ for a given 
        family of kernels (for example, RBF, Matern, or cubic), you're comparing all the kernels of that family 
        (as defined by their hyperparameters θ) and choosing the most likely kernel. Importantly, changing θ means 
        you now have a different kernel and therefore a different model.
    '''
    return nll_stable

def parallel_nll_stable(theta, *params):
    # Numerically more stable implementation of Eq. (11) as described
    # in http://www.gaussianprocess.org/gpml/chapters/RW2.pdf, Section
    # 2.2, Equation 2.30
    # K = (theta[1] ** 2 * np.exp(-0.5 / theta[0] ** 2 * (np.sum(X_train ** 2, 1).reshape(-1, 1) +
    #                                                     np.sum(X_train ** 2, 1) - 2 * np.dot(X_train, X_train.T))))\
    #                                                     + noise ** 2 * np.eye(len(X_train))
    data, p = params
    X_train = data[0]
    Y_train = data[1]
    wind = get_wind(X_train, Y_train)

    if len(theta) > 1:
        p['length_scale'] = theta[0]
        p['sigma_f'] = theta[1]
    else:
        p['length_scale'] = theta[0]

    ##
    w_s = p['want'].shape[0]  # k_ss is the result of the kernel function on the test data
    p['k_ss'] = p['kernel'](p['want'][:, 0].reshape(w_s, 1).transpose(), p['want'][:, 0].reshape(w_s, 1),
                            p['want'][:, 1].reshape(w_s, 1).transpose(), p['want'][:, 1].reshape(w_s, 1), p)
    ##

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
        print("Percent of data optimized: %s%%" % str((i/(len(data))*100)))
        # data[0][1][0][0] is the first coefficient round and the first simulation at that round and grabs the positions, [1] at the end would be grabbing the measurements
        [field, pos_meas] = d
        p['a_r'], p['a_i'], beta = field
        all_r, all_z = concat_pos_meas(pos_meas)
        X_train = all_r
        Y_train = all_z
        train = [X_train, Y_train]
        # start = time.time()
        params = (train, p)
        if len(initials) == 1:
            res = minimize(nll_fn(train, p), initials,
                           bounds=((1e-5, None),),
                           method='L-BFGS-B', options={'maxiter': p['max_iter'], 'disp': False})
            # print("Time for L-BFGS-B: %s" % str(time.time()-start))
            l_opt = res.x
            all_l.append(l_opt)
            # print("Min func res: %s" % str(res))
            p['length_scale'] = l_opt
        else:
            res = minimize(nll_fn(train, p), initials,
                           bounds=((1e-5, None), (1e-5, None)),
                           method='L-BFGS-B', options={'maxiter': p['max_iter'], 'disp': False})
            # print("Time for L-BFGS-B: %s" % str(time.time()-start))
            l_opt, sigma_f_opt = res.x
            all_l.append(l_opt)
            all_f.append(sigma_f_opt)
            # print("Min func res: %s" % str(res))
            p['length_scale'] = l_opt
            p['sigma_f'] = sigma_f_opt
        ##
        w_s = p['want'].shape[0]  # k_ss is the result of the kernel function on the test data
        p['k_ss'] = p['kernel'](p['want'][:, 0].reshape(w_s, 1).transpose(), p['want'][:, 0].reshape(w_s, 1),
                                p['want'][:, 1].reshape(w_s, 1).transpose(), p['want'][:, 1].reshape(w_s, 1), p)
        ##
        mu_x, mu_y, cov = calc_GPR(X_train, Y_train, p)
        err = non_parametric_error(mu_x, mu_y, p)
        all_e.append(err)

    if len(initials) == 2: # not leaving out f
        avg_f = sum(all_f) / len(all_f)
        p['sigma_f'] = avg_f

    avg_l = sum(all_l) / len(all_l)
    avg_e = sum(all_e) / len(all_e)
    p['length_scale'] = avg_l
    w_s = p['want'].shape[0]  # k_ss is the result of the kernel function on the test data
    p['k_ss'] = p['kernel'](p['want'][:, 0].reshape(w_s, 1).transpose(), p['want'][:, 0].reshape(w_s, 1),
                            p['want'][:, 1].reshape(w_s, 1).transpose(), p['want'][:, 1].reshape(w_s, 1), p)
    return avg_e

def get_wind(r, z):
    wind = np.vstack((np.asarray([r.real, r.imag, z.real, z.imag]).transpose()))
    return wind

def calc_GPR( r, z, p ):
    wind_f_m = get_wind(r, z)
    estimate_X, estimate_Y, wind_variance = GPR_calc(p, wind_f_m)
    return estimate_X, estimate_Y, wind_variance

def hand_tune_func( train_data, test_data, p ):
    errors = []
    w_s = p['want'].shape[0]  # k_ss is the result of the kernel function on the test data
    p['k_ss'] = p['kernel'](p['want'][:, 0].reshape(w_s, 1).transpose(), p['want'][:, 0].reshape(w_s, 1),
                            p['want'][:, 1].reshape(w_s, 1).transpose(), p['want'][:, 1].reshape(w_s, 1), p)
    for d in train_data:
        [field, pos_meas] = d
        p['a_r'], p['a_i'], beta = field
        all_r, all_z = concat_pos_meas(pos_meas)
        X_train = all_r
        Y_train = all_z

        mu_x, mu_y, cov = calc_GPR(X_train, Y_train, p)
        if is_pos_def(cov):
            print("Is Pos Def")
        else:
            print("Not Pos Def")
        # save_stuff(all_r, all_z, cov)
        err = non_parametric_error(mu_x, mu_y, p)
        errors.append(err)
        # print("Test Set error: %s" % str(err))
    print("Average Train set error: %s" % str(sum(errors) / len(errors)))

    errors, traces = [], []
    for d in test_data:
        [field, pos_meas] = d
        p['a_r'], p['a_i'], beta = field
        all_r, all_z = concat_pos_meas(pos_meas)
        X_train = all_r
        Y_train = all_z
        train = [X_train, Y_train]
        nll_func = nll_fn(train, p)
        nll = nll_func([p['length_scale'], p['sigma_f']])
        print("NLL: %s" % str(nll))
        mu_x, mu_y, cov = calc_GPR(X_train, Y_train, p)

        plot_time(mu_x, mu_y, cov, p)

        if is_pos_def(cov):
            print("Is Pos Def")
        else:
            print("Not Pos Def")
        if check_symmetric(cov):
            # print("Is Symmetric")
            pass
        else:
            print("Not Symmetric")
        traces.append(np.trace(cov))
        err = non_parametric_error(mu_x, mu_y, p)
        errors.append(err)
    print("Average Test set error: %s" % str(sum(errors) / len(errors)))
    print("All Traces: %s" % str(traces))
    print("Sum of the Traces: %s" % str(sum(traces)))
    return

def tune(data, p):
    print(colored("Tuning...", 'magenta'))
    # IMPORTANT: we must re-do anything that used the kernel when p was initialized like p['k_ss']

    hand_tune = False
    tune_length_only = True

    train_data = data[:len(data)//2]
    test_data = data[len(data)//2:]
    start = time.time()
    if hand_tune:
        # p['length_scale'] = 1
        # p['sigma_f'] = 1
        p['length_scale'] = 0.0000001
        p['sigma_f'] = 0.006
        print("Length Scale: %s" % str(p['length_scale']))
        print("Sigma_f: %s" % str(p['sigma_f']))
        hand_tune_func( train_data, test_data, p )
        return



    # --------------------------------------------- FIRST ATTEMPT ------------------------------------------------------
    # This first attempt section works! Even for varying initials between 0.01 and 2.0.
    if tune_length_only:
        p['sigma_f'] = 1
        initials = [1]
        p['max_iter'] = 100000
        print("INITIALS: %s" % str(initials))
        err_out = min_func(initials, train_data, p)

        print("Average error for train data: %s" % str(err_out))
        # p['length_scale'] = 1
        # p['sigma_f'] = 1
        errors, traces = [], []
        for d in test_data:
            [field, pos_meas] = d
            p['a_r'], p['a_i'], beta = field
            all_r, all_z = concat_pos_meas(pos_meas)
            X_train = all_r
            Y_train = all_z
            mu_x, mu_y, cov = calc_GPR(X_train, Y_train, p)

            if is_pos_def(cov):
                # print("Is Pos Def")
                pass
            else:
                print("Not Pos Def")
            if check_symmetric(cov):
                # print("Is Symmetric")
                pass
            else:
                print("Not Symmetric")

            traces.append(np.trace(cov))

            nll_func = nll_fn([X_train, Y_train], p)
            nll = nll_func([p['length_scale'], p['sigma_f']])
            print("NLL: %s" % str(nll))

            err = non_parametric_error(mu_x, mu_y, p)
            errors.append(err)
    else:
        initials = [1, 1]
        p['max_iter'] = 100000
        print("INITIALS: %s" % str(initials))
        err_out = min_func( initials, train_data, p )

        print("Average error for train data: %s" % str(err_out))
        # p['length_scale'] = 1
        # p['sigma_f'] = 1
        errors, traces = [], []
        for d in test_data:
            [field, pos_meas] = d
            p['a_r'], p['a_i'], beta = field
            all_r, all_z = concat_pos_meas(pos_meas)
            X_train = all_r
            Y_train = all_z
            mu_x, mu_y, cov = calc_GPR(X_train, Y_train, p)

            if is_pos_def(cov):
                # print("Is Pos Def")
                pass
            else:
                print("Not Pos Def")
            if check_symmetric(cov):
                # print("Is Symmetric")
                pass
            else:
                print("Not Symmetric")

            traces.append( np.trace(cov) )

            nll_func = nll_fn([X_train, Y_train], p)
            nll = nll_func([p['length_scale'], p['sigma_f']])
            print("NLL: %s" % str(nll))

            err = non_parametric_error(mu_x, mu_y, p)
            errors.append(err)
        # print("Test Set error: %s" % str(err))
    print("Average Test set error: %s" % str(sum(errors)/len(errors)))
    # print("All Traces: %s" % str(traces))
    print("Sum of the Traces: %s" % str(sum(traces)))
    print("Total time for first attempt: %s seconds" % str(time.time()-start))
    print("Resulting length scale: %s" % str(p['length_scale']))
    print("Resulting sigma f: %s" % str(p['sigma_f']))
    # --------------------------------------------- FIRST ATTEMPT ------------------------------------------------------
    return

    # print("-----Starting Profiling----")
    # import cProfile, pstats
    # profiler = cProfile.Profile()
    # # Enable profiling
    # profiler.enable()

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

    # # Disable profiling
    # profiler.disable()
    # # Print the stats
    # # p.print_stats()
    # stats = pstats.Stats(profiler).sort_stats('tottime')
    # # Print the stats report
    # stats.print_stats()
    #
    # # Dump the stats to a file
    # profiler.dump_stats("Profiled_Anneal.prof")


def is_pos_def(x):
    # print(np.linalg.eigvals(x))
    return np.all(np.linalg.eigvals(x) > 0)
def check_symmetric(a, rtol=1e-05, atol=1e-08):
    return np.allclose(a, a.T, rtol=rtol, atol=atol)

def plot_time(mu_x, mu_y, cov, p):
    p['show_central_quiver'] = True
    if p['show_central_quiver']:
        p['show_plots'] = True
        p['save_plots'] = False
        bound = p['boundary']
        alen = bound.real
        alen_linspace = np.linspace(0, alen, p['n_2'])
        [X, Y] = np.meshgrid(alen_linspace, alen_linspace)
        beta = get_beta(X + Y * 1j, bound, p).reshape(X.shape)
        q_len = 7
        U = q_len * beta.real + 0 * X
        V = q_len * beta.imag + 0 * Y
        p['title_'] = "Non-Parametric Central"
        # simple_quiver_plot(X, Y, U, V, mu_x, mu_y, np.asarray([0+0j, 0+0j]), p, p['want'][:, 0], p['want'][:, 1])
        quiver_plot(X, Y, U, V, None, None, None, None, mu_x, mu_y, np.asarray([0+0j, 0+0j]), p, p['want'][:, 0], p['want'][:, 1], cov, "type_")
        p['show_plots'] = False
        p['save_plots'] = False


def save_stuff(all_r, all_z, cov):
    r_str = ""
    z_str = ""
    c_str = ""
    for r, z, c in zip(all_r, all_z, cov):
        r_str += (str(np.round(r,5)) + "\n")
        z_str += (str(np.round(z,5)) + "\n")
        c_str += (str(np.round(c,5)) + "\n")
    with open('/Users/tannernorton/Documents/byu/masters/thesis/repos/wind_estimation/new_data.txt', 'w') as reader:
        reader.write("\nR\n")
        reader.write(r_str)
        reader.write("\nZ\n")
        reader.write(z_str)
        reader.write("\nC\n")
        reader.write(c_str)
    return