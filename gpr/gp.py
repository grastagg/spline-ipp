import time
import math
import copy
import numpy as np
from termcolor import colored
import matplotlib.pyplot as plt
from utils import get_spaced_X_Y
from scipy.interpolate import lagrange
from metrics.estimation_metrics import NEES, point_wise_std_and_err
from ode import get_beta, get_estimated_beta
from plot_code.visualize import plot_flow_field_info, visualize_K
from filters.dhif import dhif_compute_received_messages
from calc_error import semi_parametric_error, get_cos_vector
from cov_intersection.improved_fast_ci import ImprovedCovarianceIntersection
from calc_error import non_parametric_error, parametric_error, semi_parametric_error, parametric_covariance

from gpr.kernels import vec_laplace_kernel

def semi_after_consensus(agents, p):
    # -------------SEMI-PARAMETRIC MODEL-------------
    for agent in agents:
        agent = single_semi(agent, p)
    return agents

def single_semi(agent, p):
    if p['murphy_semi']: # the murphy semi creates a full model GP including parametric and GPR on residuals
        # start_time = time.time()
        estimate_X_res, estimate_Y_res, wind_variance_res, agent = murphy_semi_method(agent, p)
        # print("Murphy semi took %s seconds" % str(time.time()-start_time))
    else:
        estimate_X_res, estimate_Y_res, wind_variance_res, agent = dec_semi_parametric(agent, p)

    agent.semi_gp_x = estimate_X_res
    agent.semi_gp_y = estimate_Y_res
    agent.semi_gp_covariance= wind_variance_res
    agent.semi_error = semi_parametric_error(estimate_X_res, estimate_Y_res, agent.global_x_hat2_r,
                                               agent.global_x_hat2_i, p, murphy_check=p['murphy_semi'])
    return agent

def decentral_update_wind_field( agent, p ):
    '''
        Description
        :param r: descr
        :param a_r_close: descr
        :param a_i_close: Global Parameters for this run
        :param p: Global Parameters for this run
        :return :
    '''
    # ----------- Portion where we do the global dhif based on past messages -----------
    if p['decentralized_filter'] == 'dhif':
        if p['run_dec_param']:
            agent = dhif_compute_received_messages( agent )
        # --- Calculate the NEES Metric for DHIF --- #
        # if p['nb'] == p['tb']:
        #     agent.calc_param_nees(dhif=True)
        #     agent.calc_3_sigma_bound()
        # --- Calculate the NEES Metric for DHIF --- #

    # ----------------------------------------------------------------------------------

    r = agent.r
    # x_hat2_r = agent.get_x_hat2_r()
    # x_hat2_i = agent.get_x_hat2_i()
    global_x_hat2_r = agent.global_x_hat2_r
    global_x_hat2_i = agent.global_x_hat2_i
    '''get the true wind field at the particle locations.  Note: particle is synonomous with UAV or vehicle since we
    are using a "particle" model for the behavior of the system (i.e. control the turn-rate, but not the speed)'''

    #-------------NON-PARAMETRIC MODEL-------------
    estimate_X, estimate_Y, wind_variance = dec_non_parametric(agent, p)
    agent.set_all_gp(estimate_X, estimate_Y, wind_variance)

    # if p['counter_'] == 100:
    #     title_ = "agent.id " + str(agent.id)
    #     # print(title_)
    #     # for x in estimate_X:
    #     #     print("% 5.3f" % x)
    #     x = [dd for dd in range(400)]
    #     plt.plot(x, estimate_X, '.', color='black', label='X Mean')
    #     plt.plot(x, estimate_Y, '.', color='red', label='Y Mean')
    #     plt.title(title_)
    #     plt.show()
    # We will merge covs and means every epoch so as to retain the information we gained from last epoch's message from neighbors, else we reset that info
    # if p['sliding_data_window'] and p['after_second_time_step']:
    #     print("\nMerging an individual agent's GP window size is %s and data size is %s--------------" % (str(p['win_size']), str(agent.wind_field_meas.shape[0])))
    #     start = time.time()
    #     fast_ci = ImprovedCovarianceIntersection()  # determinant
    #     old_gp_x = agent.gp_x
    #     old_gp_y = agent.gp_y
    #     old_gp_cov = agent.gp_covariance
    #     mu_x, x_cov = fast_ci.fuse([old_gp_x, estimate_X], [old_gp_cov, wind_variance])
    #     mu_y, y_cov = fast_ci.fuse([old_gp_y, estimate_Y], [old_gp_cov, wind_variance])
    #     assert y_cov.shape == wind_variance.shape
    #     agent.set_all_gp( mu_x, mu_y, y_cov )
    #     print("Total time for merging the old data gp with streamed data gp: %s seconds" % str(time.time() - start))
    # else:
    #     agent.set_all_gp(estimate_X, estimate_Y, wind_variance)

    #-------------SEMI-PARAMETRIC MODEL-------------
    # estimate_X_res, estimate_Y_res, wind_variance_res = dec_semi_parametric( r, x_hat2_r, x_hat2_i, p)
    #
    # agent.set_semi_gp_x( estimate_X_res )
    # agent.set_semi_gp_y( estimate_Y_res )
    # agent.set_semi_gp_covariance( wind_variance_res )

    estimate_X_res, estimate_Y_res, wind_variance_res = 0+0j,0+0j,0+0j

    t = "Agent " + str(agent.id)
    a_gp_x, a_gp_y, a_gp_cov = agent.gp_x, agent.gp_y, agent.gp_covariance
    s_gp_x, s_gp_y, s_gp_cov = agent.semi_gp_x, agent.semi_gp_y, agent.semi_gp_covariance

    # if p['save_plots'] or p['show_plots']:
    #     non_param_err, semi_param_err, param_err = plot_flow_field_info( r, a_gp_x, a_gp_y, a_gp_cov, estimate_X_res,
    #                                                     estimate_Y_res, wind_variance_res, p, global_x_hat2_r, global_x_hat2_i, t )
    # else:
    #     if p['run_dec_param']:
    #         param_err = parametric_error( global_x_hat2_r, global_x_hat2_i, p )
    #     if 'numpy' in str(type(a_gp_x)):
    #         non_param_err = non_parametric_error( a_gp_x, a_gp_y, p )
    #         semi_param_err = semi_parametric_error( s_gp_x, s_gp_y, global_x_hat2_r, global_x_hat2_i, p, murphy_check=p['murphy_semi'] )
    #     else:
    #         non_param_err = 147
    #         semi_param_err = 147

    if 'numpy' in str(type(a_gp_x)):
        if p['run_dec_param']:
            param_err = parametric_error(global_x_hat2_r, global_x_hat2_i, p)
            agent.param_error = param_err
        if p['run_dec_gpr']:
            non_param_err = non_parametric_error(a_gp_x, a_gp_y, p)
            agent.non_param_error = non_param_err
        if p['run_dec_param'] and p['run_dec_semi_exact']:
            semi_param_err = semi_parametric_error(s_gp_x, s_gp_y, global_x_hat2_r, global_x_hat2_i, p, murphy_check=p['murphy_semi'])
            agent.semi_error = semi_param_err # when p['pass_dhif_later'] == True then this is the semi error for last time step
    else:
        if p['run_dec_param']:
            agent.param_error = 0
        if p['run_dec_gpr']:
            agent.non_param_error = 0
        if p['run_dec_param'] and p['run_dec_semi_exact']:
            agent.semi_error = 0

    return agent

def central_update_wind_field( r, x_hat2_r, x_hat2_i, p, cent_results_p ):
    '''
        Description
        :param r: descr
        :param a_r_close: descr
        :param a_i_close: Global Parameters for this run
        :param p: Global Parameters for this run
        :return :
    '''
    # print(colored("Updating Wind Field...", 'green'))
    num_vehicles = r.shape[0]
    '''get the true wind field at the particle locations.  Note: particle is synonomous with UAV or vehicle since we
    are using a "particle" model for the behavior of the system (i.e. control the turn-rate, but not the speed)'''

    #-------------NON-PARAMETRIC MODEL-------------
    start = time.time()
    if p['run_cent_gpr']:
        estimate_X, estimate_Y, wind_variance = cen_non_parametric(r, p)
        cent_results_p['cent_gp_trace'].append(np.trace(wind_variance))
        cent_results_p['cent_gp_time'].append((time.time() - start))

    #-------------SEMI-PARAMETRIC MODEL-------------
    if p['run_cent_semi_exact'] and p['run_cent_param']:
        if p['murphy_semi']:
            estimate_X_semi, estimate_Y_semi, wind_variance_res = central_murphy_semi_method(r, x_hat2_r, x_hat2_i, p)
        else:
            estimate_X_semi, estimate_Y_semi, wind_variance_res = cen_semi_parametric( r, x_hat2_r, x_hat2_i, p)

    # if p['save_plots'] or p['show_plots']:
    #     non_param_err, semi_param_err, param_err = plot_flow_field_info( r, estimate_X, estimate_Y, wind_variance, estimate_X_semi,
    #                                                     estimate_Y_semi, wind_variance_res, p, x_hat2_r, x_hat2_i, "Central" )
    # else:
    #     param_err = parametric_error(x_hat2_r, x_hat2_i, p)
    #     non_param_err = non_parametric_error(estimate_X, estimate_Y, p)
    #     semi_param_err = semi_parametric_error(estimate_X_semi, estimate_Y_semi, x_hat2_r, x_hat2_i, p, murphy_check=p['murphy_semi'])
    param_err, non_param_err, semi_param_err = "", "", ""

    if p['run_cent_param']:
        param_err = parametric_error(x_hat2_r, x_hat2_i, p)

    if p['run_cent_gpr']:
        non_param_err = non_parametric_error(estimate_X, estimate_Y, p)

    if p['run_cent_semi_exact'] and p['run_cent_param']:
        semi_param_err = semi_parametric_error(estimate_X_semi, estimate_Y_semi, x_hat2_r, x_hat2_i, p, murphy_check=p['murphy_semi'])

    if p['run_cent_gpr']:
        bound = p['boundary']
        [X, Y] = get_spaced_X_Y(p)
        estimatee = get_beta(X + Y * 1j, bound, p).reshape(X.shape)
        wind_est = estimate_X + 1j * estimate_Y
        estimatee = estimatee.reshape(wind_est.shape)

        point_wise_std_and_err( estimatee, wind_est, wind_variance, p, plot=False, save_plot=False )

        r_norm_nees, i_norm_nees = NEES(estimatee, wind_est, wind_variance)




        norm_nees = r_norm_nees + i_norm_nees


        cent_results_p['norm_nees'].append(norm_nees)


        cent_results_p['gpr_cov'].append(wind_variance)
        cent_results_p['gpr_cov_mean'].append(np.mean(wind_variance.diagonal()))
        cent_results_p['gpr_r'].append(estimate_X)
        cent_results_p['gpr_i'].append(estimate_Y)

    if p['run_cent_semi_exact'] and p['run_cent_param']:
        bound = p['boundary']
        [X, Y] = get_spaced_X_Y(p)
        estimatee = get_beta(X + Y * 1j, bound, p).reshape(X.shape)
        wind_est = estimate_X + 1j * estimate_Y
        estimatee = estimatee.reshape(wind_est.shape)
        wind_est_res = estimate_X_semi + 1j * estimate_Y_semi
        r_semi_nees, i_semi_nees = NEES(estimatee, wind_est_res, wind_variance_res)
        semi_nees = r_semi_nees + i_semi_nees
        cent_results_p['semi_nees'].append(semi_nees)


        cent_results_p['semi_cov_mean'].append( np.mean( wind_variance_res.diagonal() ) )

        cent_results_p['semi_r'].append(estimate_X_semi)
        cent_results_p['semi_i'].append(estimate_Y_semi)
        cent_results_p['semi_cov'].append(wind_variance_res)

    return non_param_err, semi_param_err, param_err, cent_results_p  #estimate_X, estimate_Y, wind_variance, norm_nees, semi_nees

def murphy_semi_method(agent, p):  # this is called for each agent
    # x_hat2_r = agent.get_x_hat2_r()
    # x_hat2_i = agent.get_x_hat2_i()
    # Y_i = agent.get_y_i()
    # Y_r = agent.get_y_r()
    global_x_hat2_r = agent.global_x_hat2_r
    global_x_hat2_i = agent.global_x_hat2_i
    global_Y_i = agent.global_Y_i
    global_Y_r = agent.global_Y_r

    wind = agent.wind_field_meas
    if len(wind.shape) == 1:
        wind = wind.reshape(1,4)
    estX_res, estY_res, wind_var_res = murphy_semi_GPR_calc(p, wind, global_x_hat2_r, global_x_hat2_i, global_Y_r, global_Y_i)
    return estX_res, estY_res, wind_var_res, agent


def dec_semi_parametric( agent, p):
    bound = p['boundary']
    r = agent.current_position #get_position()
    x_hat2_r = agent.local_x_hat2_r #get_x_hat2_r()
    x_hat2_i = agent.local_x_hat2_i #get_x_hat2_i()
    wind_f_m_r = agent.wind_field_meas_res #get_wind_field_meas_res()
    temp_res = np.concatenate((wind_f_m_r, np.asarray([r.real, r.imag, 0.0, 0.0]).reshape(1,4))) \
        if wind_f_m_r.size else np.asarray([r.real, r.imag, 0.0, 0.0]).transpose()

    if len(temp_res.shape) == 1:
        temp_res = temp_res.reshape(1,temp_res.shape[0])

    wind_f_m_r = temp_res

    f_res = get_beta(wind_f_m_r[:, 0] + wind_f_m_r[:, 1] * 1j, bound, p)
    parametric_f_all = (get_estimated_beta(wind_f_m_r[:, 0] + wind_f_m_r[:, 1] * 1j, x_hat2_r, bound) +
                        get_estimated_beta(wind_f_m_r[:, 0] + wind_f_m_r[:, 1] * 1j, x_hat2_i, bound) * 1j)

    z_hat = f_res - parametric_f_all  # this will look at the error rather than the straight measurement
    wind_f_m_r[:, 2] = z_hat.real
    wind_f_m_r[:, 3] = z_hat.imag
    # agent.set_wind_field_meas_res( wind_f_m_r )
    agent.wind_field_meas_res = wind_f_m_r
    estimate_X_res, estimate_Y_res, wind_variance_res = GPR_calc(p, agent.wind_field_meas_res)
    return estimate_X_res, estimate_Y_res, wind_variance_res, agent

def dec_super_semi_parametric( agent, p):
    bound = p['boundary']
    alen = bound.real
    alen_linspace = np.linspace(0, alen, p['n_2'])
    [X, Y] = np.meshgrid(alen_linspace, alen_linspace)

    r = agent.get_position()
    x_hat2_r = agent.get_x_hat2_r()
    x_hat2_i = agent.get_x_hat2_i()
    param_cov_r = agent.get_param_spatial_cov_r()
    param_cov_i = agent.get_param_spatial_cov_i()
    semi_X = agent.get_semi_gp_x()
    semi_Y = agent.get_semi_gp_y()
    semi_cov = agent.get_semi_gp_covariance()

    wind_est = semi_X + 1j * semi_Y
    gpr_est_err = wind_est.reshape(X.shape)
    r_in = X + Y * 1j
    param_estimated_flow_field = (get_estimated_beta(r_in, x_hat2_r, bound) + get_estimated_beta(r_in, x_hat2_i, bound) * 1j)
    added_wind_field = gpr_est_err + param_estimated_flow_field
    agent.set_added_wind_field(added_wind_field)

    added_est_X, added_est_Y, added_cov_matrix = GPR_calc(p, agent.get_added_wind_field(), w_sensor_err=param_cov_r)
    super_error = non_parametric_error(added_est_X, added_est_Y, p)
    print("SUPER ERROR: %s" % str(super_error))
    return added_est_X, added_est_Y, added_cov_matrix, agent

def cen_semi_parametric( r, x_hat2_r, x_hat2_i, p ):
    bound = p['boundary']
    temp_res = np.concatenate((p['wind_field_measures_res'],
                        np.asarray([r.real, r.imag, np.zeros(r.shape[0]), np.zeros(r.shape[0])]).transpose())) \
        if p['wind_field_measures_res'].size else np.asarray(
        [r.real, r.imag, np.zeros(r.shape[0]), np.zeros(r.shape[0])]).transpose()
    p['wind_field_measures_res'] = temp_res
    wind_f_m = p['wind_field_measures_res']
    # f_res is the true wind-field measures that we would measure based on all positions we have recorded...f_res is a matrix of measurements
    f_res = get_beta(wind_f_m[:, 0] + wind_f_m[:, 1] * 1j, bound, p)
    # parametric_f_all is the parametric estimation of the wind-field at our given positions r, basically its our model's guess at f_res
    parametric_f_all = (get_estimated_beta(wind_f_m[:, 0] + wind_f_m[:, 1] * 1j, x_hat2_r, bound) +
                        get_estimated_beta(wind_f_m[:, 0] + wind_f_m[:, 1] * 1j, x_hat2_i, bound) * 1j)
    z_hat = f_res - parametric_f_all  # this will look at the error of parametric model vs true wind-field measures
    p['wind_field_measures_res'][:, 2] = z_hat.real
    p['wind_field_measures_res'][:, 3] = z_hat.imag
    estimate_X_res, estimate_Y_res, wind_variance_res = GPR_calc(p, p['wind_field_measures_res'])
    return estimate_X_res, estimate_Y_res, wind_variance_res

def central_murphy_semi_method(r, x_hat2_r, x_hat2_i, p):
    Y_i = p['Y_i_cen']
    Y_r = p['Y_r_cen']

    # wind = p['wind_field_measures']
    wind = make_wind(r, p)

    estX_res, estY_res, wind_var_res = murphy_semi_GPR_calc(p, wind, x_hat2_r, x_hat2_i, Y_r, Y_i)
    return estX_res, estY_res, wind_var_res

def dec_non_parametric( agent, p ):
    r = agent.r
    wind_f_m = agent.wind_field_meas
    f = get_beta(r, p['boundary'], p)

    temp_wind = np.vstack((wind_f_m, np.asarray([r.real, r.imag, (f.real).flatten()[0], (f.imag).flatten()[0]]).transpose())) \
        if wind_f_m.size else np.asarray([r.real, r.imag, (f.real).flatten()[0], (f.imag).flatten()[0]]).transpose()

    wind_f_m = temp_wind

    if p['sliding_data_window']:
        if wind_f_m.shape[0] > p['win_size']: # meaning our measurements are bigger than our data window, we stop holding the oldest measurement
            wind_f_m = np.delete(wind_f_m, 0, axis=0)
            print("Deleted Measurement Data, size of wind_f_m is now: %s" % str(wind_f_m.shape))
            # wind_f_m = prune_measurements(p)

    agent.wind_field_meas = wind_f_m

    agent_bool = False
    if agent.id == 0:
        agent_bool = True
    estimate_X, estimate_Y, wind_variance = GPR_calc(p, agent.wind_field_meas, agent_0=agent_bool)
    # if len(wind_f_m.shape) >= 2 and agent.get_id() == 0:
    #     poly = lagrange_approx(agent.get_wind_field_meas()[:, :2])
    return estimate_X, estimate_Y, wind_variance

def make_wind(r, p):
    f = get_beta(r, p['boundary'], p)
    temp_wind = np.concatenate((p['wind_field_measures'],
                                np.asarray([r.real, r.imag, (f.real).flatten(), (f.imag).flatten()]).transpose())) \
        if p['wind_field_measures'].size else np.asarray(
        [r.real, r.imag, (f.real).flatten(), (f.imag).flatten()]).transpose()
    if p['swapped_central'] and p['num_part'] == 2:
        first_agent, second_agent = [], []
        for i in range(temp_wind.shape[0]):
            if i % 2 == 0:  # if even
                first_agent.append(temp_wind[i])
            else:
                second_agent.append(temp_wind[i])
        temp_wind = np.concatenate((np.asarray(first_agent), np.asarray(second_agent)), axis=0)
    return temp_wind

def cen_non_parametric( r, p ):
    temp_wind = make_wind(r, p)
    p['wind_field_measures'] = temp_wind

    # p['wind_field_measures'] = prune_measurements(p)

    estimate_X, estimate_Y, wind_variance = GPR_calc(p, p['wind_field_measures'], central_bool=True)
    return estimate_X, estimate_Y, wind_variance


def random_wind_sensor_clipped_normal():
    x = np.random.normal(0, 1, 1)
    return x if x >= 0 else 0

def GPR_calc( p, wind, w_sensor_err=None, central_bool=False, agent_0=False ):
    '''
        Description
        :param p: Global Parameters for this run
        :param wind: either the wind field measures with or without info filter
        :return X estimate, Y estimate, wind variance:
    '''
    if w_sensor_err is None:
        if p['random_gp_noise']:
            w_sensor_err = random_wind_sensor_clipped_normal()
        else:
            w_sensor_err = p['wind_sensor_error']
    if len(wind.shape) > 1:
        K_GPR = create_K_GPR_matrix(wind, p)  # num_entries x num_entries shape
    else:  # Decentralized version where there is only one measurement...just skip until each agent as at least 2
        return 0, 0, 0
    p['Cent_K_nn'] = np.copy(K_GPR)
    # Update Ks (which is the relationship between measurement points and the grid points)
    Ks = create_Ks_matrix(wind, p)  # num_entries x 400 shape

    # visualize_K(K_GPR, p)
    # if agent_0:
    #     visualize_K(Ks, p)

    if p['use_cholesky']:
        L = np.linalg.cholesky( (K_GPR + w_sensor_err * np.eye(K_GPR.shape[0])) )

        alpha_r = np.linalg.solve(L.transpose(), np.linalg.solve(L, wind[:, 2]))
        alpha_i = np.linalg.solve(L.transpose(), np.linalg.solve(L, wind[:, 3]))
        estimate_X = np.matmul(Ks.transpose(), alpha_r)
        estimate_Y = np.matmul(Ks.transpose(), alpha_i)

        v = np.linalg.solve(L, Ks)
        chol_cov_right = np.matmul( v.transpose(), v )
        wind_variance = p['k_ss'] - chol_cov_right

        if p['asserts']: # this checks and makes sure that the cholesky is performing the same way as the orig version
            K_ = (K_GPR + w_sensor_err * np.eye(K_GPR.shape[0]))
            LL = np.matmul(L, L.transpose())
            assert np.allclose(K_, LL)
            inv_K_ = np.linalg.inv(K_)
            inv_L = np.linalg.inv(L)
            inv_LL = np.matmul(inv_L.transpose(), inv_L)
            assert np.allclose(inv_K_, inv_LL)
            full_right_r = np.matmul(inv_K_, wind[:, 2])
            full_right_i = np.matmul(inv_K_, wind[:, 3])
            assert np.allclose(full_right_r, alpha_r)
            assert np.allclose(full_right_i, alpha_i)
            full_cov_right = np.matmul( Ks.transpose(), np.matmul(inv_K_, Ks) )
            assert np.allclose(full_cov_right, chol_cov_right)

    else:
        inv_K_GPR_w_err = np.linalg.inv(( K_GPR + w_sensor_err * np.eye(K_GPR.shape[0]) ))

        # Estimate Wind Velocities in X direction
        estimate_X = np.matmul(Ks.transpose(), np.matmul(inv_K_GPR_w_err, wind[:, 2]))

        # Estimate Wind Velocities in Y direction
        estimate_Y = np.matmul(Ks.transpose(), np.matmul(inv_K_GPR_w_err, wind[:, 3]))

        # Variance of estimate Uncertainty
        wind_variance = np.matmul((np.matmul(-Ks.transpose(), inv_K_GPR_w_err)), Ks) + p['k_ss']

    # k_ss is the covariance matrix between the points in the test set is k**
    # K_GPR is the covariance matrix for the training data is K
    # Ks is the covariance matrix between the training data and the test set is k*

    return estimate_X, estimate_Y, wind_variance

def create_K_GPR_matrix( wind, p ):
    if p['vectorize_kernel']:
        reals = wind[:, 0]
        imags = wind[:, 1]
        r_diff = reals[np.newaxis, :] - reals[:, np.newaxis]
        i_diff = imags[np.newaxis, :] - imags[:, np.newaxis]
        vec_K_GPR = vec_laplace_kernel(r_diff, i_diff, p)
        return vec_K_GPR
    else:
        K_GPR = []
        for i in range(wind.shape[0]):
            row = [ p['kernel'](wind[i][0], wind[j][0], wind[i][1], wind[j][1], p) for j in range(wind.shape[0]) ]
            K_GPR.append(row)
        K_GPR = np.stack(K_GPR)
        return K_GPR

def create_Ks_matrix(wind, p):
    if p['vectorize_kernel']:
        a = p['want'][:, 0]
        b = wind[:, 0]
        ab_diff = a[np.newaxis, :] - b[:, np.newaxis]

        c = p['want'][:, 1]
        d = wind[:, 1]
        cd_diff = c[np.newaxis, :] - d[:, np.newaxis]
        vec_Ks = vec_laplace_kernel(ab_diff, cd_diff, p)

        return vec_Ks
    else:
        Ks = [ p['kernel'](p['want'][:, 0], wind[i][0], p['want'][:, 1], wind[i][1], p) for i in range(wind.shape[0]) ]
        Ks = np.stack(Ks)
        return Ks

def get_phi_s(b_coeffs_r, p):
    '''
    b_coeffs_r: this is the x_hat_r values that are the coefficients from the parametric model, only need the SHAPE
    return: the basis vectors for our want points or **test points
    '''
    bound = p['boundary']
    factor_r = math.pi / bound.real
    factor_i = math.pi / bound.imag

    r_in = np.asarray([w[0] + w[1] * 1j for w in p['want']])

    # [X, Y] = get_spaced_X_Y(p)
    # r_in = X + Y * 1j
    phi_s_lst = []
    for rr in r_in:#np.reshape(r_in, (X.shape[0] * X.shape[1])):
        cos_vec = get_cos_vector(rr, factor_r, factor_i, b_coeffs_r.shape[0])
        phi_s_lst.append(cos_vec)
    return np.stack(phi_s_lst)
def get_phi(positions, b_coeffs_r, p):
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


def murphy_semi_GPR_calc(p, wind, b_coeffs_r, b_coeffs_i, B_cov_r, B_cov_i, w_sensor_err=None):
    '''
        Description
        :param p: Global Parameters for this run
        :param wind: either the wind field measures with or without info filter
        :return X estimate, Y estimate, wind variance:
    '''
    eps = np.finfo(float).eps
    if w_sensor_err is None:
        if p['random_gp_noise']:
            w_sensor_err = random_wind_sensor_clipped_normal()
        else:
            w_sensor_err = p['wind_sensor_error']
    if len(wind.shape) > 1:
        K_GPR = create_K_GPR_matrix(wind, p) # num_entries x num_entries shape
    else:  # Decentralized version where there is only one measurement...just skip until each agent as at least 2
        return 0, 0, 0

    # ----- Get phi vars -----
    wind_pos_complex = (wind[:, 0] + 1j * wind[:, 1])   # gets complex value for the positions we've been
    phi = get_phi(wind_pos_complex, b_coeffs_r, p) # num_entries x 5 shape
    phi_s = get_phi_s(b_coeffs_r, p)    # 400x5 shape

    # Relationship between measurement points and the grid points
    Ks = create_Ks_matrix(wind, p) # num_entries x 400 shape
    Ks_t = Ks.transpose()

    if p['turn_off_B']:
        B_cov_r = B_cov_r * 0
        B_cov_i = B_cov_i * 0
        b_coeffs_r = b_coeffs_r * 0
        b_coeffs_i = b_coeffs_i * 0

    if p['use_cholesky']:
        # estimate_X = np.matmul(np.matmul(Ks.transpose(), K_GPR_inv), wind[:, 2])
        # remember that alpha = K_GPR_inv * wind[:,2]
        # remember that v = Ks.transpose() * L.transpose().inverse()
        # remember that v.transpose() * v = Ks.transpose() * K_GPR_inv * Ks
        # -------------------------- PREPARATION  -----------------------------
        # L = np.linalg.cholesky(K_GPR + w_sensor_err) # Error adds about 20 error points more to semi-param version
        # ----------------------------------------- K_GPR sensor_error change ------------------------------------------
        L = np.linalg.cholesky((K_GPR + w_sensor_err * np.eye(K_GPR.shape[0])))
        # ----------------------------------------- K_GPR sensor_error change ------------------------------------------
        alpha_r = np.linalg.solve(L.transpose(), np.linalg.solve(L, wind[:, 2]))  # wind[:, 2] is the real measurements
        alpha_i = np.linalg.solve(L.transpose(), np.linalg.solve(L, wind[:, 3]))  # wind[:, 3] is the imag measurements
        v = np.linalg.solve(L, Ks)
        # -------------------------- MEAN BETA CALCULATION --------------------
        phi_v = np.linalg.solve(L, phi)
        phi_v_mult = np.matmul( phi_v.transpose(), phi_v )                            # probs 5x5 shape

        # r_mean_beta_left = np.linalg.inv(phi_v_mult + B_cov_r)                        # 5x5 shape
        r_mean_beta_right = np.matmul(phi.transpose(), alpha_r) + np.matmul(B_cov_r, b_coeffs_r)
        try:
            r_beta_L = np.linalg.cholesky(phi_v_mult + B_cov_r)
        except:
            np.fill_diagonal(phi_v_mult, phi_v_mult.diagonal() + eps)
            r_beta_L = np.linalg.cholesky(phi_v_mult + B_cov_r)
        r_mean_beta = np.linalg.solve(r_beta_L.transpose(), np.linalg.solve(r_beta_L, r_mean_beta_right))
        # r_mean_beta = np.matmul(r_mean_beta_left, r_mean_beta_right)
        # i_mean_beta_left = np.linalg.inv(phi_v_mult + B_cov_i)  # 5x5 shape
        i_mean_beta_right = np.matmul(phi.transpose(), alpha_i) + np.matmul(B_cov_i, b_coeffs_i)
        try:
            i_beta_L = np.linalg.cholesky(phi_v_mult + B_cov_i)
        except:
            np.fill_diagonal(phi_v_mult, phi_v_mult.diagonal() + eps)
            i_beta_L = np.linalg.cholesky(phi_v_mult + B_cov_i)
        i_mean_beta = np.linalg.solve(i_beta_L.transpose(), np.linalg.solve(i_beta_L, i_mean_beta_right))
        # i_mean_beta = np.matmul(i_mean_beta_left, i_mean_beta_right)

        # -------------------------- MEAN CALCULATION -------------------------
        r_mean_diff = (wind[:, 2] - np.matmul(phi, r_mean_beta))
        i_mean_diff = (wind[:, 3] - np.matmul(phi, i_mean_beta))
        r_mean_alpha = np.linalg.solve(L.transpose(), np.linalg.solve(L, r_mean_diff))
        i_mean_alpha = np.linalg.solve(L.transpose(), np.linalg.solve(L, i_mean_diff))
        mean_X = np.matmul(phi_s, r_mean_beta) + np.matmul(Ks_t, r_mean_alpha)
        mean_Y = np.matmul(phi_s, i_mean_beta) + np.matmul(Ks_t, i_mean_alpha)
        # -------------------------- COV CALCULATION --------------------------
        R_alpha = np.linalg.solve(L.transpose(), np.linalg.solve(L, Ks))
        R = phi_s.transpose() - (np.matmul(phi.transpose(), R_alpha))
        cov_left = p['k_ss']
        cov_mid = np.matmul( v.transpose(), v )
        # cov_right = np.matmul(R.transpose(), np.matmul(np.linalg.inv(B_cov_r + phi_v_mult), R))
        phi_B_L = np.linalg.cholesky(B_cov_r + phi_v_mult)
        R_v = np.linalg.solve(phi_B_L, R)
        cov_right = np.matmul( R_v.transpose(), R_v )
        full_cov = cov_left - cov_mid + cov_right

        if p['asserts']:  # this checks and makes sure that the cholesky is performing the same way as the orig version
            K_ = (K_GPR + w_sensor_err * np.eye(K_GPR.shape[0]))
            LL = np.matmul(L, L.transpose())
            assert np.allclose(K_, LL)
            inv_K_ = np.linalg.inv(K_)
            inv_L = np.linalg.inv(L)
            inv_LL = np.matmul(inv_L.transpose(), inv_L)
            assert np.allclose(inv_K_, inv_LL)
            # r_orig_mean_beta_right = np.matmul(phi.transpose(), np.matmul(inv_K_, wind[:, 2])) + np.matmul(B_cov_r, b_coeffs_r)
            # i_orig_mean_beta_right = np.matmul(phi.transpose(), np.matmul(inv_K_, wind[:, 3])) + np.matmul(B_cov_i, b_coeffs_i)
            # assert np.allclose(r_orig_mean_beta_right, r_mean_beta_right)
            # assert np.allclose(i_orig_mean_beta_right, i_mean_beta_right)
            og_K_GPR_inv = np.linalg.inv((K_GPR + w_sensor_err * np.eye(K_GPR.shape[0])))
            og_r_inner = (np.matmul(phi.transpose(), np.matmul(og_K_GPR_inv, phi))) + B_cov_r
            og_i_inner = (np.matmul(phi.transpose(), np.matmul(og_K_GPR_inv, phi))) + B_cov_i
            try:
                og_r_mean_beta_left = np.linalg.inv(og_r_inner)  # 5x5 shape
            except:
                np.fill_diagonal(og_r_inner, og_r_inner.diagonal() + eps)
                og_r_mean_beta_left = np.linalg.inv(og_r_inner)
            og_r_mean_beta_right = np.matmul(phi.transpose(), np.matmul(og_K_GPR_inv, wind[:, 2])) + np.matmul(B_cov_r, b_coeffs_r)
            og_r_mean_beta = np.matmul(og_r_mean_beta_left, og_r_mean_beta_right)
            try:
                og_i_mean_beta_left = np.linalg.inv(og_i_inner)  # 5x5 shape
            except:
                np.fill_diagonal(og_i_inner, og_i_inner.diagonal() + eps)
                og_i_mean_beta_left = np.linalg.inv(og_i_inner)
            og_i_mean_beta_right = np.matmul(phi.transpose(), np.matmul(og_K_GPR_inv, wind[:, 3])) + np.matmul(B_cov_i, b_coeffs_i)
            og_i_mean_beta = np.matmul(og_i_mean_beta_left, og_i_mean_beta_right)
            og_mean_X = np.matmul(phi_s, og_r_mean_beta) + np.matmul(Ks_t, np.matmul(og_K_GPR_inv, (wind[:, 2] - np.matmul(phi, og_r_mean_beta))))
            og_mean_Y = np.matmul(phi_s, og_i_mean_beta) + np.matmul(Ks_t, np.matmul(og_K_GPR_inv, (wind[:, 3] - np.matmul(phi, og_i_mean_beta))))
            og_R = phi_s.transpose() - (np.matmul(phi.transpose(), np.matmul(og_K_GPR_inv, Ks)))
            og_cov_left = p['k_ss']
            og_cov_mid = np.matmul(Ks_t, np.matmul(og_K_GPR_inv, Ks))
            og_cov_right_inner = B_cov_r + np.matmul(phi.transpose(), np.matmul(og_K_GPR_inv, phi))
            try:
                og_cov_right = np.matmul(og_R.transpose(), np.matmul(np.linalg.inv(og_cov_right_inner), og_R))
            except:
                np.fill_diagonal(og_cov_right_inner, og_cov_right_inner.diagonal() + eps)
                og_cov_right = np.matmul(og_R.transpose(), np.matmul(np.linalg.inv(og_cov_right_inner), og_R))
            og_full_cov = og_cov_left - og_cov_mid + og_cov_right
            assert np.allclose(og_mean_X, mean_X, rtol=1e-5, atol=1e-5)
            assert np.allclose(og_mean_Y, mean_Y, rtol=1e-5, atol=1e-5)
            assert np.allclose(og_full_cov, full_cov, rtol=1e-5, atol=1e-5)




    else: # normal version i.e. non-cholesky version
        # K_GPR_inv = np.linalg.inv(K_GPR + w_sensor_err) # Error adds about 20 error points more to semi-param version
        # ----------------------------------------- K_GPR sensor_error change ------------------------------------------
        K_GPR_inv = np.linalg.inv((K_GPR + w_sensor_err * np.eye(K_GPR.shape[0])))
        # ----------------------------------------- K_GPR sensor_error change ------------------------------------------
        r_inner = (np.matmul(phi.transpose(), np.matmul(K_GPR_inv, phi))) + B_cov_r
        i_inner = (np.matmul(phi.transpose(), np.matmul(K_GPR_inv, phi))) + B_cov_i
        try:
            r_mean_beta_left = np.linalg.inv(r_inner)  # 5x5 shape
        except:
            np.fill_diagonal(r_inner, r_inner.diagonal() + eps)
            r_mean_beta_left = np.linalg.inv(r_inner)
        r_mean_beta_right = np.matmul(phi.transpose(), np.matmul(K_GPR_inv, wind[:, 2])) + np.matmul(B_cov_r,b_coeffs_r)
        r_mean_beta = np.matmul(r_mean_beta_left, r_mean_beta_right)
        try:
            i_mean_beta_left = np.linalg.inv(i_inner)  # 5x5 shape
        except:
            np.fill_diagonal(i_inner, i_inner.diagonal() + eps)
            i_mean_beta_left = np.linalg.inv(i_inner)
        i_mean_beta_right = np.matmul(phi.transpose(), np.matmul(K_GPR_inv, wind[:, 3])) + np.matmul(B_cov_i,b_coeffs_i)
        i_mean_beta = np.matmul(i_mean_beta_left, i_mean_beta_right)
        mean_X = np.matmul(phi_s, r_mean_beta) + np.matmul(Ks_t, np.matmul(K_GPR_inv, (wind[:, 2] - np.matmul(phi, r_mean_beta))))
        mean_Y = np.matmul(phi_s, i_mean_beta) + np.matmul(Ks_t, np.matmul(K_GPR_inv, (wind[:, 3] - np.matmul(phi, i_mean_beta))))
        R = phi_s.transpose() - (np.matmul(phi.transpose(), np.matmul(K_GPR_inv, Ks)))
        cov_left = p['k_ss']
        cov_mid = np.matmul(Ks_t, np.matmul(K_GPR_inv, Ks))
        cov_right_inner = B_cov_r + np.matmul(phi.transpose(), np.matmul(K_GPR_inv, phi))
        try:
            cov_right = np.matmul(R.transpose(), np.matmul(np.linalg.inv(cov_right_inner), R))
        except:
            np.fill_diagonal(cov_right_inner, cov_right_inner.diagonal() + eps)
            cov_right = np.matmul(R.transpose(), np.matmul(np.linalg.inv(cov_right_inner), R))
        full_cov = cov_left - cov_mid + cov_right

    # in murphy's equations the B is inverted; our B_covs are already inverted for information so we don't invert here

    # ------------------- These are the equations from section 15.2.6 from Murphy's book -----------------
    # mean_X = phi_s^T * mean_beta + Ks_t * K_GPR_inv * (wind[:,2] - phi * mean_beta)
    # mean_beta = (phi^T * K_GPR_inv * phi + B_cov_r)^(-1) * (phi * K_GPR_inv * wind[:,2] + B_cov_r * b_coeffs_r)
    # full_cov = p['k_ss'] - Ks_t * K_GPR_inv * Ks + R^T * (B_cov_r + phi * K_GPR_inv * phi^T)^(-1) * R
    # R = phi_s - phi * K_GPR_inv * K_s
    # ^^ Murphy has the equation wrong, got correct one from Rasmussen and William's book Gaussian Processes for
    # Machine Learning 2006 section 2.7, under equation 2.41 for R
    # ------------------- These are the equations from section 15.2.6 from Murphy's book -----------------
    # mean_beta_left = np.linalg.inv( ( np.matmul(phi.transpose(), np.matmul(K_GPR_inv, phi)) ) + B_cov_r ) # 5x5 shape
    # mean_beta_right = np.matmul(phi.transpose(), np.matmul(K_GPR_inv, wind[:, 2])) + np.matmul(B_cov_r, b_coeffs_r)
    # # ^^ 5 x entries shape
    # # ^^ I added phi.transpose() to this equation and it doesn't show up in Murphy's equations
    # # ^^ I think this is correct because of what the left half of the equation has
    # mean_beta = np.matmul( mean_beta_left, mean_beta_right )
    # r_mean_beta_left = np.linalg.inv((np.matmul(phi.transpose(), np.matmul(K_GPR_inv, phi))) + B_cov_r)  # 5x5 shape
    # r_mean_beta_right = np.matmul(phi.transpose(), np.matmul(K_GPR_inv, wind[:, 2])) + np.matmul(B_cov_r, b_coeffs_r)
    # r_mean_beta = np.matmul(r_mean_beta_left, r_mean_beta_right)
    # i_mean_beta_left = np.linalg.inv((np.matmul(phi.transpose(), np.matmul(K_GPR_inv, phi))) + B_cov_i)  # 5x5 shape
    # i_mean_beta_right = np.matmul(phi.transpose(), np.matmul(K_GPR_inv, wind[:, 2])) + np.matmul(B_cov_i,b_coeffs_i)
    # i_mean_beta = np.matmul(i_mean_beta_left, i_mean_beta_right)

    # mean_X = np.matmul(phi_s, r_mean_beta) + np.matmul(Ks_t, np.matmul(K_GPR_inv, (wind[:, 2] - np.matmul(phi, r_mean_beta))))
    # mean_X has a resulting shape of (400,)
    # ^^ took off the transpose for phi_s to get the sizes to work
    # mean_Y = np.matmul(phi_s, i_mean_beta) + np.matmul(Ks_t, np.matmul(K_GPR_inv, (wind[:, 3] - np.matmul(phi, i_mean_beta))))
    # mean_Y has a resulting shape of (400,)
    # ^^ took off the transpose for phi_s to get the sizes to work

    # R = phi_s.transpose() - ( np.matmul( phi.transpose(), np.matmul( K_GPR_inv, Ks ) ) ) # R should be 5 x 400 in shape
    # ^^ added transposes to phi_s and phi

    # cov_left = p['k_ss']
    # cov_mid = np.matmul( Ks_t, np.matmul( K_GPR_inv, Ks ) )
    # cov_right = np.matmul(R.transpose(), np.matmul( np.linalg.inv( B_cov_r + np.matmul(phi.transpose(), np.matmul(K_GPR_inv, phi)) ), R ))
    # ^^ switched the phi's transposes in this one
    # cov_right seems like it has to be 400 x 400 in shape

    # full_cov = cov_left - cov_mid + cov_right
    return mean_X, mean_Y, full_cov



def prune_measurements( p ):
    '''
        Delete the measurement with least spread, this would be used if we have a storage limit, essentially this
        method looks at all the measurements and will delete measurement points that are most similar to another
        measurement point (ie almost deleting duplicate measurements due to memory constraints)
        :param p: Global Parameters for this run
        :return pruned: Which is a list of np arrays that contain the pruned version of our measurements
    '''
    return p['wind_field_measures']


def lagrange_approx(positions):
    x = positions[:,0]
    y = positions[:,1]
    poly = lagrange( x, y )
    newton = coef(x, y)
    print("Positions: %s" % str(positions))
    # print("x: %s" % str(x))
    # print("y: %s" % str(y))
    print("Lagrange Coeff: %s" % str(poly.c))
    print("Newton Coeff: %s" % str(newton))
    plt.plot(x, poly(x), color='blue')
    plt.scatter(x, y, color='red')
    plt.show()
    return poly

def coef(x, y):
    '''x : array of data points
       y : array of f(x)  '''
    x.astype(float)
    y.astype(float)
    n = len(x)
    a = []
    for i in range(n):
        a.append(y[i])

    for j in range(1, n):

        for i in range(n-1, j-1, -1):
            a[i] = float(a[i]-a[i-1])/float(x[i]-x[i-j])

    return np.array(a) # return an array of coefficient

def Eval(a, x, r):
    #  ''' a : array returned by function coef()
    #     x : array of data points
    #     r : the node to interpolate at
    # '''
    x.astype(float)
    n = len( a ) - 1
    temp = a[n] + (r - x[n])
    for i in range( n - 1, -1, -1 ):
        temp = temp * ( r - x[i] ) + a[i]
    return temp # return the y_value interpolation


def is_pos_def(x):
    return np.all(np.linalg.eigvals(x) > 0)
