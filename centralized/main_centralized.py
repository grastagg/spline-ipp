import time
import numpy as np
from filters.filters import cent_info_filter
from gpr.gp import central_update_wind_field
from ode import get_beta, get_estimated_beta
from metrics.bhatta import bhattacharyya_gaussian_distance
from clustering.cluster_positions import cluster_past_positions
from calc_error import semi_parametric_error, non_parametric_error
from plot_code.visualize import simple_quiver_plot, quiver_plot, wind_var_plot

import seaborn as sns
import matplotlib.pyplot as plt

def scale(val, minn, maxx, scale_val):
    return (((val - minn) / (maxx - minn)) * scale_val)

def visualize_cov( input_mat, all_r, descr ):
    '''
    Used code from https://juanitorduz.github.io/gaussian_process_reg/
    '''
    x, y = [], []
    for comp in all_r:
        x.append(scale(comp.real, 0, 50, 20))
        y.append(scale(comp.imag, 0, 50, 20))

    sns.set_style(
    style='darkgrid',
    rc={'axes.facecolor': '.9', 'grid.color': '.8'})
    sns.set_palette(palette='deep')
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(data=input_mat, cmap='Blues', ax=ax)
    ax.set(title=descr)
    ax.invert_yaxis()
    plt.scatter(x, y, label='all_points', color='lightcoral')
    plt.show()
    return

def meaner(lst, p):
    if len(lst) == 0:
        return p['re_cluster_threshold']
    return sum(lst) / len(lst)

def centralized_main( r, z, p, cent_results_p, central_sparse, theta ):
    # Errors:
    cent_sparse_err = ""
    cent_semi_sgpr_err = ""

    # centralized information filter method
    start = time.time()
    if p['run_cent_param']:
        cen_x_hat2_i, cen_x_hat2_r = cent_info_filter(r, z, p)
        cent_results_p['cent_p_time'].append((time.time() - start))
    else:
        cen_x_hat2_i, cen_x_hat2_r = None, None

    non_param_err, semi_param_err, param_err, cent_results_p = central_update_wind_field(r, cen_x_hat2_r, cen_x_hat2_i, p, cent_results_p)

    cent_results_p['all_r'] = cent_results_p['all_r'] + list(r)
    cent_results_p['all_z'] = cent_results_p['all_z'] + list(z)

    # Clustering of known data points
    cl_time = 0.0
    # if p['counter_'] % 15 == 0 and p['counter_'] >= p['num_inducing_points']:
    # if meaner(central_sparse[0].re_cluster_list, p) < p['re_cluster_threshold'] or p['counter_'] == p['num_inducing_points']:
    if len(central_sparse[0].re_cluster_list) < 2:
        pass # IMPORTANT: Today we need to try the best event triggered version for sgpr 5000 and see how many it does...last one did 224 cluster sessions, last cluster session had 324 clusters
    elif central_sparse[0].re_cluster_list[-1] < p['re_cluster_threshold'] or central_sparse[0].re_cluster_list[-2] < p['re_cluster_threshold'] or p['counter_'] == p['num_inducing_points']:
    #     # if the mean of the most recent points K_uf max value is too low then we re-cluster, or we have epochs == num_inducing_points
    # elif central_sparse[0].max_cluster_bool:
        print(f"============================= WE ARE RE-CLUSTERING AT TIME STEP: {p['counter_']} =============================")
        cluster_time = time.time()
        num_cluster, centers, clusters = cluster_past_positions(cent_results_p['all_r'], p, show_plots=False)
        cl_time = time.time() - cluster_time
        print("Cluster time: %s seconds" % str(cl_time))
        central_sparse[0].re_cluster_bool = True
        central_sparse[0].max_cluster_bool = False

    # ------------------------------------------ CENTRAL SPARSE MODELS -------------------------------------------------
    if p['run_cent_sgpr']:
        start = time.time()
        sparse_model = central_sparse[0]
        sparse_model.update_data(cent_results_p['all_r'], cent_results_p['all_z'])
        # sparse_model.add_temp_inducing(list(r), list(z))

        # if p['counter_'] % 15 == 0 and p['counter_'] >= p['num_inducing_points']:  # only optimize every 15 timesteps
        if central_sparse[0].re_cluster_bool:  # this gets set up above when the event triggering tells us to re-cluster
            sparse_model.optimize_params_and_inducing(seeds=centers)  # get centers from if statement above
            cent_results_p['central_time_step_cluster'].append( p['counter_'] )
            central_sparse[0].re_cluster_list = []      # must reset list so averages work
            if not(p['run_cent_semi_sgpr'] and p['run_cent_param']):
                central_sparse[0].re_cluster_bool = False  # must turn off so we don't enter again next loop

        sparse_model.prediction(p['want'])
        r_est, i_est = sparse_model.mean_r, sparse_model.mean_i
        cent_sparse_err = non_parametric_error(r_est, i_est, p)
        cent_results_p['cent_sparse_gpr_err'].append(cent_sparse_err)
        cent_results_p['cent_sgp_trace'].append(np.trace(sparse_model.cov))
        inter_time = time.time() - start
        cent_results_p['cent_sgp_time'].append((inter_time + cl_time))
        # if p['counter_'] == 2276:
        #     print("hey you")

    if p['run_cent_semi_sgpr'] and p['run_cent_param']:
        start = time.time()
        semi_sgpr_model = central_sparse[1]
        semi_sgpr_model.update_data(cent_results_p['all_r'], cent_results_p['all_z'])
        # semi_sgpr_model.add_temp_inducing(list(r), list(z))
        # if p['counter_'] % 15 == 0 and p['counter_'] >= p['num_inducing_points']:  # only optimize every 15 timesteps

        if central_sparse[0].re_cluster_bool:
            semi_sgpr_model.optimize_params_and_inducing(seeds=centers)
            central_sparse[0].re_cluster_bool = False  # must turn off so we don't enter again next loop

        semi_sgpr_model.semi_prediction(cen_x_hat2_r, cen_x_hat2_i, p['Y_r_cen'], p['Y_i_cen'], X_test=p['want'])
        r_est, i_est = semi_sgpr_model.mean_r, semi_sgpr_model.mean_i
        cent_semi_sgpr_err = semi_parametric_error(r_est, i_est, cen_x_hat2_r, cen_x_hat2_i, p, murphy_check=p['murphy_semi'])
        cent_results_p['cent_semi_sgpr_err'].append(cent_semi_sgpr_err)
        cent_results_p['cent_semi_sgp_trace'].append(np.trace(semi_sgpr_model.cov))
        cent_results_p['cent_semi_sgp_time'].append((time.time() - start) + cl_time)


    # ------------------------------------------ CENTRAL SPARSE MODELS -------------------------------------------------


    p['show_central_quiver'] = False
    if p['show_central_quiver'] and p['after_first_time_step']:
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
        # if p['nci_samples'] == p['num_samples']:
        #     simple_quiver_plot(X, Y, U, V, cent_results_p['gpr_r'][-1], cent_results_p['gpr_i'][-1], r, p, p['want'][:, 0], p['want'][:, 1], theta)
        # else:
        #     simple_quiver_plot(X, Y, U, V, cent_results_p['gpr_r'], cent_results_p['gpr_i'], r, p, p['want'][:, 0], p['want'][:, 1], theta)

        # simple_quiver_plot(X, Y, U, V, cent_results_p['gpr_r'][-1], cent_results_p['gpr_i'][-1], r, p, p['want'][:, 0],
        #                    p['want'][:, 1], theta, cent_results_p['all_r'])

        # simple_quiver_plot(X, Y, U, V, sparse_model.mean_r, sparse_model.mean_i, r, p, p['want'][:, 0],
        #                    p['want'][:, 1], theta, cent_results_p['all_r'])

        simple_quiver_plot(X, Y, U, V, semi_sgpr_model.mean_r, semi_sgpr_model.mean_i, r, p, p['want'][:, 0],
                           p['want'][:, 1], theta, cent_results_p['all_r'])

        # quiver_plot(X, Y, U, V, None, None, None, None, est_X, est_Y, r, p, p['want'][:, 0], p['want'][:, 1], non_cov, 'Non_Central')
        p['show_plots'] = False
        p['save_plots'] = False

    # print('{:<23} {:<25} {:<25} {:<25} {:<25} {:<25}'.format("Centralized Total Error", "Non-Parametric", "Semi-Parametric", "Parametric", "Sparse", "Semi-Sparse"))
    # print('{:<23} {:<25} {:<25} {:<25} {:<25} {:<25}'.format('', non_param_err, semi_param_err, param_err, cent_sparse_err, cent_semi_sgpr_err))

    cent_results_p['param_cov_mean'].append( np.mean(np.linalg.inv(p['Y_r_cen']).diagonal()) )

    if p['nb'] == p['tb']:
        cent_results_p['coeff_abs_err'].append( np.abs( ((p['a_r'] + 1j*p['a_i']) - (cen_x_hat2_r + 1j*cen_x_hat2_i)) ) )
        cent_results_p['coeffs_r'].append(cen_x_hat2_r)
        cent_results_p['coeffs_i'].append(cen_x_hat2_i)
        cent_results_p['coeffs_P'].append(np.linalg.inv(p['Y_r_cen']))
        cent_results_p['coeff_diag_P'].append(np.linalg.inv(p['Y_r_cen']).diagonal())

    # plots of sparse
    bro = True
    if bro:
        p['save_plots'] = False
        p['show_plots'] = True
        # wind_var_plot( sparse_model.cov, p, "Centralized Sparse Cov", inducing_points=[sparse_model.X_ur, sparse_model.X_ui])
        # wind_var_plot(semi_sgpr_model.cov, p, "Centralized Semi-Sparse Cov", inducing_points=[semi_sgpr_model.X_ur, semi_sgpr_model.X_ui])
        # wind_var_plot(cent_results_p['semi_cov'][-1], p, "Centralized Semi Cov")
        # wind_var_plot(cent_results_p['gpr_cov'][-1], p, "Centralized Non Cov")
        p['save_plots'], p['show_plots'] = False, False

    # # Visualize Some Covs
    # # visualize_cov(cent_results_p['gpr_cov'][-1], cent_results_p['all_r'], "Centralized GPR Cov")
    # row_0 = cent_results_p['gpr_cov'][-1][200].reshape(20,20)
    # print(f"row_0 size: {row_0.shape}")
    # visualize_cov(row_0, cent_results_p['all_r'], "Centralized GPR Cov Row 0")

    return non_param_err, semi_param_err, param_err, cent_results_p