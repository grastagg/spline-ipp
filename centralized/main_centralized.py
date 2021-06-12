import numpy as np
from filters.filters import cent_info_filter
from gpr.gp import central_update_wind_field
from ode import get_beta, get_estimated_beta
from plot_code.visualize import simple_quiver_plot, quiver_plot



def centralized_main( r, z, p, cent_results_p ):
    # centralized information filter method
    cen_x_hat2_i, cen_x_hat2_r = cent_info_filter(r, z, p)

    non_param_err, semi_param_err, param_err, cent_results_p = central_update_wind_field(r, cen_x_hat2_r, cen_x_hat2_i, p, cent_results_p)

    p['show_central_quiver'] = False
    if p['show_central_quiver'] and p['after_first_time_step']:
        p['show_plots'] = False
        p['save_plots'] = True
        bound = p['boundary']
        alen = bound.real
        alen_linspace = np.linspace(0, alen, p['n_2'])
        [X, Y] = np.meshgrid(alen_linspace, alen_linspace)
        beta = get_beta(X + Y * 1j, bound, p).reshape(X.shape)
        q_len = 7
        U = q_len * beta.real + 0 * X
        V = q_len * beta.imag + 0 * Y
        p['title_'] = "Non-Parametric Central"
        if p['nci_samples'] == p['num_samples']:
            simple_quiver_plot(X, Y, U, V, cent_results_p['gpr_r'][-1], cent_results_p['gpr_i'][-1], r, p, p['want'][:, 0], p['want'][:, 1])
        else:
            simple_quiver_plot(X, Y, U, V, cent_results_p['gpr_r'], cent_results_p['gpr_i'], r, p, p['want'][:, 0], p['want'][:, 1])
        # quiver_plot(X, Y, U, V, None, None, None, None, est_X, est_Y, r, p, p['want'][:, 0], p['want'][:, 1], non_cov, 'Non_Central')
        p['show_plots'] = False
        p['save_plots'] = False

    print('{:<23} {:<25} {:<25} {:<25}'.format("Centralized Total Error", "Non-Parametric", "Semi-Parametric", "Parametric"))
    print('{:<23} {:<25} {:<25} {:<25}'.format('', non_param_err, semi_param_err, param_err))

    cent_results_p['param_cov_mean'].append( np.mean(np.linalg.inv(p['Y_r_cen']).diagonal()) )

    if p['nb'] == p['tb']:
        cent_results_p['coeff_abs_err'].append( np.abs( ((p['a_r'] + 1j*p['a_i']) - (cen_x_hat2_r + 1j*cen_x_hat2_i)) ) )
        cent_results_p['coeffs_r'].append(cen_x_hat2_r)
        cent_results_p['coeffs_i'].append(cen_x_hat2_i)
        cent_results_p['coeffs_P'].append(np.linalg.inv(p['Y_r_cen']))
        cent_results_p['coeff_diag_P'].append(np.linalg.inv(p['Y_r_cen']).diagonal())

    return non_param_err, semi_param_err, param_err, cent_results_p  #est_X, est_Y, non_cov, norm_nees, semi_nees, cen_x_hat2_r, cen_x_hat2_i