import sys
import numpy as np
from termcolor import colored
import matplotlib.pyplot as plt
from ode import get_beta, get_estimated_beta


def plot_flow_field_info( r, est_X, est_Y, wind_var, est_X_res, est_Y_res, wind_var_res, p, a_r_close, a_i_close ):
    print(colored("\n---Top of Plotting Wind Field Estimations---", 'blue'))
    bound = p['boundary']
    alen = bound.real
    alen_linspace = np.linspace(0, alen, int(alen/2.5))
    [X, Y] = np.meshgrid( alen_linspace, alen_linspace )
    beta = get_beta( X + Y * 1j, bound, p ).reshape(X.shape)
    q_len = 7
    wind_scalar = 2
    U = q_len * beta.real + 0 * X
    V = q_len * beta.imag + 0 * Y

    #--------------Non-Parametric Version--------------
    non_param_err = non_parametric_plots( X, Y, U, V, est_X, est_Y, r, beta, wind_var, p )

    #--------------Semi-Parametric Version--------------
    semi_param_err = semi_parametric_plots(X, Y, U, V, est_X_res, est_Y_res, a_r_close, a_i_close, beta, wind_var_res, r, p)

    sys.exit(0)
    print()

    return non_param_err, semi_param_err


def non_parametric_plots( X, Y, U, V, est_X, est_Y, r, beta, wind_var, p ):
    wind_scalar = 2
    X_ = p['wind_field_measures'][:, 0]
    Y_ = p['wind_field_measures'][:, 1]
    U_ = wind_scalar * p['wind_field_measures'][:, 2]
    V_ = wind_scalar * p['wind_field_measures'][:, 3]
    p['title_'] = "Non-Parametric Field Estimate"

    quiver_plot(X, Y, U, V, X_, Y_, U_, V_, wind_scalar * est_X, wind_scalar * est_Y, r, p)

    wind_est = est_X + 1j * est_Y
    wind_est_2 = wind_est.reshape(X.shape)
    data = np.abs(beta - wind_est_2)
    non_param_err = error_plot(X, Y, data, "Non-Parametric Error", p)

    wind_var_plot(wind_var, p, 'GPR Estimated Field Variance for Non-Parametric')

    return non_param_err

def semi_parametric_plots( X, Y, U, V, est_X_res, est_Y_res, a_r_close, a_i_close, beta, wind_var_res, r, p ):
    bound = p['boundary']
    wind_var_plot(wind_var_res, p, 'GPR Estimated Field Variance for Semi-Parametric')

    wr = p['wind_field_measures_res']
    f_params_points = (get_estimated_beta(wr[:, 0] + wr[:, 1] * 1j, a_r_close, bound) +
                       get_estimated_beta(wr[:, 0] + wr[:, 1] * 1j, a_i_close, bound) * 1j)
    X_, Y_ = wr[:, 0], wr[:, 1]
    U_ = (wr[:, 2] + f_params_points.real)
    V_ = (wr[:, 3] + f_params_points.imag)
    f_param = (get_estimated_beta(p['want'][:, 0] + p['want'][:, 1] * 1j, a_r_close, bound) +
               get_estimated_beta(p['want'][:, 0] + p['want'][:, 1] * 1j, a_i_close, bound) * 1j).transpose()
    est_x_slot = (est_X_res + f_param[:].real)
    est_y_slot = (est_Y_res + f_param[:].imag)
    p['title_'] = "Semi-Parametric Field Estimate"

    quiver_plot(X, Y, U, V, X_, Y_, U_, V_, est_x_slot, est_y_slot, r, p)

    wind_est = est_X_res + 1j * est_Y_res
    wind_est_2 = wind_est.reshape(X.shape)
    r_in = X + Y * 1j
    f_param_2 = (get_estimated_beta(r_in, a_r_close, bound) + get_estimated_beta(r_in, a_i_close, bound) * 1j)
    wind_param = wind_est_2 + f_param_2
    data = np.abs(beta - wind_param)
    semi_param_err = error_plot(X, Y, data, "Semi-Parametric Error", p)

    return semi_param_err

def wind_var_plot( wind_var, p, title_ ):
    d = np.diag( wind_var )
    d_shape = d.reshape(p['flow_x'].shape)

    plt.pcolor(p['flow_x'][0,:], p['flow_y'][:,0], d_shape, shading='auto')#, vmax=.25)

    plt.title(title_)
    plt.colorbar()

    plt.xlabel('East (m)')
    plt.ylabel('North (m)')
    if p['show_plots']:
        plt.show()

def error_plot( X, Y, data, title_, p ):
    plt.pcolor( X, Y, data, shading='auto', vmax=.25 )

    plt.title(title_)
    plt.colorbar()

    plt.xlabel('East (m)')
    plt.ylabel('North (m)')

    if p['show_plots']:
        plt.show()

    return np.sum(data)



def quiver_plot(X, Y, U, V, X_, Y_, U_, V_, est_x_slot, est_y_slot, r, p):
    # q_len = 7
    wind_scalar = 2

    plt.title(p['title_'])
    # plt.quiver(X, Y, q_len * beta.real + 0 * X, q_len * beta.imag + 0 * Y, color='grey')#, scale=wind_scalar)
    # plt.quiver(wind[:,0], wind[:,1], wind_scalar * wind[:,2], wind_scalar * wind[:,3], color='lime', scale=wind_scalar)
    # plt.quiver( p['want'][:,0], p['want'][:,1], wind_scalar * est_x, wind_scalar * est_y, color='blue')#, scale=wind_scalar)
    plt.quiver(X, Y, U, V, color='grey')  # , scale=wind_scalar)
    plt.quiver(X_, Y_, U_, V_, color='lime', scale=wind_scalar) # the semi parametric needs scale to be 1 to look right
    plt.quiver( p['want'][:,0], p['want'][:,1], est_x_slot, est_y_slot, color='blue')#, scale=wind_scalar)

    for i in range( p['num_part'] ):
        plt.plot( r.real[i], r.imag[i], color='white', marker='o', markeredgecolor='red', markeredgewidth=2, markersize=12)

    # Those two plot commands I have skipped --- problem?????

    plt.xlabel('East (m)')
    plt.ylabel('North (m)')

    if p['show_plots']:
        plt.show()

# def quiver_plot(X, Y, beta, title_, wind, est_x, est_y, r, p):
#     q_len = 7
#     wind_scalar = 2
#
#     plt.title(title_)
#     plt.quiver(X, Y, q_len * beta.real + 0 * X, q_len * beta.imag + 0 * Y, color='grey')#, scale=wind_scalar)
#     plt.quiver(wind[:,0], wind[:,1], wind_scalar * wind[:,2], wind_scalar * wind[:,3], color='lime', scale=wind_scalar)
#     plt.quiver( p['want'][:,0], p['want'][:,1], wind_scalar * est_x, wind_scalar * est_y, color='blue')#, scale=wind_scalar)
#     for i in range( p['num_part'] ):
#         plt.plot( r.real[i], r.imag[i], color='white', marker='o', markeredgecolor='red', markeredgewidth=2, markersize=12)
#
#     # Those two plot commands I have skipped --- problem?????
#
#     plt.xlabel('East (m)')
#     plt.ylabel('North (m)')
#
#     plt.show()