import sys
import numpy as np
from termcolor import colored
import matplotlib.pyplot as plt
from ode import get_beta, get_estimated_beta


def plot_flow_field_info( r, est_X, est_Y, wind_var, est_X_res, est_Y_res, wind_var_res, p, a_r_close, a_i_close, type_ ):
    # print(colored("\n---Top of Plotting Wind Field Estimations---", 'blue'))
    bound = p['boundary']
    alen = bound.real
    alen_linspace = np.linspace(0, alen, int(alen/2.5))
    [X, Y] = np.meshgrid( alen_linspace, alen_linspace )
    beta = get_beta( X + Y * 1j, bound, p ).reshape(X.shape)
    q_len = 7
    U = q_len * beta.real + 0 * X
    V = q_len * beta.imag + 0 * Y

    #--------------Non-Parametric Version--------------
    if 'numpy' in str(type(est_X)):
        non_param_err = non_parametric_plots(X, Y, U, V, est_X, est_Y, r, beta, wind_var, p, type_)
        semi_param_err = semi_parametric_plots(X, Y, U, V, est_X_res, est_Y_res, a_r_close, a_i_close, beta, wind_var_res, r, p, type_)
    else:
        non_param_err = 146
        semi_param_err = 146

    # #--------------Semi-Parametric Version-------------
    # semi_param_err = semi_parametric_plots(X, Y, U, V, est_X_res, est_Y_res, a_r_close, a_i_close, beta, wind_var_res, r, p)

    #--------------Parametric Version------------------
    param_err = parametric_plots( X, Y, U, V, a_r_close, a_i_close, beta, r, p, type_)

    return non_param_err, semi_param_err, param_err


def non_parametric_plots( X, Y, U, V, est_X, est_Y, r, beta, wind_var, p, type_ ):
    wind_scalar = 2
    X_ = p['wind_field_measures'][:, 0]
    Y_ = p['wind_field_measures'][:, 1]
    U_ = wind_scalar * p['wind_field_measures'][:, 2]
    V_ = wind_scalar * p['wind_field_measures'][:, 3]
    p['title_'] = "Non-Parametric Field Estimate " + type_

    if 'complex' in str(type(r)):
        pass
    else:
        quiver_plot(X, Y, U, V, X_, Y_, U_, V_, wind_scalar * est_X, wind_scalar * est_Y, r, p, p['want'][:,0], p['want'][:,1])

    wind_est = est_X + 1j * est_Y
    wind_est_2 = wind_est.reshape(X.shape)
    data = np.abs(beta - wind_est_2)
    t = "Non-Parametric Error " + type_
    non_param_err = error_plot(X, Y, data, t, p)

    t = 'GPR Estimated Field Variance for Non-Parametric ' + type_
    wind_var_plot(wind_var, p, t)

    return non_param_err

def semi_parametric_plots( X, Y, U, V, est_X_res, est_Y_res, a_r_close, a_i_close, beta, wind_var_res, r, p, type_ ):
    if 'complex' in str(type(r)):
        return 99999
    bound = p['boundary']
    t = 'GPR Estimated Field Variance for Semi-Parametric ' + type_
    wind_var_plot(wind_var_res, p, t)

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
    p['title_'] = "Semi-Parametric Field Estimate " + type_

    quiver_plot(X, Y, U, V, X_, Y_, U_, V_, est_x_slot, est_y_slot, r, p, p['want'][:,0], p['want'][:,1])

    wind_est = est_X_res + 1j * est_Y_res
    wind_est_2 = wind_est.reshape(X.shape)
    r_in = X + Y * 1j
    f_param_2 = (get_estimated_beta(r_in, a_r_close, bound) + get_estimated_beta(r_in, a_i_close, bound) * 1j)
    wind_param = wind_est_2 + f_param_2
    data = np.abs(beta - wind_param)
    t = "Semi-Parametric Error " + type_
    semi_param_err = error_plot(X, Y, data, t, p)

    return semi_param_err


def parametric_plots( X, Y, U, V, a_r_close, a_i_close, beta, r, p, type_):
    wind_scalar = 2
    q_len = 7
    r_in = X + Y * 1j
    bound = p['boundary']
    beta_2 = ( get_estimated_beta( r_in, a_r_close, bound ) + get_estimated_beta( r_in, a_i_close, bound) * 1j)
    data = np.abs(beta - beta_2)

    t = "Parametric Error " + type_
    param_err = error_plot( X, Y, data, t , p )
    if 'complex' in str(type(r)):
        return param_err

    p['title_'] = "Parametric Field Estimate " + type_
    X_ = p['wind_field_measures'][:,0]
    Y_ = p['wind_field_measures'][:,1]
    U_ = wind_scalar * p['wind_field_measures'][:,2]
    V_ = wind_scalar * p['wind_field_measures'][:, 3]
    est_X_slot = q_len * beta_2.real
    est_Y_slot = q_len * beta_2.imag
    quiver_plot(X, Y, U, V, X_, Y_, U_, V_, est_X_slot, est_Y_slot, r, p, X[1,:], Y[:,1])

    return param_err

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
    plt.clf()

def error_plot( X, Y, data, title_, p ):
    plt.pcolor( X, Y, data, shading='auto', vmax=.25 )

    plt.title(title_)
    plt.colorbar()

    plt.xlabel('East (m)')
    plt.ylabel('North (m)')

    if p['show_plots']:
        plt.show()
    plt.clf()
    return np.sum(data)



def quiver_plot(X, Y, U, V, X_, Y_, U_, V_, est_x_slot, est_y_slot, r, p, true_x, true_y):
    # q_len = 7
    wind_scalar = 2

    plt.title(p['title_'])
    plt.quiver(X, Y, U, V, color='grey')  # , scale=wind_scalar)
    plt.quiver(X_, Y_, U_, V_, color='lime', scale=wind_scalar) # the semi parametric needs scale to be 1 to look right
    plt.quiver( true_x, true_y, est_x_slot, est_y_slot, color='blue')#, scale=wind_scalar)

    for i in range( p['num_part'] ):
        plt.plot( r.real[i], r.imag[i], color='white', marker='o', markeredgecolor='red', markeredgewidth=2, markersize=12)

    # Those two plot commands I have skipped --- problem?????

    plt.xlabel('East (m)')
    plt.ylabel('North (m)')

    if p['show_plots']:
        plt.show()
    plt.clf()
    # plt.quiver(p['want'][:, 0], p['want'][:, 1], est_x_slot, est_y_slot, color='blue')  # , scale=wind_scalar)


def param_error_plot_comparisons( cent_param_err, agents, p ):
    plt.plot(cent_param_err, label='Centralized')
    for agent in agents:
        pre = 'Agent ' + str(agent.get_id()) + ' Pre Message'
        post = 'Agent ' + str(agent.get_id()) + ' Post Message'
        plt.plot(agent.get_param_err_pre_list(), label=pre)
        plt.plot(agent.get_param_err_post_list(), label=post)

    plt.ylabel('Loss')
    plt.xlabel('Time Steps')

    title = "Parametric Error Comparison with " + str(100 * p['message_drop_perc']) + "% Drop Rate"
    plt.title(title)
    plt.legend()

    plt.show()

def non_param_error_plot_comparisons( cent_non_param_err, agents, p ):
    plt.plot(cent_non_param_err, label='Centralized')
    for agent in agents:
        pre = 'Agent ' + str(agent.get_id()) + ' Pre Message'
        post = 'Agent ' + str(agent.get_id()) + ' Post Message'
        plt.plot(agent.get_non_param_err_pre_list(), label=pre)
        plt.plot(agent.get_non_param_err_post_list(), label=post)

    plt.ylabel('Loss')
    plt.xlabel('Time Steps')

    title = "Non-Parametric Error Comparison with " + str(100 * p['message_drop_perc']) + "% Drop Rate"
    plt.title(title)
    plt.legend()

    plt.show()
