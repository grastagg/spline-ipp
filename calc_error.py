import numpy as np
from ode import get_estimated_beta, get_beta


def parametric_error( agent, p ):
    bound = p['boundary']
    alen = bound.real
    alen_linspace = np.linspace(0, alen, p['n_2'])
    [X, Y] = np.meshgrid(alen_linspace, alen_linspace)
    r_in = X + Y * 1j
    beta = get_beta(X + Y * 1j, bound, p).reshape(X.shape)
    beta_2 = (get_estimated_beta(r_in, agent.get_x_hat2_r(), bound) + get_estimated_beta(r_in, agent.get_x_hat2_i(), bound) * 1j)
    data = np.abs(beta - beta_2)
    return np.sum(data)


def non_parametric_error(gp_x, gp_y, p):
    bound = p['boundary']
    alen = bound.real
    alen_linspace = np.linspace(0, alen, p['n_2'])
    [X, Y] = np.meshgrid(alen_linspace, alen_linspace)
    beta = get_beta(X + Y * 1j, bound, p).reshape(X.shape)

    # wind_est = agent.get_gp_x() + 1j * agent.get_gp_y()
    wind_est = gp_x + 1j * gp_y
    wind_est_2 = wind_est.reshape(X.shape)
    data = np.abs(beta - wind_est_2)
    non_param_err = np.sum(data)
    return non_param_err


def semi_parametric_error(est_X, est_Y, a_r_close, a_i_close, p):
    bound = p['boundary']
    alen = bound.real
    alen_linspace = np.linspace(0, alen, p['n_2'])
    [X, Y] = np.meshgrid(alen_linspace, alen_linspace)
    beta = get_beta(X + Y * 1j, bound, p).reshape(X.shape)

    wind_est = est_X + 1j * est_Y
    wind_est_2 = wind_est.reshape(X.shape)
    r_in = X + Y * 1j
    f_param_2 = (get_estimated_beta(r_in, a_r_close, bound) + get_estimated_beta(r_in, a_i_close, bound) * 1j)
    wind_param = wind_est_2 + f_param_2
    data = np.abs(beta - wind_param)

    return np.sum(data)