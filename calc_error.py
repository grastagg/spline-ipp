import math
import numpy as np
from ode import get_estimated_beta, get_beta


def parametric_error( x_hat2_r, x_hat2_i, p ):
    bound = p['boundary']
    alen = bound.real
    alen_linspace = np.linspace(0, alen, p['n_2'])
    [X, Y] = np.meshgrid(alen_linspace, alen_linspace)
    r_in = X + Y * 1j
    beta = get_beta(X + Y * 1j, bound, p).reshape(X.shape)
    beta_2 = (get_estimated_beta(r_in, x_hat2_r, bound) + get_estimated_beta(r_in, x_hat2_i, bound) * 1j)
    data = np.abs(beta - beta_2)
    return np.sum(data)

def parametric_covariance( x_hat2_r, x_hat2_i, Y_r, Y_i, p ):
    bound = p['boundary']
    factor_r = math.pi / bound.real
    factor_i = math.pi / bound.imag
    alen = bound.real
    alen_linspace = np.linspace(0, alen, p['n_2'])
    [X, Y] = np.meshgrid(alen_linspace, alen_linspace)
    r_in = X + Y * 1j
    beta = (get_estimated_beta(r_in, x_hat2_r, bound) + get_estimated_beta(r_in, x_hat2_i, bound) * 1j)
    # r_in = r_in[1][2]
    # beta = (get_estimated_beta(r_in, x_hat2_r, bound) + get_estimated_beta(r_in, x_hat2_i, bound) * 1j)
    # beta_r = beta.real
    # beta_i = beta.imag

    beta_2, cov_rs, cov_is, info_rs, info_is = [], [], [], [], []
    for r_in in np.reshape(beta, (beta.shape[0] * beta.shape[1])):
        basis, info_cov_r, cov_r, info_cov_i, cov_i = get_basis_and_cov(r_in, factor_r, factor_i, Y_r, Y_i, x_hat2_r, x_hat2_i)
        beta_2.append(basis)
        cov_rs.append(cov_r)
        info_rs.append(info_cov_r)

    beta_2 = np.reshape( np.asarray(beta_2), beta.shape )
    diff = np.abs(beta - beta_2)
    # print("Big diff: %s" % str(np.sum(diff)))
    # print("Info cov r: %s" % str(info_cov_r))
    # print("Cov r: %s" % str(cov_r))
    return []

def get_basis_and_cov( r_in, factor_r, factor_i, Y_r, Y_i, x_hat2_r, x_hat2_i ):
    f_r_r = factor_r * r_in.real
    f_r_i = factor_i * r_in.imag
    mult_cos = np.cos(f_r_r) * np.cos(f_r_i)
    cos_vec = np.repeat(mult_cos, x_hat2_r.shape[0])

    vect_r = np.matmul(x_hat2_r, cos_vec)
    vect_i = np.matmul(x_hat2_i, cos_vec)

    info_cov_r = np.matmul(np.matmul(cos_vec, Y_r), np.reshape(cos_vec, (x_hat2_r.shape[0], 1)))
    cov_r = np.matmul(np.matmul(cos_vec, np.linalg.inv(Y_r)), np.reshape(cos_vec, (x_hat2_r.shape[0], 1)))

    info_cov_i = np.matmul(np.matmul(cos_vec, Y_i), np.reshape(cos_vec, (x_hat2_r.shape[0], 1)))
    cov_i = np.matmul(np.matmul(cos_vec, np.linalg.inv(Y_i)), np.reshape(cos_vec, (x_hat2_r.shape[0], 1)))

    return (vect_r + vect_i * 1j), info_cov_r, cov_r, info_cov_i, cov_i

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