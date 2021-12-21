import math
import numpy as np
from utils import get_spaced_X_Y
from sklearn.metrics import mean_squared_error
from ode import get_estimated_beta, get_beta, real_imag_conditional


# def parametric_error( x_hat2_r, x_hat2_i, p ):
#     bound = p['boundary']
#     [X, Y] = get_spaced_X_Y(p)
#     r_in = X + Y * 1j
#     beta = get_beta(X + Y * 1j, bound, p).reshape(X.shape)
#     beta_2 = (get_estimated_beta(r_in, x_hat2_r, bound) + get_estimated_beta(r_in, x_hat2_i, bound) * 1j)
#     data = np.abs(beta - beta_2)
#     return np.sum(data)
#
# def non_parametric_error(gp_x, gp_y, p):
#     bound = p['boundary']
#     [X, Y] = get_spaced_X_Y(p)
#     beta = get_beta(X + Y * 1j, bound, p).reshape(X.shape)
#
#     # wind_est = agent.get_gp_x() + 1j * agent.get_gp_y()
#     wind_est = gp_x + 1j * gp_y
#     wind_est_2 = wind_est.reshape(X.shape)
#     data = np.abs(beta - wind_est_2)
#     non_param_err = np.sum(data)
#     return non_param_err
#
# def semi_parametric_error(est_X, est_Y, a_r_close, a_i_close, p, murphy_check=False):
#     bound = p['boundary']
#     [X, Y] = get_spaced_X_Y(p)
#     beta = get_beta(X + Y * 1j, bound, p).reshape(X.shape)
#
#     if murphy_check:
#         wind_est = est_X + 1j * est_Y
#         wind_est_2 = wind_est.reshape(X.shape)
#         data = np.abs(beta - wind_est_2)
#         semi_param_err = np.sum(data)
#         return semi_param_err
#     else:
#         wind_est = est_X + 1j * est_Y
#         wind_est_2 = wind_est.reshape(X.shape)
#         r_in = X + Y * 1j
#         f_param_2 = (get_estimated_beta(r_in, a_r_close, bound) + get_estimated_beta(r_in, a_i_close, bound) * 1j)
#         wind_param = wind_est_2 + f_param_2
#         data = np.abs(beta - wind_param)
#         return np.sum(data)

def parametric_error( x_hat2_r, x_hat2_i, p ):
    bound = p['boundary']
    [X, Y] = get_spaced_X_Y(p)
    r_in = X + Y * 1j
    beta = get_beta(X + Y * 1j, bound, p).reshape(X.shape)
    beta_2 = (get_estimated_beta(r_in, x_hat2_r, bound) + get_estimated_beta(r_in, x_hat2_i, bound) * 1j)
    diff = (beta - beta_2)
    summed = np.sum(np.sqrt( diff.real**2 + diff.imag**2 ))
    data = summed / (beta.shape[0] * beta.shape[1])
    return data

def non_param_err_3D(r_est, i_est, p):
    ''' Compute the MSE error for the non-parametric estimation, i.e. looking at self.estimates '''
    bound = p['boundary']
    test_points = p['want']

    ''' Beta is the value of the wind field at each test point '''
    beta = get_beta(test_points, bound, p)

    ''' Stack all estimates in a similar format to beta '''
    wind_est = np.stack([r_est, i_est]).T

    ''' Find the mse of our estimate and the ground truth using Sklearn metrics MSE '''
    mse_non_param_err = mean_squared_error(beta, wind_est)
    return mse_non_param_err

def non_parametric_error(gp_x, gp_y, p):
    bound = p['boundary']
    [X, Y] = get_spaced_X_Y(p)

    # added this section line for wind-field changes
    combined = []
    for x, y in zip(X.flatten(), Y.flatten()):
        combined.append(x)
        combined.append(y)
    ac = np.array(combined)
    nsd = p['num_spatial_dims']
    column_dims = np.stack([ac[i * nsd: ((i * nsd) + nsd)] for i in range(int(ac.shape[0] / nsd))])
    beta = get_beta(column_dims, bound, p)
    # beta comes out as np.array that is num_points x spatial_dims e.g. 400 x 2
    # beta = get_beta(X + Y * 1j, bound, p).reshape(X.shape)
    # added this section line for wind-field changes

    wind_est = np.concatenate((gp_x.reshape(-1,1), gp_y.reshape(-1,1)), axis=1) #gp_x + 1j * gp_y
    # wind_est is put into the same shape as beta

    diff = (beta - wind_est)
    summed = np.sum(np.sqrt( diff.real**2 + diff.imag**2 ))
    non_param_err = summed / beta.shape[0]
    # non_param_err = summed / (beta.shape[0] * beta.shape[1])

    return non_param_err

def semi_parametric_error(est_X, est_Y, a_r_close, a_i_close, p, murphy_check=False):
    bound = p['boundary']
    [X, Y] = get_spaced_X_Y(p)
    beta = get_beta(X + Y * 1j, bound, p).reshape(X.shape)

    if murphy_check:
        wind_est = est_X + 1j * est_Y
        wind_est_2 = wind_est.reshape(X.shape)
        diff = (beta - wind_est_2)
        summed = np.sum(np.sqrt(diff.real ** 2 + diff.imag ** 2))
        semi_param_err = summed / (beta.shape[0] * beta.shape[1])
        return semi_param_err
    else:
        wind_est = est_X + 1j * est_Y
        wind_est_2 = wind_est.reshape(X.shape)
        r_in = X + Y * 1j
        f_param_2 = (get_estimated_beta(r_in, a_r_close, bound) + get_estimated_beta(r_in, a_i_close, bound) * 1j)
        wind_param = wind_est_2 + f_param_2
        diff = (beta - wind_param)
        summed = np.sum(np.sqrt(diff.real ** 2 + diff.imag ** 2))
        non_param_err = summed / (beta.shape[0] * beta.shape[1])
        return non_param_err

def parametric_covariance( x_hat2_r, x_hat2_i, Y_r, Y_i, p ):
    bound = p['boundary']
    factor_r = math.pi / bound.real
    factor_i = math.pi / bound.imag
    [X, Y] = get_spaced_X_Y(p)
    r_in = X + Y * 1j

    beta_2, cov_rs, cov_is = [], [], []
    for r_in in np.reshape(r_in, (X.shape[0] * X.shape[1])):
        cos_vec = get_cos_vector(r_in, factor_r, factor_i, x_hat2_r.shape[0])  # the last is the shape that represents num of basis vectors
        basis, cov_r, cov_i = get_basis_and_cov(cos_vec, Y_r, Y_i, x_hat2_r, x_hat2_i)
        beta_2.append(basis)
        cov_rs.append(cov_r)
        cov_is.append(cov_i)

    beta_2 = np.reshape( np.asarray(beta_2), X.shape )
    return np.asarray(cov_rs).reshape(beta_2.shape), np.asarray(cov_is).reshape(beta_2.shape)

def get_basis_and_cov( cos_vec, Y_r, Y_i, x_hat2_r, x_hat2_i ):
    vect_r = np.matmul(x_hat2_r, cos_vec)
    vect_i = np.matmul(x_hat2_i, cos_vec)

    # info_cov_r = np.matmul(np.matmul(cos_vec, Y_r), np.reshape(cos_vec, (x_hat2_r.shape[0], 1)))
    cov_r = np.matmul(np.matmul(cos_vec, np.linalg.inv(Y_r)), np.reshape(cos_vec, (x_hat2_r.shape[0], 1)))

    # info_cov_i = np.matmul(np.matmul(cos_vec, Y_i), np.reshape(cos_vec, (x_hat2_r.shape[0], 1)))
    cov_i = np.matmul(np.matmul(cos_vec, np.linalg.inv(Y_i)), np.reshape(cos_vec, (x_hat2_r.shape[0], 1)))

    return (vect_r + vect_i * 1j), cov_r, cov_i #info_cov_r, cov_r, info_cov_i, cov_i

def get_cos_vector( r_in, factor_r, factor_i, nb ):
    # these take on differing values, we basically have to hit an
    # ordered combination of the ways that i and r can interact,
    # we count the reals first and then count the imags, the ordering
    # does matter, we only use the number of combinations for the
    # number of basis vectors we are allowed to use, we just stop counting
    # once we hit that number of basis vectors, here is an example of the
    # i & r count ordering for 5 basis vectors (it must be these exact values
    # (0, 0) (0, 1), (1, 1), (1, 0), (0, 2)
    # bigger one
    # (0,0) (0,1), (1,1), (1,0), (0,2), (1,2), (2,2), (2,0), (2,1), (0,3), (1,3), (2,3), (3,3), (3,0), (3,1), (3,2)
    # Imags 0, 0, 1, 1, 0, 1, 2, 2, 2, 0, 1, 2, 3, 3, 3, 3
    # Reals 0, 1, 1, 0, 2, 2, 2, 0, 1, 3, 3, 3, 3, 0, 1, 2
    max_, r_count, i_count, total = 0, 0, 0, 0
    counting_i = False
    cos_vec = []
    while total < nb:
        cos_vec.append(np.cos(factor_i * i_count * r_in.imag) * np.cos(factor_r * r_count * r_in.real))
        total = total + 1
        max_, i_count, r_count, counting_i = real_imag_conditional(max_, i_count, r_count, counting_i)

    return np.asarray(cos_vec)