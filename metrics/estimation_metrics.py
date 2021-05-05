import numpy as np


def NEES( estimatee, estimate, P_matrix ):
    '''
    estimatee: np array of ground truth wind-field values
    estimate: np array of our estimators prediction of the wind-field at the want point locations
    P_matrix: matrix that describes
    '''
    # diags = P_matrix.diagonal()
    # diags = diags.reshape(estimatee.shape)
    inv_P = np.linalg.inv(P_matrix)
    r_diff = (estimatee.real - estimate.real)
    i_diff = (estimatee.imag - estimate.imag)
    r_nees = np.matmul(r_diff.transpose(), np.matmul(inv_P, r_diff))
    i_nees = np.matmul(i_diff.transpose(), np.matmul(inv_P, i_diff))
    # dist = ((estimatee.real - estimate.real) ** 2 + (estimatee.imag - estimate.imag) ** 2) ** (1 / 2)  # get dist between complex numbers
    # nees = np.matmul(dist.transpose(), np.matmul(inv_P, dist))
    # diff = (estimatee - estimate)
    # nees = np.matmul( diff.transpose(), np.matmul(inv_P, diff) )
    return r_nees, i_nees

def ANEES( r_nees, i_nees, M, n):
    '''
    nees_list: List of nees values computed for each run in M
    M: integer that represents the total number of Monte Carlo runs performed
    n: Number of dimensions for estimatee, this is 2 dimensions for our wind-field case because complex numbers are 2D
    returns: ANEES metric, float
    '''
    assert len(r_nees) == M
    r_val = sum(r_nees) / (M * n)
    i_val = sum(i_nees) / (M * n)
    return r_val, i_val
    # stacked = np.stack(nees_list)
    # summed = np.sum(stacked, axis=0)
    # all_sum = np.sum(summed)
    # anees_mat = summed / (n * M)
    # anees_val = all_sum / (n * M)
    # return anees_val, anees_mat