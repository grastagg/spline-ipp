import numpy as np
import matplotlib.pyplot as plt

def point_wise_std_and_err(estimatee, estimate, cov, plot=False):
    abs_err = np.abs( estimatee - estimate ) # calculate absolute error
    diag = cov.diagonal()
    std = 3 * np.sqrt(diag)
    if plot:
        plt.plot(abs_err, label='Abs Err')
        plt.plot(std, label='STD')
        plt.plot(-std, label='-STD')
        plt.legend()
        plt.title("Absolute Error and Standard Deviation")
        plt.show()
        print("done")

def three_sigma_bound( estimatee, estimate, P_matrix ):
    abs_err_est = np.abs( estimatee - estimate )
    return abs_err_est, P_matrix


def NEES( estimatee, estimate, P_matrix, invert=True ):
    '''
    estimatee: np array of ground truth wind-field values
    estimate: np array of our estimators prediction of the wind-field at the want point locations
    P_matrix: matrix that describes
    '''
    if invert:
        inv_P = np.linalg.inv(P_matrix)
    else:
        inv_P = P_matrix
    r_diff = (estimatee.real - estimate.real)
    i_diff = (estimatee.imag - estimate.imag)
    r_nees = np.matmul(r_diff.transpose(), np.matmul(inv_P, r_diff))
    i_nees = np.matmul(i_diff.transpose(), np.matmul(inv_P, i_diff))
    # for i, row in enumerate(new_P):
    #     ...
    #     for j, col in enumerate(row):
    #         ...
    #     if i < 400 and j < 400:
    #         ...
    #     new_P[i][j] = inv_P[i][j]
    # ... elif i >= 400 and j >= 400:
    # ...
    # new_P[i][j] = inv_P[i - 400][j - 400]
    # ... else:
    # ...
    # pass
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