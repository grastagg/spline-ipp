import numpy as np
from scipy.special import factorial, psi

def FPolyKal(T, xDim, order):
    '''
    Get the state transition matrix for al inear dynamic model of the given polynomial order
    (number of derivaties of position included) and number of dimensions (generally 3 for 3D motion).
    order=1 means constant velocity; order=2 means constant acceleration, etc. The state is ordered in
    terms of position, vecocity, acceleration, etc. This transition matrix is used with discretized
    continuous-time models as well as with direct discrete-time models.

    T:          The time-duration of the propagation interval
    xDim:       The dimensionality of the target state. xDim is ((order+1)(numDim)X1 dimensional, where numDim is the
                number of position dimensions of space (2D or 3D)
    order:      The order >=0 of the filter. If order=1, then it is constant velocity, 2 means constant acceleration,
                3 means constant jerk, etc.
    return F:   The state transition matrix under a linear dynamic model of the
                given order with motion in numDim dimensions where the state is
                stacked [position;velocity;acceleration;etc] where the number
                of derivatives of position depends on the order given. Order=0
                means just position.
    '''
    if not(np.isscalar(xDim)) and isinstance(xDim, (np.ndarray, np.generic) ):
        xDim = xDim.shape[0]
    numDim = int(xDim / (order+1)) # numdim is 2, order is 1, xDim is 4

    # First, create the matrix for 1D motion
    numEl = order + 1
    F1 = np.zeros((numEl, numEl))

    degList = np.asarray( [0, order] ).transpose()
    F1[:1, ] = np.divide( (T**degList), (factorial(degList)) )

    for curRow in range(1,numEl):
        F1[curRow, curRow : numEl] = F1[0, 0:(numEl-curRow)]

    F = np.kron(F1, np.eye(numDim))
    return F

def twoPointDiffInit(T, zMeas, R, q=0):
    '''
    State vector and covariance matrix initialization using a
    two-point differencing method. This assumes that a linear
    dynamic model (change in position equals velocity times
    time plus noise) is used and the target state consists
    of only position and velocity components in 2D or 3D.
    Optionally, process noise can be taken into account.
    '''
    zDim = zMeas.shape[0]
    if len(R.shape) < 3:
        R = np.tile(R[..., None], (1,1,2))#np.dstack((R, ) * 2)#np.tile(R[..., None], (1,1,2))
    N = zMeas.shape[-1]
    if len(R.shape) < 4:
        R = np.tile(R[..., None], (1,1,1,N))#np.dstack((R, ) * N)#np.tile(R, (1, 1, 1, N)).reshape(2,2,2,N)

    xDim = 2 * zDim
    x = np.zeros((xDim, N))
    P = np.zeros((xDim, xDim, N))

    posIdx_ = np.asarray( [0, zDim - 1] )
    velIdx_ = np.asarray( [zDim, 2*zDim-1] )
    posIdx = np.asarray([0, zDim])
    velIdx = np.asarray([zDim, 2 * zDim])

    for idx in range(N):
        x[posIdx_, idx] = zMeas[:,1,idx]
        x[velIdx_, idx] = (zMeas[:,1,idx] - zMeas[:,0,idx]) / T

        P[posIdx[0]:posIdx[1], posIdx[0]:posIdx[1], idx] = R[:, :, 1, idx]
        P[posIdx[0]:posIdx[1], velIdx[0]:velIdx[1], idx] = R[:, :, 1, idx] / T
        P[velIdx[0]:velIdx[1], posIdx[0]:posIdx[1], idx] = R[:, :, 1, idx] / T
        P[velIdx[0]:velIdx[1], velIdx[0]:velIdx[1], idx] = np.sum(R[:, :, :, idx], axis=2) / (T ** 2)

        # bias goes here but we ignore
    return x, P

def inv_Sym_Quad_Form(x_, M, mat_type=0):
    '''
    Compute the quadratic form x'*inv(R)*x in a manner that
    should be more numerically stable than directly evaluating
    the matrix inverse, where R is a symmetric, positive
    definite matrix. The parameter M can either be the matrix
    R directly (R=M) (the default), or the lower-triangular
    square root of R (R=M*M'). The distance  can be computed
    for a single matrix and multiple vectors x. If x consists
    of vector differences and R is a covariance matrix, then
    this can be viewed as a numerically robust method of
    computing Mahalanobis distances.
    Inputs:
        x_: An m x N matrix of N vectors whose quadratic forms with the inverse of R are desired
        M: the mxm real, symmetric positive definie matrix R, or the sqrt of R, specific by mat_type
        mat_type: optional param specifies the type of matrix M is,
                    possible values are 0 (M is the matrix R in the form x'*inv(R)*x
                    or 1 where M is the lower-triangular sqrt of the matrix R
    Output:
        dist A 1xN vector of the  values of x*inv(R)*x for every vector in the matrix x
    '''
    if mat_type == 0:
        C = np.linalg.cholesky(M)
    else:
        C = M
    y = np.linalg.solve(C, x_)
    dist = np.sum( y * y )
    return dist

def poly_gamma( k, z ):
    '''
    Evaluate the polygamma function. This function is the same as
    the psi function except it will work with negative values of z.
    The polygamma function is the value of the kth derivative of
    the derivative of gamma(z) divided by gamma(z). That is, it is
    the kth derivative of the digamma function.
    '''
    if k is None:
        k = 0
    if isinstance(z, float):
        num_vals = 1
        val = np.zeros(1)
    else:
        num_vals = len(z)
        val = np.zeros(z.shape)

    for cur_val in range(num_vals):
        x = z[cur_val]
        if x > 0:
            val[cur_val] = psi(k,x)
        else:
            x = 1 - x
            raise Exception("Problem where cot_deriv_val should be called...")
            #val[cur_val] = (-1)**k * ( psi(k,x) + np.pi**(k+1) * cot_deriv_val(np.pi * x, k) )
    return val


def calc_non_cred_index(x_true, x_est, P_est, type_, Sigma=None):
    x_dim = x_est.shape[0]
    M = x_est.shape[1]

    if x_true.shape[1] == 1:
        x_true = np.tile(x_true, (1, M))
    if len(P_est.shape) > 2 and P_est.shape[2] == 1:
        P_est = np.tile(x_true, (1, 1, M))
    if type_ is None:
        type_ = 2

    NCI = 0
    if type_ == 1:
        if Sigma is None:
            # Computer Sigma as a cov matrix
            Sigma = np.zeros((x_dim, x_dim))
            for cur_est in range(M):
                diff = x_true[:, cur_est] - x_est[:, cur_est]
                Sigma = Sigma + np.matmul(diff.reshape(diff.shape[0], 1), diff.transpose().reshape(1,diff.shape[0]))
            Sigma = Sigma / M

        if len(Sigma.shape) < 3 or Sigma.shape[2] == 1:
            Sigma = np.tile(Sigma[..., None], (1,1,M))

        for cur_est in range(M):
            diff = x_true[:, cur_est] - x_est[:, cur_est]
            NCI = NCI + np.log10(inv_Sym_Quad_Form(diff, P_est[:, :, cur_est])) - np.log10(inv_Sym_Quad_Form(diff, Sigma[:, :, cur_est]))
        NCI = (10 / M) * NCI

    elif type_ == 2:
        for cur_est in range(M):
            diff = x_true[:, cur_est] - x_est[:, cur_est]
            NCI = NCI + np.log10(inv_Sym_Quad_Form(diff, P_est[:, :, cur_est]))
        NCI = (10 / M) * NCI
        NCI = NCI - (10 / np.log(10)) * (np.log(2) + psi(x_dim / 2))  # poly_gamma(None, x_dim / 2))

    elif type_ == 3:
        for cur_est in range(M):
            diff = x_true[:, cur_est] - x_est[:, cur_est]
            NCI = NCI + np.log10( np.sum( np.linalg.solve(np.linalg.cholesky(P_est[:, :, cur_est]), diff) )**2 )
        NCI = (10 / M) * NCI

        gamma_val = -(psi(1))  # poly_gamma(None, 1))
        NCI = NCI - (10 / np.log(10)) * (np.log(x_dim/2) - gamma_val)

    else:
        raise Exception("NO TYPE SELECTED FOR CALC NON CRED INDEX METHOD")

    return NCI


def print_NCI_results( nci, title_ ):
    for i in range(len(nci)):
        if nci[i] is None:
            continue
        print_str = title_ + " NCI " + str(i+1) + ": " + str(nci[i])
        print(print_str)

def run_NCI_tests(truth, est, cov, type_list):
    nci = []
    for i in range(len(type_list)):
        nci.append( calc_non_cred_index(truth, est, cov, type_list[i]) )
    return nci

def prep_for_NCI(est_r, est_i, cov):
    t_r_est = np.stack(est_r).transpose()
    t_i_est = np.stack(est_i).transpose()
    t_gpr_P = np.stack(cov).transpose()
    return t_r_est, t_i_est, t_gpr_P



def main():
    print("Top of Noncredibility Indices (from Matlab Version)")
    # # # Example 2: This shows a credible estimator # # #
    xTrue = np.asarray( [100, 1000, 20, 40] ).reshape(4, 1)
    zTrue = xTrue[:2]
    R = np.asarray( [[14, 6], [6, 14]] )
    SR = np.linalg.cholesky(R)
    T = 1
    F = FPolyKal(T, 4, 1)
    numRuns=10000

    # zMeas
    right_mat = np.matmul( SR, np.random.randn(2, numRuns) )
    left_mat = zTrue
    zMeas_1 = left_mat + right_mat
    zMeas_1 = zMeas_1.reshape((2, 1, numRuns))

    xTrue = np.matmul( F, xTrue )
    zTrue = xTrue[:2]

    right_mat_2 = np.matmul(SR, np.random.randn(2, numRuns))
    left_mat_2 = zTrue
    zMeas_2 = left_mat_2 + right_mat_2
    zMeas_2 = zMeas_2.reshape((2, 1, numRuns))

    zMeas = np.concatenate((zMeas_1, zMeas_2), axis=1)
    # print("zMeas_1 shape: %s" % str(zMeas_1.shape))
    # print("zMeas_2 shape: %s" % str(zMeas_2.shape))
    # print("zMeas shape: %s" % str(zMeas.shape))

    [xEst, PEst] = twoPointDiffInit(T, zMeas, R)

    nci_1 = calc_non_cred_index(xTrue, xEst, PEst, 1) # xTrue.shape = 4x1 and xEst.shape = 4xM and PEst.shape = 4x4xM
    nci_2 = calc_non_cred_index(xTrue, xEst, PEst, 2)
    nci_3 = calc_non_cred_index(xTrue, xEst, PEst, 3)
    nci_std = 3 / np.sqrt(xEst.shape[1])

    print("NCI_1: %s" % str(nci_1))
    print("NCI_2: %s" % str(nci_2))
    print("NCI_3: %s" % str(nci_3))
    print("NCI STD: %s" % str(nci_std))






















if __name__ == '__main__':
    main()