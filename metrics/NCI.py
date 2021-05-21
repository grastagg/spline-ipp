import numpy as np
from scipy.special import factorial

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

def calc_non_cred_index(x_true, x_est, P_est, type_, Sigma=None):
    x_dim = x_est.shape[0]
    M = x_est.shape[1]

    if x_true.shape[1] == 1:
        x_true = np.tile(x_true, (1, M)) # I think we have it working to here :)
    if len(P_est.shape) < 3:
        P_est = np.tile(x_true[..., None], (1, 1, M))
    if type_ is None:
        type_ = 2

    if type_ == 1:
        if Sigma is None:
            # Computer Sigma as a cov matrix
            Sigma = np.zeros((x_dim, x_dim))
            for cur_est in range(M):
                diff = x_true[:, cur_est] - x_est[:, cur_est]
                Sigma = Sigma + np.matmul(diff, diff)
            Sigma = Sigma / M


    elif type_ == 2:
        pass
    elif type_ == 3:
        pass
    else:
        raise Exception("NO TYPE SELECTED FOR CALC NON CRED INDEX METHOD")


def main():
    print("Top of Noncredibility Indices (from Matlab Version)")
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
    print("zMeas_1 shape: %s" % str(zMeas_1.shape))
    print("zMeas_2 shape: %s" % str(zMeas_2.shape))
    print("zMeas shape: %s" % str(zMeas.shape))

    [xEst, PEst] = twoPointDiffInit(T, zMeas, R)

    nci_1 = calc_non_cred_index(xTrue, xEst, PEst, 1)
    nci_2 = calc_non_cred_index(xTrue, xEst, PEst, 2)
    nci_3 = calc_non_cred_index(xTrue, xEst, PEst, 3)

    print("NCI_1: %s" % str(nci_1))
    print("NCI_2: %s" % str(nci_2))
    print("NCI_3: %s" % str(nci_3))























if __name__ == '__main__':
    main()