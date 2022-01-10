import torch
import numpy as np
import matplotlib.pyplot as plt
import scipy.stats as stats
import math

def multivariate_bhattacharyya_gaussian_distance(mean1, mean2, cov1, cov2):
    '''
        Using https://en.wikipedia.org/wiki/Bhattacharyya_distance we find D_B
        If dist 1 and dist 2 are the same then D_B will be 0
        0 <= D_B <= inf
    '''
    mean_diff = mean1 - mean2
    Sigma = (cov1 + cov2) / 2
    det_denom = np.sqrt( np.linalg.det(cov1) * np.linalg.det(cov2) )
    # IMPORTANT: I added the np.mean below to account for our 3d setup, ask if this is smart
    D_B = (1/8) * np.mean(mean_diff.T @ np.linalg.inv(Sigma) @ mean_diff) + (1/2) * np.log( np.linalg.det(Sigma) / det_denom )
    return D_B

def bhattacharyya_gaussian_distance(mean1, mean2, cov1, cov2) -> int:   # IMPORTANT: LOOK into SLOGDET with neg sign *************************************************************
    """
    Taken from https://www.kaggle.com/debanga/statistical-distances July 2021
    Estimate Bhattacharyya Distance (between Gaussian Distributions)

    Args:
        mean1 and cov1: a sample gaussian distribution 1
        mean2 and cov2: a sample gaussian distribution 2

    Returns:
        Bhattacharyya distance, lower means the distributions are very similar
    """

    # bivariate_normal_plot(mean1, cov1)

    p1 = torch.distributions.Normal(torch.FloatTensor(mean1), torch.FloatTensor(cov1))
    p2 = torch.distributions.Normal(torch.FloatTensor(mean2), torch.FloatTensor(cov2))
    out = torch.distributions.kl_divergence(p1, p2).mean()
    # out2 = torch.distributions.kl_divergence(p2, p1).mean()

    cov = (1 / 2) * (cov1 + cov2)

    T1 = (1 / 8) * ( np.sqrt((mean1 - mean2) @ np.linalg.inv(cov) @ (mean1 - mean2).T) ) #[0][0] )
    T2 = (1 / 2) * np.log( np.linalg.slogdet(cov)[1] / np.sqrt(np.linalg.slogdet(cov1)[1] * np.linalg.slogdet(cov2)[1]) )

    return T1 + T2


def bivariate_normal_plot( mu, Sigma ):
    """Return the multivariate Gaussian distribution on array pos.

        pos is an array constructed by packing the meshed arrays of variables
        x_1, x_2, x_3, ..., x_k into its _last_ dimension.

        """
    from matplotlib import cm
    # Our 2-dimensional distribution will be over variables X and Y
    N = 100
    X = np.linspace(0, 50, N)
    Y = np.linspace(0, 50, N)
    X, Y = np.meshgrid(X, Y)

    # Mean vector and covariance matrix
    # mu = np.array([0., 1.])
    # Sigma = np.array([[1., -0.5], [-0.5, 1.5]])

    # Pack X and Y into a single 3-dimensional array
    pos = np.empty(X.shape + (2,))
    pos[:, :, 0] = X
    pos[:, :, 1] = Y

    n = mu.shape[0]
    Sigma_det = np.linalg.slogdet(Sigma)[1] * -1
    Sigma_inv = np.linalg.inv(Sigma)
    N = np.sqrt((2 * np.pi) ** n * Sigma_det)
    # This einsum call calculates (x-mu)T.Sigma-1.(x-mu) in a vectorized
    # way across all the input variables.
    fac = np.einsum('...k,kl,...l->...', pos - mu, Sigma_inv, pos - mu)

    Z = np.exp(-fac / 2) / N

    # Create a surface plot and projected filled contour plot under it.
    fig = plt.figure()
    ax = fig.gca(projection='3d')
    ax.plot_surface(X, Y, Z, rstride=3, cstride=3, linewidth=1, antialiased=True, cmap=cm.viridis)

    cset = ax.contourf(X, Y, Z, zdir='z', offset=-0.15, cmap=cm.viridis)

    # Adjust the limits, ticks and view angle
    ax.set_zlim(-0.15, 0.2)
    ax.set_zticks(np.linspace(0, 0.2, 5))
    ax.view_init(27, -21)

    plt.show()