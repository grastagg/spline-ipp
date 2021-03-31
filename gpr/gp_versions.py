import time
import csaps
import bezier
import random
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
import matplotlib.transforms as transforms
from gpr.gp_regression_utils import plot_gp
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel as C
from cov_intersection.covariance_intersection import CovarianceIntersection
from cov_intersection.improved_fast_ci import ImprovedCovarianceIntersection
from cov_intersection.inverse_covariance_intersection import InverseCovarianceIntersection

def confidence_ellipse(x, y, ax, cov="None", n_std=3.0, facecolor='none', **kwargs):
    """
    Create a plot of the covariance confidence ellipse of *x* and *y*.

    Parameters
    ----------
    x, y : array-like, shape (n, )
        Input data.

    ax : matplotlib.axes.Axes
        The axes object to draw the ellipse into.

    n_std : float
        The number of standard deviations to determine the ellipse's radiuses.

    **kwargs
        Forwarded to `~matplotlib.patches.Ellipse`

    Returns
    -------
    matplotlib.patches.Ellipse
    """
    if x.size != y.size:
        raise ValueError("x and y must be the same size")

    if 'str' in str(type(cov)):
        cov = np.cov(x, y)
    else:
        cov = cov
    pearson = cov[0, 1]/np.sqrt(cov[0, 0] * cov[1, 1])
    # Using a special case to obtain the eigenvalues of this
    # two-dimensionl dataset.
    ell_radius_x = np.sqrt(1 + pearson)
    ell_radius_y = np.sqrt(1 - pearson)
    ellipse = Ellipse((0, 0), width=ell_radius_x * 2, height=ell_radius_y * 2,
                      facecolor=facecolor, **kwargs)

    # Calculating the stdandard deviation of x from
    # the squareroot of the variance and multiplying
    # with the given number of standard deviations.
    scale_x = np.sqrt(cov[0, 0]) * n_std
    mean_x = np.mean(x)

    # calculating the stdandard deviation of y ...
    scale_y = np.sqrt(cov[1, 1]) * n_std
    mean_y = np.mean(y)

    transf = transforms.Affine2D() \
        .rotate_deg(45) \
        .scale(scale_x, scale_y) \
        .translate(mean_x, mean_y)

    ellipse.set_transform(transf + ax.transData)
    return ax.add_patch(ellipse)



def f(x, fun_type):
    """The function to predict."""
    if fun_type == 'x_sin':
        return x * np.sin(x)
    elif fun_type == 'sin':
        return np.sin(x)
    else:
        return x * np.sin(x)

def get_data( fun_type ):
    X = np.atleast_2d([1., 3., 5., 6., 7., 8.]).T
    y = f(X, fun_type).ravel()
    x = np.atleast_2d(np.linspace(0, 10, 1000)).T
    return X, y, x

def universal_data( float_interval, list_ ):
    X_new = np.arange(-5, 5, float_interval).reshape(-1, 1)
    X_train = np.array(list_).reshape(-1, 1)
    Y_train = np.sin(X_train).squeeze()
    return X_new, X_train, Y_train

def get_kernel():
    return C(1.0, (1e-3, 1e3)) * RBF(10, (1e-2, 1e2))

def get_scipy_gp(kernel):
    return GaussianProcessRegressor(kernel=kernel, n_restarts_optimizer=9)

def fit_prediction( X, y, x, gp_regressor, gp_type ):
    if gp_type == 'scipy':
        gp_regressor.fit(X, y)
        y_pred, sigma = gp_regressor.predict(x, return_std=True)
        return y_pred, sigma
    else:
        return 0, 0

def plot_it( X, y, x, y_pred, sigma, fun_one ):
    plt.figure()
    plt.plot(x, f(x, fun_one), 'r:', label=r'$f(x) = x\,\sin(x)$')
    plt.plot(X, y, 'r.', markersize=10, label='Observations')
    plt.plot(x, y_pred, 'b-', label='Prediction')
    plt.fill(np.concatenate([x, x[::-1]]),
             np.concatenate([y_pred - 1.9600 * sigma,
                            (y_pred + 1.9600 * sigma)[::-1]]),
             alpha=.5, fc='b', ec='None', label='95% confidence interval')
    plt.xlabel('$x$')
    plt.ylabel('$f(x)$')
    plt.ylim(-10, 20)
    plt.legend(loc='upper left')

    plt.show()

def generate_noisy_points(n=10, noise_variance=1e-6):
    np.random.seed(777)
    X = np.random.uniform(-3., 3., (n, 1))
    y = np.sin(X) + np.random.randn(n, 1) * noise_variance**0.5
    return X, y

def kernel_(x, y, l2):
    sqdist = np.sum(x**2,1).reshape(-1,1) + \
             np.sum(y**2,1) - 2*np.dot(x, y.T)
    return np.exp(-.5 * (1/l2) * sqdist)


def k_kernel(X1, X2, l=1.0, sigma_f=1.0):
    """
    Isotropic squared exponential kernel.

    Args:
        X1: Array of m points (m x d).
        X2: Array of n points (n x d).

    Returns:
        (m x n) matrix.
    """
    sqdist = np.sum(X1 ** 2, 1).reshape(-1, 1) + np.sum(X2 ** 2, 1) - 2 * np.dot(X1, X2.T)
    return sigma_f ** 2 * np.exp(-0.5 / l ** 2 * sqdist)


def posterior(X_s, X_train, Y_train, sigma_y, l=1.0, sigma_f=1.0):
    """
    Computes the suffifient statistics of the posterior distribution
    from m training data X_train and Y_train and n new inputs X_s.

    Args:
        X_s: New input locations (n x d).
        X_train: Training locations (m x d).
        Y_train: Training targets (m x 1).
        l: Kernel length parameter.
        sigma_f: Kernel vertical variation parameter.
        sigma_y: Noise parameter.

    Returns:
        Posterior mean vector (n x d) and covariance matrix (n x n).
    """
    K = k_kernel(X_train, X_train, l, sigma_f) + sigma_y ** 2 * np.eye(len(X_train))
    K_s = k_kernel(X_train, X_s, l, sigma_f)
    K_ss = k_kernel(X_s, X_s, l, sigma_f) + 1e-8 * np.eye(len(X_s))
    K_inv = np.linalg.inv(K)

    # Equation (7)
    mu_s = K_s.T.dot(K_inv).dot(Y_train)

    # Equation (8)
    cov_s = K_ss - K_s.T.dot(K_inv).dot(K_s)

    return mu_s, cov_s

def sample_prior( X, n_samples ):
    # Mean and covariance of the prior
    mu = np.zeros(X.shape)
    cov = k_kernel(X, X)
    # Draw n samples from the prior
    samples = np.random.multivariate_normal(mu.ravel(), cov, n_samples)
    # Plot GP mean, confidence interval and samples
    plot_gp(mu, cov, X, samples=samples)

def gp_calc( X, X_train, Y_train, n_samples, noise, title, plot_plots ):
    # Compute mean and covariance of the posterior distribution
    mu_s, cov_s = posterior(X, X_train, Y_train, noise)

    samples = np.random.multivariate_normal(mu_s.ravel(), cov_s, n_samples)
    if plot_plots:
        plot_gp(mu_s, cov_s, X, X_train=X_train, Y_train=Y_train, samples=samples, title_=title)
    return mu_s, cov_s

def versions_main(plot_plots):
    # START of CODE
    np.random.seed(1)
    n_samples = 2
    # fun_one = 'x_sin'
    fun_one = 'sin'
    add_noise = False
    if add_noise:
        noise = 0.4
    else:
        noise = 1e-8

    float_interval = 0.9 # 0.2

    all_mus, all_covs = [], []

    # X_train, Y_train, X_new = get_data( fun_one )
    # Finite number of points
    X_new, X_train, Y_train = universal_data( float_interval, [-4, -3, -2, -1] )

    # if plot_plots:
    #     plt.plot(X_train, Y_train, 'x')
    #     plt.show()

    ### SCIPY VERSION
    kernel = get_kernel()
    gp = get_scipy_gp(kernel)
    y_pred, sigma = fit_prediction( X_train, Y_train, X_new, gp, 'scipy' )
    # if plot_plots:
    #     plot_it( X_train, Y_train, X_new, y_pred, sigma, fun_one )

    ### SCRATCH VERSION
    # sample_prior( X_new, n_samples )

    X_train = np.array([-4, -3, -2, -1]).reshape(-1, 1)
    Y_train = np.sin(X_train).squeeze()
    plot_plots = False
    mu_left, cov_left = gp_calc(X_new, X_train, Y_train, n_samples, noise, "Left", plot_plots)

    X_train = np.array([1, 2, 3, 4]).reshape(-1, 1)
    Y_train = np.sin(X_train).squeeze()
    mu_right, cov_right = gp_calc(X_new, X_train, Y_train, n_samples, noise, "Right", plot_plots)

    X_train = np.array([-3, -2, -1, 1, 2, 3]).reshape(-1, 1)
    Y_train = np.sin(X_train).squeeze()
    mu_mid, cov_mid = gp_calc(X_new, X_train, Y_train, n_samples, noise, "Middle", plot_plots)

    X_train = np.array([-4, -3, -2, -1, 1, 2, 3, 4]).reshape(-1, 1)
    Y_train = np.sin(X_train).squeeze()
    mu_all, cov_all = gp_calc(X_new, X_train, Y_train, n_samples, noise, "All", plot_plots)
    plot_plots = True
    times = []

    cov_int = CovarianceIntersection()
    start = time.time()
    mu_fused, cov_fused = cov_int.fuse( mu_left, cov_left, mu_right, cov_right )
    times.append((cov_int.algorithm_name, time.time() - start))
    mu_fused_2, cov_fused_2 = cov_int.fuse( mu_fused, cov_fused, mu_mid, cov_mid )
    mu_double, cov_double = cov_int.fuse( mu_all, cov_all, mu_all, cov_all )

    inv_cov_int = InverseCovarianceIntersection()
    start = time.time()
    mu_inv_fused, cov_inv_fused = inv_cov_int.fuse(mu_left, cov_left, mu_right, cov_right)
    times.append((inv_cov_int.algorithm_name, time.time() - start))

    fast_ci = ImprovedCovarianceIntersection()
    start = time.time()
    fast_mu_fused, fast_cov_fused = fast_ci.fuse( [mu_left, mu_right], [cov_left, cov_right] )
    times.append((fast_ci.algorithm_name, time.time() - start))
    start = time.time()
    three_fast_mu_fused, three_fast_cov_fused = fast_ci.fuse( [mu_left, mu_right, mu_mid], [cov_left, cov_right, cov_mid] )
    times.append((fast_ci.algorithm_name, time.time() - start))
    for i in range(len(times)):
        print("Time for algorithm: %s" % str(times[i]))

    if plot_plots:
        # samples = np.random.multivariate_normal(mu_fused.ravel(), cov_fused, n_samples)
        # plot_gp(mu_fused, cov_fused, X_new, samples=samples, title_="Fused GP")
        samples = np.random.multivariate_normal(fast_mu_fused.ravel(), fast_cov_fused, n_samples)
        plot_gp(fast_mu_fused, fast_cov_fused, X_new, samples=samples, title_="Fast Fused GP")
        # samples = np.random.multivariate_normal(three_fast_mu_fused.ravel(), three_fast_cov_fused, n_samples)
        # plot_gp(three_fast_mu_fused, three_fast_cov_fused, X_new, samples=samples, title_="Three Fast Fused GP")
        # samples = np.random.multivariate_normal(mu_double.ravel(), cov_double, n_samples)
        # plot_gp(mu_double, cov_double, X_new, samples=samples, title_="Double Fused All GP Model")
        # samples = np.random.multivariate_normal(mu_inv_fused.ravel(), cov_inv_fused, n_samples)
        # plot_gp(mu_inv_fused, cov_inv_fused, X_new, samples=samples, title_="Inverse Fused GP")
        # samples = np.random.multivariate_normal(mu_fused_2.ravel(), cov_fused_2, n_samples)
        # plot_gp(mu_fused_2, cov_fused_2, X_new, samples=samples, title_="Fused GP 2")

    Y_new = np.sin(X_new).squeeze()
    mse_all = np.mean( ( Y_new - mu_all )**2 )
    mse_left = np.mean( ( Y_new - mu_left )**2)
    mse_right = np.mean( ( Y_new - mu_right )**2)
    mse_mid = np.mean( ( Y_new - mu_mid )**2)
    mse_fused = np.mean((Y_new - mu_fused)**2)
    mse_inv_fused = np.mean((Y_new - mu_inv_fused)** 2)
    mse_fused_2 = np.mean((Y_new - mu_fused_2)**2)
    mse_fast_fused = np.mean((Y_new - fast_mu_fused)**2 )
    mse_three_fast_fused = np.mean((Y_new - three_fast_mu_fused)**2 )
    mse_double = np.mean((Y_new - mu_double)**2 )
    print("Mse all: %s" % str(mse_all))
    print("Mse left: %s" % str(mse_left))
    print("Mse right: %s" % str(mse_right))
    print("Mse mid: %s" % str(mse_mid))
    print("Mse fused: %s" % str(mse_fused))
    print("Mse inverse fused: %s" % str(mse_inv_fused))
    print("Mse fused 2: %s" % str(mse_fused_2))
    print("Fast Mse fused: %s" % str(mse_fast_fused))
    print("Three Fast Mse fused: %s" % str(mse_three_fast_fused))
    print("Double Mse fused: %s" % str(mse_double))

    # if plot_plots:
    #     plt.plot( np.sin(X_new), label='Truth')
    #     # plt.plot(mu_all, label='mu_all')
    #     # plt.plot(mu_left, label='mu_left')
    #     # plt.plot(mu_right, label='mu_right')
    #     # plt.plot(mu_mid, label='mu_mid')
    #     # plt.plot(mu_fused, label='mu_fused')
    #     # plt.plot(mu_inv_fused, label='mu_inv_fused')
    #     # plt.plot(mu_fused_2, label='mu_fused_2')
    #     plt.plot(fast_mu_fused, label='fast_mu_fused')
    #     # plt.plot(three_fast_mu_fused, label='three_fast_mu_fused')
    #     # plt.plot(mu_double, label='mu_double')
    #     plt.legend()
    #     plt.show()

    ######################## Portion where we add a new measurement
    print("\nAdding another measurement and recalculating GP")
    X_train = np.array([-4, -3, -2, -1, 1, 2, 3, 4, 4.5]).reshape(-1, 1)
    Y_train = np.sin(X_train).squeeze()

    plot_plots = False
    mu_all_appended, cov_all_appended = gp_calc(X_new, X_train, Y_train, n_samples, noise, "Appended All", plot_plots)

    X_train = np.array([-3, -2, -1, 1, 2, 3, 4, 4.5]).reshape(-1, 1)
    Y_train = np.sin(X_train).squeeze()

    mu_appended, cov_appended = gp_calc(X_new, X_train, Y_train, n_samples, noise, "Streamed Measurement", plot_plots)
    fast_mu_appended, fast_cov_appended = fast_ci.fuse([fast_mu_fused, mu_appended], [fast_cov_fused, cov_appended])
    plot_plots = True

    mse_all_appended = np.mean((Y_new - mu_all_appended)**2)
    mse_appended = np.mean((Y_new - fast_mu_appended)**2)
    print("Mse all appended: %s" % str(mse_all_appended))
    print("Mse appended: %s" % str(mse_appended))

    plot_plots = False
    if plot_plots:
        samples = np.random.multivariate_normal(fast_mu_appended.ravel(), fast_cov_appended, n_samples)
        plot_gp(fast_mu_appended, fast_cov_appended, X_new, samples=samples, title_="Fast Appended GP")
        plt.plot(np.sin(X_new), label='Truth')
        plt.plot(mu_all_appended, label='mu_all_appended')
        plt.plot(fast_mu_fused, label='fast_mu_fused')
        plt.plot(fast_mu_appended, label='fast_mu_appended')
        plt.legend()
        plt.show()
    plot_plots = True











def splines_main(plot_plots):
    # ###########################################################
    # from scipy import interpolate
    # import seaborn
    # x = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,28,29,30,31,32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47,48,49,50]
    # y = [ np.sin(i) for i in x ]
    # nodes1 = np.asfortranarray( [x, y] )
    # curve1 = bezier.Curve(nodes1, degree=49)
    # ax = curve1.plot(num_pts=256)
    #
    # # curve1_p = bezier.CurvedPolygon(nodes1)
    #
    #
    # # tck : tuple (t,c,k) a tuple containing the vector of knots,
    # # the B-spline coefficients, and the degree of the spline.
    # tck = interpolate.splrep(x, y)
    #
    # print(interpolate.splev(1.25, tck))  # Prints 15.203125000000002
    # # print(interpolate.splev(...other_value_here..., tck))
    # ###########################################################


    # START of CODE
    np.random.seed(1)
    n_samples = 400
    bottom = -5
    top = 5
    # fun_one = 'x_sin'
    fun_one = 'sin'
    add_noise = False
    if add_noise:
        noise = 0.4
    else:
        noise = 1e-8

    plot_plots = True
    float_interval = 0.1
    smoother = 0.99 # higher means less smooth

    all_mus, all_covs = [], []

    # X_train, Y_train, X_new = get_data( fun_one )
    # Finite number of points
    list_ = []
    for i in range(n_samples):
        list_.append( random.uniform(bottom, top) )

    list_ = np.arange(-5, 5, float_interval).reshape(-1, 1)
    X_new, X_train, Y_train = universal_data(float_interval, list_)

    Y_noise = Y_train + np.random.normal(0, 0.1, Y_train.shape)

    if plot_plots:
        plt.plot(X_train, Y_train, 'x')
        plt.plot(X_train, Y_noise, '*')
        plt.show()

    sp = csaps.CubicSmoothingSpline(X_train.squeeze(), Y_train, smooth=smoother)
    sp_noise = csaps.CubicSmoothingSpline(X_train.squeeze(), Y_noise, smooth=smoother)

    print("sp shape: %s" % str(sp.spline.shape))
    print("sp_noise shape: %s" % str(sp_noise.spline.shape))
    xs = np.linspace(X_train[0], X_train[-1], 150)
    ys = sp(xs)

    plt.plot(X_train, Y_train, 'o', xs, ys, '-')
    plt.show()


    xs = np.linspace(X_train[0], X_train[-1], 150)
    ys = sp_noise(xs)

    plt.plot(X_train, Y_noise, 'o', xs, ys, '-')
    plt.show()


if __name__ == '__main__':
    plot_plots = True
    versions_main(plot_plots)
    # splines_main(plot_plots)
