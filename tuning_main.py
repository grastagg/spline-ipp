import sys
import numpy as np
from termcolor import colored
import matplotlib.pyplot as plt
from tuning_code.tune_hypers import tune
from tuning_code.create_data_runs import collect_data
from sklearn.gaussian_process.kernels import Kernel
from utils import get_params, adjust_params, pretty_print_params
from sklearn.gaussian_process.kernels import NormalizedKernelMixin
from sklearn.gaussian_process.kernels import StationaryKernelMixin
from sklearn.gaussian_process.kernels import Hyperparameter
from scipy.spatial.distance import pdist, cdist, squareform

def _check_length_scale(X, length_scale):
    length_scale = np.squeeze(length_scale).astype(float)
    if np.ndim(length_scale) > 1:
        raise ValueError("length_scale cannot be of dimension greater than 1")
    if np.ndim(length_scale) == 1 and X.shape[1] != length_scale.shape[0]:
        raise ValueError("Anisotropic kernel must have the same number of "
                         "dimensions as data (%d!=%d)"
                         % (length_scale.shape[0], X.shape[1]))
    return length_scale

class RBF(StationaryKernelMixin, NormalizedKernelMixin, Kernel):

    def __init__(self, length_scale=1.0, length_scale_bounds=(1e-5, 1e5)):
        self.length_scale = length_scale
        self.length_scale_bounds = length_scale_bounds

    @property
    def anisotropic(self):
        return np.iterable(self.length_scale) and len(self.length_scale) > 1

    @property
    def hyperparameter_length_scale(self):
        if self.anisotropic:
            return Hyperparameter("length_scale", "numeric",
                                  self.length_scale_bounds,
                                  len(self.length_scale))
        return Hyperparameter("length_scale", "numeric", self.length_scale_bounds)

    def __call__(self, X, Y=None, eval_gradient=False):
        X = np.atleast_2d(X)
        length_scale = _check_length_scale(X, self.length_scale)
        if Y is None:
            dists = pdist(X / length_scale, metric='sqeuclidean')
            K = np.exp(-.5 * dists)
            # convert from upper-triangular matrix to square matrix
            K = squareform(K)
            np.fill_diagonal(K, 1)
        else:
            if eval_gradient:
                raise ValueError(
                    "Gradient can only be evaluated when Y is None.")
            dists = cdist(X / length_scale, Y / length_scale,
                          metric='sqeuclidean')
            K = np.exp(-.5 * dists)

        if eval_gradient:
            if self.hyperparameter_length_scale.fixed:
                # Hyperparameter l kept fixed
                return K, np.empty((X.shape[0], X.shape[0], 0))
            elif not self.anisotropic or length_scale.shape[0] == 1:
                K_gradient = \
                    (K * squareform(dists))[:, :, np.newaxis]
                return K, K_gradient
            elif self.anisotropic:
                # We need to recompute the pairwise dimension-wise distances
                K_gradient = (X[:, np.newaxis, :] - X[np.newaxis, :, :]) ** 2 \
                    / (length_scale ** 2)
                K_gradient *= K[..., np.newaxis]
                return K, K_gradient
        else:
            return K

    def __repr__(self):
        if self.anisotropic:
            return "{0}(length_scale=[{1}])".format(
                self.__class__.__name__, ", ".join(map("{0:.3g}".format,
                                                   self.length_scale)))
        else:  # isotropic
            return "{0}(length_scale={1:.3g})".format(
                self.__class__.__name__, np.ravel(self.length_scale)[0])

def print_details(p):
    print(colored("---Top of the Main Method For Wind Estimation---\n", 'green'))
    np.warnings.filterwarnings('ignore', category=np.VisibleDeprecationWarning)
    pretty_print_params(p)

def visualize_positions(data, p):
    bound = p['boundary']
    t = "Data Simulation Positions"
    for i, d in enumerate(data):  # Loop through each data simulation
        pos = d[0]  # grabs the positions for this run
        x_s = pos.real
        y_s = pos.imag
        plt.xlim(0, bound.real)
        plt.ylim(0, bound.imag)
        label_ = "Run " + str(i)
        plt.plot(x_s, y_s, label=label_, linewidth=1.5)
        plt.plot(x_s[0], y_s[0], color='white', marker='o', markeredgecolor='green', markeredgewidth=1.5,markersize=6)
        plt.plot(x_s[-1], y_s[-1], color='white', marker='o', markeredgecolor='red', markeredgewidth=1.5, markersize=6)

    plt.title(t)
    plt.xlabel('East (m)')
    plt.ylabel('North (m)')
    # plt.legend()
    plt.show()

def tuning_main(p):
    # from sklearn.datasets import make_friedman2
    # from sklearn.gaussian_process import GaussianProcessRegressor
    # from sklearn.gaussian_process.kernels import DotProduct, WhiteKernel
    # X, y = make_friedman2(n_samples=500, noise=0, random_state=0) # X shape = (500, 4) and Y shape = (500,)
    # kernel = DotProduct() + WhiteKernel()
    # # kernel = p['kernel']
    # gpr = GaussianProcessRegressor(kernel=kernel,random_state = 0, n_restarts_optimizer=0).fit(X, y)
    # print("GPR log marginal likelihood: %s" % str(gpr.log_marginal_likelihood_value_))
    # # curr best: GPR log marginal likelihood: -3602.730575583665
    #
    #
    #
    # return
    plot_plots = False
    print_details(p)
    print(colored("--- Tuning Process ---\n", 'blue'))

    data = collect_data(p)
    if plot_plots:
        for d in data:
            visualize_positions(d[1], p)
    print(colored("--- Data Successfully Collected ---\n", 'green'))

    print(colored("--- Begin Tuning Hyper-Parameters ---\n", 'green'))
    tune(data, p)





if __name__ == '__main__':
    p = get_params()            # pulls in parameters used in the actual GPR simulation...used for consistency
    p = adjust_params(p)        # adjust params like in actual GPR simulation
    if p['stdout_to_file']:     # this takes stdout and puts it to a file...note not stderr though
        file_ = p['runs_dir'] + p['run_name'] + "/out.txt"
        sys.stdout = open(file_, 'w')
    tuning_main(p)              # let's get to tuning!