import sys
import numpy as np
import time
import torch
import matplotlib.pyplot as plt
from torch import nn
from torch.functional import F
from copy import copy
import scipy
from ode import get_beta

import gpytorch
import seaborn as sns
sns.set_style("whitegrid")


class Model(nn.Module):
    """Custom Pytorch model for gradient optimization."""

    def __init__(self, Xs, ys, Us, theta, sigma_y, p):
        super().__init__()
        # initialize weights with random numbers
        # theta_weights = torch.distributions.Uniform(0, 0.1).sample((2,))
        theta_weights = torch.FloatTensor( theta ).reshape(len(theta), 1)
        X_ur = torch.FloatTensor( Us[0] )
        X_ui = torch.FloatTensor( Us[1] )

        weights = torch.cat( (X_ur, X_ui), dim=0 )
        # make weights torch parameters

        self.X_r = torch.FloatTensor( Xs[0] )
        self.X_i = torch.FloatTensor( Xs[1] )
        self.y_r = torch.FloatTensor( ys[0] )
        self.y_i = torch.FloatTensor( ys[1] )

        self.sigma_y = sigma_y

        self.weights_r = nn.Parameter(X_ur, requires_grad=True)
        self.weights_i = nn.Parameter(X_ui, requires_grad=True)
        self.theta_weights = nn.Parameter(theta_weights, requires_grad=True)

        # self.induce_points = InducePoints(self.weights_r, self.weights_i, self.theta_weights, Xs, ys, sigma_y, p)

        self.p = p
        self.flip_bool = True
        self.count = 0
        self.rbf_kernel = gpytorch.kernels.ScaleKernel(gpytorch.kernels.RBFKernel(ard_num_dims=2))

    def plot_inducing_points(self, X_ur, X_ui, show=False, title=""):
        fig, ax = plt.subplots()
        plt.scatter(X_ur, X_ui, label='Inducing variables', c='m')
        # plt.scatter(X_ur, np.zeros(X_ur.shape), label='Inducing X variables', c='m')
        # plt.scatter(np.zeros(X_ui.shape), X_ui, label='Inducing Y variables', c='lime')
        plt.plot(self.X_r[-1], self.X_i[-1], color='white', marker='o', markeredgecolor='red', markeredgewidth=2,
                 markersize=12)
        plt.plot(self.X_r.numpy(), self.X_i.numpy(), label='Agent Path', color='cyan', linewidth=1.5)

        if self.p['counter_'] > 0:
            bound = self.p['boundary']
            b_x = bound.real
            b_y = bound.imag
            alen = bound.real
            alen_linspace = np.linspace(0, alen, self.p['n_2'])
            [X, Y] = np.meshgrid(alen_linspace, alen_linspace)
            beta = get_beta(X + Y * 1j, bound, self.p).reshape(X.shape)
            q_len = 7
            U = q_len * beta.real + 0 * X
            V = q_len * beta.imag + 0 * Y
            true_x = self.p['want'][:, 0]
            true_y = self.p['want'][:, 1]
            plt.quiver(X, Y, U, V, color='grey', pivot='tip')
            # Qv = ax.quiver(true_x, true_y, self.mean_r, self.mean_i, color='blue', pivot='tip')

        # the_title = 'Agent Optimized inducing variables'
        # plt.title(the_title)
        plt.title(title)
        plt.xlabel('x')
        plt.ylabel('y')
        plt.legend()

        if show:
            plt.show()
        else:
            agent_ = "/Agent_" + str(0)
            name_ = self.p['runs_dir'] + self.p['run_name'] + agent_ + '/Sparse/Inducing/' + str(
                self.p['counter_']) + '.png'
            self.p['counter_'] += 1
            plt.savefig(name_)
        plt.clf()
        plt.close(fig)

    def jitter(self, d, value=1e-6):
        return torch.eye(d, requires_grad=True) * value

    def kernel_diag(self, d, theta):
        """
        Isotropic squared exponential kernel (computes diagonal elements only).
        """
        fill_val = (theta.split(1, dim=0)[1].flatten() ** 2).reshape([])
        return torch.FloatTensor(d).fill_(fill_val)  #(shape=d, fill_value=theta[1] ** 2)

    def create_Ks_matrix(self, wind, want, p, theta=None):
        a, c = want.split(1, dim=1)
        b, d = wind.split(1, dim=1)

        ab_diff = a.unsqueeze(0) - b.unsqueeze(-1)
        cd_diff = c.unsqueeze(0) - d.unsqueeze(-1)
        vec_Ks = self.vec_laplace_kernel(ab_diff, cd_diff, p, theta=theta)
        return vec_Ks.squeeze(-1)


    def vec_laplace_kernel(self, reals, imags, p, theta=None):
        '''
        Vectorized implementation of the Laplacian Kernel Function (very similar to SE kernel except uses L1 Norm and no 1/2)
        '''
        if theta is None:
            sig_f = p['sigma_f']
            l_s = p['length_scale']
        else:
            sig_f = theta[0]
            l_s = theta[1]
        reals = reals + 1e-06
        imags = imags + 1e-06
        # k = p['sigma_f'] * (torch.exp(-p['length_scale'] * torch.abs( torch.sqrt(reals**2 + imags**2) )))
        # k = sig_f * (torch.exp(-l_s * torch.abs(torch.sqrt(reals ** 2 + imags ** 2))))
        k = sig_f**2 * (torch.exp(-l_s * torch.sqrt(reals ** 2 + imags ** 2)**2))
        # k = sig_f**2 * (torch.exp(-l_s**2 * (reals ** 2 + imags ** 2)**2))

        return k

    def f(self, x, y):
        return np.sqrt((x) ** 2 + (y) ** 2)

    def vectorized(self, both, p, theta=None):
        reals, imags = both.split(1, dim=1)
        # r_diff = reals[np.newaxis, :] - reals[:, np.newaxis]
        r_diff = reals.unsqueeze(0) - reals.unsqueeze(-1)
        # i_diff = imags[np.newaxis, :] - imags[:, np.newaxis]
        i_diff = imags.unsqueeze(0) - imags.unsqueeze(-1)
        vec_K_GPR = self.vec_laplace_kernel(r_diff, i_diff, p, theta=theta)
        return vec_K_GPR.squeeze(-1)

    def nlb(self, theta, X_ur, X_ui):
        """
        Negative lower bound on log marginal likelihood.

        Args:
            params: kernel parameters `theta` and inducing inputs `X_u`
        """
        n = self.X_r.shape[0]

        # if self.count % 5 == 0:
        #     self.plot_inducing_points(X_ur.detach().numpy(), X_ui.detach().numpy(), show=True)
        # self.count += 1

        X_u_comb = torch.stack((X_ur, X_ui), dim=1).squeeze(-1)

        # return torch.sum(X_u_comb)

        X_comb = torch.stack((self.X_r, self.X_i), dim=1).squeeze(-1)

        # K_mm = self.vectorized(X_u_comb, self.p, theta=theta) + self.jitter(X_ur.shape[0])
        K_mm = self.rbf_kernel(X_u_comb)
        K_mn = self.rbf_kernel(X_u_comb, X_comb).evaluate()
        # K_mn = self.create_Ks_matrix(X_u_comb, X_comb, self.p, theta=theta)


        # if torch.any(torch.isinf(K_mm)):
        #     print("()()()()()()()()()()()()()()()()()()()()()()()()()()()()()()()()()()()()()()()()()()()()()()()()()()()()()()()()()()()()()()()()()()()()()()()()()()()()()()()()()()()()")
        #     return torch.trace(torch.eye(K_mm.shape[0], requires_grad=True))
        # eig_vals = torch.eig(K_mm)[0].detach().numpy()
        # det = torch.slogdet(K_mm)[1].detach()
        # if torch.any(torch.isnan(K_mm)):
        #     print("()()()()()()()()()()()()()()()()()()()()()()()()()()()()()()()()()()()()()()()()()()()()()()()()()()()()()()()()()()()()()()()()()()()()()()()()()()()()()()()()()()()()")
        #     return torch.trace(torch.eye(K_mm.shape[0], requires_grad=True))
        # # print(K_mm.shape)
        # # print(det)
        # # print(eig_vals)
        # if det.item() == 0:
        #     print("------------------------------------------------------------------------------------------------------------------------------------------------------------------------")
        #     return torch.trace(torch.eye(K_mm.shape[0], requires_grad=True))
        # if np.any(eig_vals < 0):
        #     print("*************************************************************************************************************************************************************************")
        #     return torch.trace(torch.eye(K_mm.shape[0], requires_grad=True))



        # L = torch.cholesky(K_mm)  # m x m
        L = K_mm.cholesky(upper=False).evaluate()

        A = torch.div( torch.triangular_solve(K_mn, L, upper=False)[0], self.sigma_y )          # m x n
        AAT = A @ A.T  # m x m
        B = torch.eye(X_ur.shape[0], requires_grad=True) + AAT  # m x m
        LB = torch.linalg.cholesky(B)  # m x m
        c_r = torch.div( torch.triangular_solve(A @ self.y_r, LB, upper=False)[0], self.sigma_y )       # m x 1
        c_i = torch.div( torch.triangular_solve(A @ self.y_i, LB, upper=False)[0], self.sigma_y )       # m x 1

        if n == 1:
            K_ff_trace = torch.sum(torch.ones(1, requires_grad=True))
        else:
            K_ff_trace = torch.trace(torch.eye(n, requires_grad=True))

        # Equation (13) for r
        lb_r = (-(n / 2 * np.log(2 * np.pi)) - (torch.sum(torch.log(torch.diag(LB)))) - (n / (2 * np.log(self.sigma_y ** 2)))).reshape(1,1)\
               - ((1 / (2 * self.sigma_y ** 2)) * (self.y_r.T @ self.y_r)) + (0.5 * c_r.T @ c_r) \
               - (0.5 / self.sigma_y ** 2 * K_ff_trace) + (0.5 * torch.trace(AAT))

        # Equation (13) for i
        lb_i = (-(n / 2 * np.log(2 * np.pi)) - (torch.sum(torch.log(torch.diag(LB)))) - (n / (2 * np.log(self.sigma_y ** 2)))).reshape(1, 1) \
               - ((1 / (2 * self.sigma_y ** 2)) * (self.y_i.T @ self.y_i)) + (0.5 * c_i.T @ c_i) \
               - (0.5 / self.sigma_y ** 2 * K_ff_trace) + (0.5 * torch.trace(AAT))

        return -torch.stack((lb_r, lb_i), dim=1).squeeze(-1)

    # def forward(self, X):
    #     #     """Implement function to be optimised. In this case, an exponential decay function (a + exp(-k * X) + b),"""
    #     #     a, k, b = self.weights
    #     #     return a * torch.exp(-k * X) + b
    def forward(self):
        """Implement function to be optimised. In this case, an exponential decay function (a + exp(-k * X) + b),"""
        theta = self.theta_weights
        X_ur = self.weights_r
        X_ui = self.weights_i
        output = self.nlb(theta, X_ur, X_ui)
        return output
        # output = self.induce_points()
        # return output

# def training_loop(x, y, model, optimizer, n=1000):
#     "Training loop for torch model."
#     losses = []
#     for i in range(n):
#         preds = model(x)
#         loss = F.mse_loss(preds, y).sqrt()
#         loss.backward()
#         optimizer.step()
#         optimizer.zero_grad()
#         losses.append(loss)
#     return losses
def training_loop(model, optimizer, n=100):
    "Training loop for torch model."
    print("Begin Training for %s epochs..." % str(n))
    losses = []
    for i in range(n):
        if i % 100 == 0:
            print("Iteration: %s" % str(i))
            # print("Current Length Scales: %s" % str(model.rbf_kernel.lengthscale))
        lower_bounds = model()
        loss = torch.mean(lower_bounds)  # take the mean and then turn negative
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        losses.append(loss)
        # with torch.no_grad():
        #     for i, param in enumerate( model.parameters() ):
        #         if i == 0 or i == 1:  # this should be the inducing points
        #             param.clamp_(-0.9, 50.1)
        #         # else:  # this is the theta values
        #         #     param.clamp_(0, 1)
    return losses

def opt_main(Xs, ys, Us, theta, p, title):
    start = time.time()

    m = Model(Xs, ys, Us, theta, p['wind_sensor_error'], p)
    opt = torch.optim.Adam(m.parameters(), lr=0.1)

    losses = training_loop(m, opt)

    # losses = [l.item() for l in losses]
    # plt.plot(losses, label='Loss')
    # plt.title("Loss over training")
    # plt.legend()
    # plt.show()
    # print(losses[-1])
    print("Total time for semi SGPR optimization: %s seconds" % str(time.time()-start))
    m.plot_inducing_points(m.weights_r.detach().numpy(), m.weights_i.detach().numpy(), show=True, title=title)

    return m.theta_weights.detach().numpy(), m.weights_r.detach().numpy(), m.weights_i.detach().numpy()

