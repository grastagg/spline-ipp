import time
import torch
import gpytorch
import numpy as np
from models import GP
from ode import get_beta_wrapper

'''
    Exact_GP is a centralized model that inherits from the parent class GP
'''
class VSGPR(GP.GP):
    def __init__(self, name, kernel_func, p):
        super().__init__(name, kernel_func, p)
        ''' Inducing points are of the form of stacked np arrays i.e. [ [x1,y1,z1,...], [x2,y2,z2,...] ] '''
        self.num_inducing_points = 10
        self.inducing_pos, self.inducing_vals = None, None
        self.optimize_bool = False
        self.K_uf = None  # This kernel matrix is pivotal for determining event triggering for optimization

    def run(self):
        ''' Perform the GP computation and store the estimates and cov in member vars '''
        start = time.time()
        self.update_inducing_points()
        estimates, cov = self.VSGPR_Calculation()

        ''' Record/Store values pertinent to the model computations '''
        self.trace = np.trace(cov)
        self.all_traces.append(self.trace)
        self.all_times.append((time.time() - start))
        self.estimates = estimates
        self.cov = cov
        self.calculate_error(error_type="non_param")

        ''' Check to see if optimization should occur next time '''
        self.optimize_bool = self.check_to_optimize()
        return

    def update_inducing_points(self):
        '''
            Here we do one of three things:
            1. Initialize the inducing points
            2. Optimize over all points and create new inducing points
            3. Do nothing and keep old inducing points
            Inducing points are of the form of stacked np arrays i.e. [ [x1,y1,z1,...], [x2,y2,z2,...] ]
        '''
        if self.inducing_pos is None:
            ''' Option 1: Initialize '''
            ''' Set the inducing points to the current data '''
            self.inducing_pos, self.inducing_vals = self.np_positions, self.np_measurements
        elif self.optimize_bool:
            ''' Option 2: Optimize '''
            ''' Use ELBO method to optimize '''
            self.optimize_ELBO()
            self.optimize_bool = False
        else:
            ''' Option 3: Do Nothing '''
            self.inducing_pos, self.inducing_vals = self.inducing_pos, self.inducing_vals
        return

    def update_variables(self, curr_position, curr_heading):
        '''
            Assigns the position and heading member variables to current values
            and appends the current position and heading to a list that stores all of them
            No return
        '''
        ''' Update position and heading '''
        self.current_position = curr_position
        self.current_heading = curr_heading
        self.all_positions.append(curr_position)
        self.all_headings.append(curr_heading)

        ''' Update/add measured values at current position '''
        f = get_beta_wrapper(self.current_position, self.p['boundary'], self.p, flatten=False)
        self.current_measurement = f
        self.all_measurements.append(f)

        ''' Save off positions and measurements into stacked np arrays i.e. [ [x1,y1], [x2,y2] ]'''
        self.np_positions, self.np_measurements = self.get_pos_and_meas_as_np()

    # IMPORTANT: THIS EVENT TRIGGERING APPROACH TO RE-OPTIMIZATION MIGHT NOT WORK DUE TO FIXED INDUCING POINTS
    def check_to_optimize(self):
        '''
            Check the last A K_uf max values where A is the number of agents,
            if any value under threshold re-optimize
        '''
        ''' Check for event triggering '''
        for i in range(self.p['num_part']):
            idx = -(i + 1)   # enables us to check last elements of K_uf for each agent
            max_val = np.max(self.K_uf[:, idx])  # finds max value of most recent columns in K_uf
            if max_val < self.p['re_cluster_threshold']:  # we use re_cluster_threshold for accurate/fair comparison
                return True  # meaning we need to re_optimize
        return False

    def VSGPR_Calculation(self):
        '''
            Variational Sparse GPR calculation (Titsias 2009), utilizes inducing points optimized using ELBO,
            uses a predetermined kernel function, and returns a list of all
            the estimates for each spatial dimension, and the covariance of those estimates
        '''
        print("\n--- Top of VSGPR_Calculation Method ---")
        sensor_err = self.p['wind_sensor_error']  # user defined sensor error

        ''' Return zeros if there is only one measurement being considered '''
        assert len(self.inducing_pos) > 0
        if len(self.inducing_pos) == 1 and self.inducing_pos[0].shape[0] <= 1:
            zero_est = [np.zeros(self.p['want'].shape[0], 1) for _ in range(self.p['num_spatial_dims'])]
            zero_cov = np.zeros(self.p['k_ss'].shape)
            return zero_est, zero_cov

        K_uu = self.create_K_generic(self.inducing_pos)
        self.K_uf = self.create_K_uf_matrix(self.inducing_pos, self.np_measurements)
        K_us = self.create_K_s_generic(self.inducing_pos)
        K_uu_inv = np.linalg.inv(K_uu)
        K_fu = self.K_uf.T
        K_su = K_us.T

        Sigma = np.linalg.inv(K_uu + self.K_uf @ K_fu)
        Lambda = K_uu @ Sigma @ K_uu

        ''' Store the mean estimate of each dimension in a list '''
        se = sensor_err
        npm = self.np_measurements
        estimates = [K_su @ K_uu_inv @ (K_uu @ Sigma @ self.K_uf @ npm[:, i] / se**2) for i in range(npm.shape[1])]
        cov = self.p['k_ss'] - K_su @ K_uu_inv @ K_us + K_su @ K_uu_inv @ Lambda @ K_uu_inv @ K_us

        return estimates, cov

    def create_K_uf_matrix(self, u_positions, f_positions):
        ''' Create the K_uf matrix for SGPR calculation, can handle any number of spatial dims '''
        ''' Columns are put into a list of columns '''
        pos_columns = [u_positions[:, i] for i in range(u_positions.shape[1])]

        ''' Create a list of the differences between each inducing position column and measurement column (pairwise) '''
        c_s = len(pos_columns)
        diffs = [f_positions[:, i][np.newaxis, :] - pos_columns[i][:, np.newaxis] for i in range(c_s)]

        ''' perform the kernel on the difference list '''
        vec_Ks = self.p['kernel'](diffs, self.p)

        return vec_Ks

    def optimize_ELBO(self):
        self.inducing_pos, self.inducing_vals = self.inducing_pos, self.inducing_vals
        self.num_inducing_points = int(self.inducing_pos.shape[0] / 2)  # IMPORTANT: THIS WOULD ALLOW ADAPTIVE NUMBER OF INDUCING POINTS, BY HALVING OUR DATASET EACH TIME
        self.training_loop()

    def training_loop(self):
        # IMPORTANT: REMEMBER TO FIX THE LENGTH SCALE AND SIGMA_F SO WE ONLY OPTIMIZE OVER INDUCING POINTS
        # Training Loop
        theta = np.asarray([1, 1])
        sigma_y = 0.4

        X_meas = self.inducing_pos[:, 0]
        Y_meas = self.inducing_vals[:, 0]
        U = self.inducing_pos[:, 0]  # IMPORTANT: must be a sub-set of these for first round and use old ones on later rounds
        m = self.Model(X_meas, Y_meas, U, theta, sigma_y)

        optimizer = torch.optim.Adam(m.parameters(), lr=0.3)
        iters = 1600
        losses, all_U = [], []  # IMPORTANT: IMPLEMENT EARLY STOPPING WHEN LOSS DOESN'T CHANGE MUCH
        for i in range(iters):
            loss = m()
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            losses.append(loss)
            all_U.append(m.weights_.detach().clone().numpy())

        opt_U = m.weights_.detach().numpy()
        opt_len = m.rbf_kernel.lengthscale.item()
        # scatter_plot(X_true, Y_true, X_meas, Y_meas, induce=opt_U)

        # plt.scatter(np.arange(len(m.all_length_scales)), m.all_length_scales, label="Length Scales")
        # plt.title("Length Scale Data")
        # plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        # plt.show()

        print(f"Resulting length scale: {opt_len}")
        # plt.plot(m.all_length_scales, label="Length Scales")
        # plt.title("Length Scale Data")
        # plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        # plt.show()

        losses = [l.item() for l in losses]
        # plt.plot(losses, label='Loss')
        # plt.title("Loss over training")
        # plt.legend()
        # plt.show()

    # GPytorch Model
    class Model(torch.nn.Module):
        """Custom Pytorch model for gradient optimization."""

        def __init__(self, Xs, ys, Us, theta, sigma_y):
            super().__init__()
            theta_weights = torch.FloatTensor(theta).reshape(len(theta), 1)
            X_u = torch.FloatTensor(Us)

            self.X = torch.FloatTensor(Xs)
            self.y = torch.FloatTensor(ys).unsqueeze(-1)

            self.sigma_y = sigma_y

            self.weights_ = torch.nn.Parameter(X_u, requires_grad=True)
            self.theta_weights = torch.nn.Parameter(theta_weights, requires_grad=True)

            self.rbf_kernel = gpytorch.kernels.RBFKernel()

            self.all_length_scales = []

        def nlb(self, theta, X_u):
            """
            Negative lower bound on log marginal likelihood.

            Args:
                params: kernel parameters `theta` and inducing inputs `X_u`
            """

            n = self.X.shape[0]
            pi = torch.acos(torch.zeros(1)).item() * 2

            self.all_length_scales.append(self.rbf_kernel.lengthscale.item())

            K_uu = self.rbf_kernel(X_u)
            K_uf = self.rbf_kernel(X_u, self.X).evaluate()

            L = K_uu.cholesky(upper=False).evaluate()

            A = torch.div(torch.triangular_solve(K_uf, L, upper=False)[0], self.sigma_y)  # m x n
            AAT = A @ A.T  # m x m
            B = torch.eye(X_u.shape[0], requires_grad=True) + AAT  # m x m
            LB = torch.linalg.cholesky(B)  # m x m
            c = torch.div(torch.triangular_solve(A @ self.y, LB, upper=False)[0], self.sigma_y)  # m x 1

            if n == 1:
                K_ff_trace = torch.sum(torch.ones(1, requires_grad=True))
            else:
                K_ff_trace = torch.trace(torch.eye(n, requires_grad=True))

            # Equation (13)
            lb = (-(n / 2 * np.log(2 * np.pi)) - (torch.sum(torch.log(torch.diag(LB)))) \
                  - (n / (2 * np.log(self.sigma_y ** 2)))).reshape(1, 1) \
                 - ((1 / (2 * self.sigma_y ** 2)) * (self.y.T @ self.y)) + (0.5 * c.T @ c) \
                 - (0.5 / self.sigma_y ** 2 * K_ff_trace) + (0.5 * torch.trace(AAT))
            #         print("LB: %s" % str(lb.flatten()))
            return -lb.flatten()

        def forward(self):
            theta = self.theta_weights
            X_u = self.weights_
            output = self.nlb(theta, X_u)
            return output