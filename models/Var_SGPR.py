import time
import torch
import random
import gpytorch
import numpy as np
from models import GP
import matplotlib.pyplot as plt
from ode import get_beta_wrapper
from itertools import product, combinations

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
        # for i in range(self.p['num_part']):
        #     idx = -(i + 1)   # enables us to check last elements of K_uf for each agent
        #     max_val = np.max(self.K_uf[:, idx])  # finds max value of most recent columns in K_uf
        #     if max_val < self.p['re_cluster_threshold']:  # we use re_cluster_threshold for accurate/fair comparison
        #         return True  # meaning we need to re_optimize
        if self.p['counter_'] % 10 == 0:
            return True
        return False

    # IMPORTANT: TRY PUTTING THE CLUSTERED INDUCING POINTS IN HERE INSTEAD OF THE OPTIMIZED ONES TO SEE IF THE EQUATIONS WORK AT ALL
    # IMPORTANT: I just tried it once and it still performed poorly, check it against the jupyter notebook next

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

        while_bool = True
        epsilon = 0
        while_iter = 0
        while while_bool:
            try:
                K_uu_inv = np.linalg.inv(K_uu + (np.eye(K_uu.shape[0]) * (epsilon * (10 ** while_iter))))
                # L = torch.linalg.cholesky(K_uu + (torch.eye(K_uu.shape[0]) * (epsilon * (10 ** while_iter))))
                while_bool = False
            except:
                if while_iter == 0:
                    epsilon = 0.0000001
                if while_iter > 10:
                    raise Exception("While iter got way too high!")
                while_iter += 1
                continue

        # K_uu_inv = np.linalg.inv(K_uu)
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
        if (self.np_positions.shape[0] / self.p['num_part']) > 12:
            self.num_inducing_points = int(self.np_positions.shape[0] / 4)  # IMPORTANT: THIS WOULD ALLOW ADAPTIVE NUMBER OF INDUCING POINTS, BY HALVING OUR DATASET EACH TIME
        else:
            self.num_inducing_points = self.np_positions.shape[0]
        self.inducing_pos = self.randomly_sample_inducing_points(self.np_positions, self.num_inducing_points)
        self.training_loop()

    def randomly_sample_inducing_points(self, np_positions, num_inducing_points):
        '''
            Split np_positions into their respective agent's gatherings,
            and randomly sample num_inducing_points from those agent points
        '''
        new_starting_inducing = []
        ''' Place points into groups by which they were sampled by the same agent, order should be maintained always '''
        batch_size = self.p['num_part']
        a_samples = [[] for _ in range(self.p['num_part'])]
        for i in range(0, np_positions.shape[0], batch_size):
            # print(np_positions[i:i + batch_size])
            for j, row in enumerate(np_positions[i:i + batch_size]):
                a_samples[j].append(row.tolist())

        ''' Choose random points as a subset of the data '''
        i_counter, p_counter = 0, 0
        while i_counter < num_inducing_points:
            if p_counter == (self.p['num_part']):  # meaning we are passed the last agent
                p_counter = 0
            new_starting_inducing.append( random.choice(a_samples[p_counter]) )  # choose random position from dataset
            p_counter += 1
            i_counter += 1
        return np.array( new_starting_inducing )


    def training_loop(self):
        # IMPORTANT: REMEMBER TO FIX THE LENGTH SCALE AND SIGMA_F SO WE ONLY OPTIMIZE OVER INDUCING POINTS
        # Training Loop
        # theta = np.asarray([1, 1])
        sigma_y = 0.4

        # X_meas = self.inducing_pos[:, 0]
        # Y_meas = self.inducing_vals[:, 0]
        # U = self.inducing_pos[:, 0]  # IMPORTANT: must be a sub-set of these for first round and use old ones on later rounds

        # m = self.Model(X_meas, Y_meas, U, theta, sigma_y)
        m = self.Model(self.np_positions, self.np_measurements, self.inducing_pos, sigma_y, self.p)

        optimizer = torch.optim.Adam(m.parameters(), lr=0.01)#lr=0.3)
        iters = 1600
        losses, all_U = [], []
        ''' Early stopping vars '''
        no_change_epochs = 50
        change_counter = 0
        worse_epsilon = 50
        best_loss = np.inf
        best_idx = None
        ''' Early stopping vars '''
        for i in range(iters):
            # print(f"Optimization iteration: {i}")

            loss = m()
            loss.backward()

            optimizer.step()
            optimizer.zero_grad()

            losses.append(loss)
            all_U.append(m.weights_.detach().clone().numpy())
            if loss.item() < best_loss:
                best_loss = loss.item()
                best_idx = i
                change_counter = 0
            else:
                change_counter += 1
            if change_counter >= no_change_epochs:  # meaning the best hasn't gotten better in no_change_epochs
                break  # we exit the loop and do some early stopping because it hasn't gotten better yet
            if loss.item() >= (best_loss + worse_epsilon):
                break  # meaning we are just getting too bad to continue so we should break

        print(f"Total number of iterations for optimization: {i}")
        opt_U = all_U[best_idx]
        print(f"Best loss was {best_loss} at iteration {best_idx}")

        losses = [l.item() for l in losses]
        # plt.plot(losses, label='Loss')
        # plt.title("Loss over training")
        # plt.legend()
        # plt.show()

        # for jk, au in enumerate(all_U):  # IMPORTANT: THIS TAKES FOREVER!
        #     self.plot_inducing_points(au, self.np_positions, save=True, which_U=jk)

        print(f"Inducing point shape: {opt_U.shape}\tPositions shape: {self.np_positions.shape}")
        # self.plot_inducing_points(opt_U, self.np_positions, save=False)
        print(f"Finished with optimization!")
        self.inducing_pos = opt_U

    def plot_inducing_points(self, U, pos, save=False, which_U=0):
        fig = plt.figure()
        ax = fig.add_subplot(projection='3d')
        ax = self.draw_the_cube(ax, self.p)
        for u_row in U:
            ax.scatter(u_row[0], u_row[1], u_row[2], s=20, color='m')
        for p_row in pos:
            ax.scatter(p_row[0], p_row[1], p_row[2], s=10, color='tan')
        if save:
            title_ = str(which_U) + " Inducing Points Found Compared to Data for timestep " + str(self.p['counter_'])
            plt.title(title_)
            name_ = self.p['runs_dir'] + self.p['run_name'] + "/Central/Sparse/timestep_" + str(self.p['counter_']) + "_" + str(which_U) + '.png'
            plt.savefig(name_)
        else:
            plt.title("Inducing Points Found Compared to Data")
            plt.show()
        plt.close()

    def draw_the_cube(self, ax, p):
        r = [0, p['boundary']]
        for s, e in combinations(np.array(list(product(r, r, r))), 2):
            if np.sum(np.abs(s - e)) == r[1] - r[0]:
                ax.plot3D(*zip(s, e), color='gray')
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_zlabel('Z')
        return ax

    # GPytorch Model
    class Model(torch.nn.Module):
        """Custom Pytorch model for gradient optimization."""

        def __init__(self, positions, measurements, inducing_pos, sigma_y, p):
            super().__init__()
            ''' 
                Positions, measurements, and inducing_pos all come in as stacked numpy arrays 
                like [ [x1,y1,z1,...], [x2,y2,z2,...] ]
            '''
            # theta_weights = torch.FloatTensor(theta).reshape(len(theta), 1)
            # X_u = torch.FloatTensor(Us)
            # self.X = torch.FloatTensor(Xs)
            # self.y = torch.FloatTensor(ys).unsqueeze(-1)

            self.p = p
            self.U = torch.FloatTensor(inducing_pos)
            self.pos = torch.FloatTensor(positions)
            self.meas = torch.FloatTensor(measurements)

            self.sigma_y = sigma_y

            self.weights_ = torch.nn.Parameter(self.U, requires_grad=True)
            # self.weights_ = torch.nn.Parameter(X_u, requires_grad=True)
            # self.theta_weights = torch.nn.Parameter(theta_weights, requires_grad=True)
            # self.rbf_kernel = gpytorch.kernels.RBFKernel()
            # self.all_length_scales = []

        def nlb(self, U):
            """
                Compute negative lower bound on log marginal likelihood, equations taken from Titsias 2009
                Input: U is a PyTorch FloatTensor that is stacked as [ [x1,y1,z1,...], [x2,y2,z2,...] ]
            """
            # n = self.X.shape[0]
            n = self.pos.shape[1]  # gets the number of entries i.e. number of total positions
            pi = torch.acos(torch.zeros(1)).item() * 2

            # K_uu = self.rbf_kernel(X_u)
            # K_uf = self.rbf_kernel(X_u, self.X).evaluate()
            K_uu = self.torch_K_uu_kernel(U)
            K_uf = self.torch_K_uf_kernel(U, self.pos)

            while_bool = True
            epsilon = 0
            while_iter = 0
            while while_bool:
                try:
                    # L = K_uu.cholesky(upper=False)#.evaluate()
                    L = torch.linalg.cholesky(K_uu + (torch.eye(K_uu.shape[0]) * (epsilon*(10**while_iter))))
                    while_bool = False
                except:
                    if while_iter == 0:
                        epsilon = 0.0000001
                    if while_iter > 10:
                        raise Exception("While iter got way too high!")
                    while_iter += 1
                    continue

            A = torch.div(torch.triangular_solve(K_uf, L, upper=False)[0], self.sigma_y)  # m x n
            AAT = A @ A.T  # m x m
            # B = torch.eye(X_u.shape[0], requires_grad=True) + AAT  # m x m
            B = torch.eye(U.shape[0], requires_grad=True) + AAT  # m x m
            LB = torch.linalg.cholesky(B)  # m x m
            # c = torch.div(torch.triangular_solve(A @ self.y, LB, upper=False)[0], self.sigma_y)  # m x 1
            cs = [ torch.div(torch.triangular_solve(A @ self.meas[:, i].unsqueeze(dim=1), LB, upper=False)[0], self.sigma_y) for i in range(self.meas.shape[1]) ]

            if n == 1:
                K_ff_trace = torch.sum(torch.ones(1, requires_grad=True))
            else:
                K_ff_trace = torch.trace(torch.eye(n, requires_grad=True))

            # Equation (13)
            # lb = (-(n / 2 * np.log(2 * np.pi)) - (torch.sum(torch.log(torch.diag(LB)))) \
            #       - (n / (2 * np.log(self.sigma_y ** 2)))).reshape(1, 1) \
            #      - ((1 / (2 * self.sigma_y ** 2)) * (self.y.T @ self.y)) + (0.5 * c.T @ c) \
            #      - (0.5 / self.sigma_y ** 2 * K_ff_trace) + (0.5 * torch.trace(AAT))
            lbs = []
            for i in range(len(cs)):
                lb = (-(n / 2 * np.log(2 * np.pi)) - (torch.sum(torch.log(torch.diag(LB))))
                    - (n / (2 * np.log(self.sigma_y ** 2)))).reshape(1, 1) \
                     - ((1 / (2 * self.sigma_y ** 2)) * (self.meas[:, i].T @ self.meas[:, i])) + (0.5 * cs[i].T @ cs[i]) \
                     - (0.5 / self.sigma_y ** 2 * K_ff_trace) + (0.5 * torch.trace(AAT))
                lbs.append(lb)
            t_lb = torch.stack(lbs)
            return -torch.sum(t_lb.squeeze())
            # return -lb.flatten()

        def forward(self):
            # theta = self.theta_weights
            # X_u = self.weights_
            # output = self.nlb(theta, X_u)
            U = self.weights_
            output = self.nlb(U)
            return output

        # IMPORTANT IF KERNEL FROM UTILS.PY IS NOT 'LAPLACE' THEN THESE KERNEL METHODS DOES NOT MATCH THE NEW ONE
        def torch_K_uu_kernel(self, positions):
            ''' Create the generic K matrix for the GPR calculation, can handle any number of spatial dims '''
            ''' Columns are put into a list of columns '''
            pos_columns = [positions[:, i] for i in range(positions.shape[1])]
            ''' Create a list of the differences between each column and themselves (pairwise) '''
            diff_lst = [col[None, :] - col[:, None] for col in pos_columns]

            ''' perform the kernel on the difference list '''
            vec_K_GPR = self.unbound_vec_laplace_kernel(diff_lst, self.p)
            return vec_K_GPR

        def torch_K_uf_kernel(self, u_positions, f_positions):
            ''' Create the K_uf matrix for SGPR calculation, can handle any number of spatial dims '''
            ''' Columns are put into a list of columns '''
            pos_columns = [u_positions[:, i] for i in range(u_positions.shape[1])]

            ''' Create a list of the differences between each inducing position column and measurement column (pairwise) '''
            c_s = len(pos_columns)
            diffs = [f_positions[:, i][None, :] - pos_columns[i][:, None] for i in range(c_s)]

            ''' perform the kernel on the difference list '''
            vec_Ks = self.unbound_vec_laplace_kernel(diffs, self.p)
            return vec_Ks


        def unbound_vec_laplace_kernel(self, diffs, p):
            k = p['sigma_f'] * (torch.exp(-p['length_scale'] * torch.sqrt((0.00001 + torch.sum(torch.stack([diff**2 for diff in diffs]), dim=0)))))
            return k
            # IMPORTANT: HAD TO ADD EPSILON TO THE SUM BEFORE SQRT SO BACKPROP WOULD WORK, DIFFERENT THAN OTHER KERNEL