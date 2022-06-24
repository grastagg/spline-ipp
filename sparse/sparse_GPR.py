import time
import gpytorch
import numpy as np
import scipy.linalg
import seaborn as sns
from ode import get_beta
import matplotlib.pyplot as plt
from plot_code.visualize import visualize_cov
from sklearn.metrics import mean_squared_error
from semi_sparse.parameter_optimization import opt_main
import copy


'''
    All code adapted from http://krasserm.github.io/2020/12/12/gaussian-processes-sparse/
'''

# IMPORTANT: Get the covariance to match the sgpr_test.py version...
def get_distance(p1, p2):
    '''
    p1: comes in as (x,y) tuple
    p2: comes in as (x,y) tuple
    return dist: returns the Euclidean distance between the two points
    '''
    return ((p1[0] - p2[0])**2 + (p1[1] - p2[1])**2)**(1 / 2)

class sparse_gpr:
    def __init__(self, p, id, title=""):
        self.p = p
        self.num_inducing_points = p['num_inducing_points']
        self.theta_r = [1.0, 1.0]
        self.theta_i = [1.0, 1.0]

        self.K_ss = None
        self.X, self.y, self.cov, self.inducing_points = None, None, None, None
        self.estimates, self.all_m, self.dec_means = [], [], []

        # self.X_r, self.X_i, self.y_r, self.y_i = None, None, None, None
        # self.mean_r, self.mean_i, self.cov_r, self.cov_i, self.cov = None, None, None, None, None

        self.wind_sensor_error = p['wind_sensor_error'] #0.2

        # if self.p['2D']:  # IMPORTANT switch to vector inducing points if we want to scale 3D and 4D
        #     self.X_ur = np.linspace(0, p['dim_sizes'][0], self.num_inducing_points).reshape(-1, 1)
        #     self.X_ui = np.linspace(0, p['dim_sizes'][1], self.num_inducing_points).reshape(-1, 1)
        # else:
        #     self.X_ur = np.linspace(0, p['boundary'].real, self.num_inducing_points).reshape(-1, 1)
        #     self.X_ui = np.linspace(0, p['boundary'].imag, self.num_inducing_points).reshape(-1, 1)
        # self.X_ur = np.asarray([])
        # self.X_ui = np.asarray([])


        self.id = id
        self.theta = [self.p['sigma_f'], self.p['length_scale']]

        if title == "":
            self.title = "Agent " + str(self.id) + " Sparse GPR"
        else:
            self.title = title

        self.re_cluster_list = []
        self.re_cluster_bool = False   # Used in conjuction with re_cluster_list
        self.max_cluster_bool = False  # This bool will change values according to the most recent measurements falling below min of maxes

        # self.rbf_kernel = gpytorch.kernels.ScaleKernel(gpytorch.kernels.RBFKernel(ard_num_dims=2))
        # self.rbf_kernel = gpytorch.kernels.RBFKernel()#ard_num_dims=2)#, has_lengthscale=True)
        # self.rbf_kernel.lengthscale = 0.112
        self.rbf_kernel = gpytorch.kernels.RBFKernel()#ard_num_dims=2, has_lengthscale=True)#,
                                                     #lengthscale_constraint=gpytorch.constraints.Interval(0, 5))
        # self.rbf_kernel.lengthscale = 50

    def update_data(self, X, y):
        self.X = np.stack(X)
        self.y = np.stack(y)
        # self.X_r = X[:, 0].reshape(-1, 1)  #np.asarray( X ).reshape(-1, 1).real
        # self.X_i = X[:, 1].reshape(-1, 1)  #np.asarray( X ).reshape(-1, 1).imag
        # self.y_r = y[:, 0].reshape(-1, 1)  #np.asarray( y ).reshape(-1, 1).real
        # self.y_i = y[:, 1].reshape(-1, 1)  #np.asarray( y ).reshape(-1, 1).imag

        # if self.X_ur.shape[0] < self.num_inducing_points:  # meaning we haven't optimized points yet
        ''' While the number of timesteps is less than the first set number of inducing points, we use plain data'''
        if self.p['counter_'] < self.num_inducing_points:
            self.inducing_points = self.X.copy()
            # self.X_ur = self.X_r.copy()
            # self.X_ui = self.X_i.copy()

        # if self.X_r.shape[0] >= self.num_inducing_points:
        #     # randomly choose x,y points that we've measured from as our initial inducing points
        #     combined = np.concatenate((self.X_r, self.X_i), axis=1)
        #     indices = np.random.choice(combined.shape[0], size=self.num_inducing_points, replace=False)
        #    #print("Combined shape: %s" % str(combined.shape))
        #    #print("Indices shape: %s" % str(indices.shape))
        #    #print(indices)
        #     sample = combined[indices]
        #     self.X_ur, self.X_ui = np.split(sample, 2, axis=1)
        # else:
        #     self.X_ur = self.X_r.copy()
        #     self.X_ui = self.X_i.copy()

    def add_temp_inducing(self, new_X, new_y):
        self.X_ur = np.asarray( self.X_ur.flatten().tolist() + new_X ).reshape(-1, 1).real
        self.X_ui = np.asarray( self.X_ui.flatten().tolist() + new_X ).reshape(-1, 1).imag
        # self.X_ui = np.concatenate((self.X_ui, np.asarray(new_y).flatten()), axis=0).reshape(-1, 1)

    def random_point_samples(self):
        combined = np.concatenate((self.X_r, self.X_i), axis=1)
        indices = np.random.choice(combined.shape[0], size=self.num_inducing_points, replace=False)
        sample = combined[indices]
        self.X_ur, self.X_ui = np.split(sample, 2, axis=1)

    def optimize_params_and_inducing(self, seeds=None):
        if seeds is None:
            raise Exception("We don't have code set up for when seeds are None for the 3D version")
            # Xs = [np.asarray(self.X_r), np.asarray(self.X_i)]
            # ys = [np.asarray(self.y_r), np.asarray(self.y_i)]
            # self.random_point_samples()  # this choose a random spread of points throughout all the data points we have
            # Us = [np.asarray(self.X_ur), np.asarray(self.X_ui)]
            # theta, X_ur, X_ui = opt_main(Xs, ys, Us, list(self.theta), self.p, title=self.title)
            # theta, X_ur, X_ui = np.asarray(theta), np.asarray(X_ur), np.asarray(X_ui)
            #
            # self.X_ur = np.asarray(X_ur)
            # self.X_ui = np.asarray(X_ui)

        else:
            # Us = [seeds[:, 0].reshape(-1, 1), seeds[:, 1].reshape(-1, 1)]
            # self.X_ur = np.asarray(Us[0])
            # self.X_ui = np.asarray(Us[1])
            self.inducing_points = np.stack(seeds)

        # if seeds is None:
        #     self.random_point_samples()  # this choose a random spread of points throughout all the data points we have
        #     Us = [np.asarray(self.X_ur), np.asarray(self.X_ui)]
        # else:
        #     Us = [seeds[:, 0].reshape(-1, 1), seeds[:, 1].reshape(-1, 1)]
        #
        # theta, X_ur, X_ui = opt_main(Xs, ys, Us, list(self.theta), self.p, title=self.title)
        # theta, X_ur, X_ui = np.asarray(theta), np.asarray(X_ur), np.asarray(X_ui)
        #
        # self.X_ur = np.asarray( X_ur )
        # self.X_ui = np.asarray( X_ui )

        # self.theta = theta
        self.theta = np.asarray( [self.p['sigma_f'], self.p['length_scale']] )

    def non_param_MSE_error(self, input_list):
        ''' Compute the MSE error for the non-parametric estimation, i.e. looking at self.estimates '''
        # bound = self.p['boundary']
        # test_points = self.p['want']

        ''' Beta is the value of the wind field at each test point '''
        # beta = get_beta(test_points, bound, self.p)
        beta = self.p['test_point_beta']

        ''' Stack all estimates in a similar format to beta '''
        # wind_est = np.stack(self.estimates).T
        wind_est = np.stack(input_list).T

        ''' Find the mse of our estimate and the ground truth using Sklearn metrics MSE '''
        mse_non_param_err = mean_squared_error(beta, wind_est)
        return mse_non_param_err

    def prediction(self, X_test=None):
        '''          This is the prediction step as outlined in
            https://gpflow.readthedocs.io/en/master/notebooks/theory/SGPR_notes.html#Marginal-likelihood-bound
            We follow their choices for stability and scalability
            Calculates Lambda, m, K_uu, inv_K_uu, K_uf, K_fu, K_su, K_us, A, B, L_B, c, and the mean
        '''
        ''' ---- Build K_ss ---- '''
        # kss_time = time.time()
        if X_test is None and self.K_ss is None:
            X_test = self.p['want']
            K_ss = self.create_diff_list_and_K(X_test, X_test)
            self.K_ss = K_ss
        elif X_test is None:
            ''' when X_test is None but Kss isn't '''
            X_test = self.p['want']
            K_ss = self.K_ss
        else:
            ''' When they want K_ss according to the input '''
            K_ss = self.create_diff_list_and_K(X_test, X_test)
        ##print(f"Kss time: {time.time() - kss_time} seconds")

        # ---- Combine x and y ----
        X_u_comb = self.inducing_points  #np.concatenate((self.X_ur, self.X_ui), axis=1)
        # order inducing points by X_ui  FIXME: NOTE THAT IF SORTING OCCURS THEN OUR CURRENT EVENT TRIGGERING WON'T WORK
        # X_u_comb = X_u_comb[X_u_comb[:, -1].argsort()]

        X_comb = self.X  # np.concatenate((self.X_r, self.X_i), axis=1)

        ''' ---- Build K_uu ---- '''
        K_uu = self.create_diff_list_and_K(X_u_comb, X_u_comb)

        ''' ---- Build K_mn ---- '''
        K_fu = self.create_diff_list_and_K(X_u_comb, X_comb, jitter=False)
        K_uf = K_fu.T

        if self.id == 21:
            visualize_cov(K_uf, "Kernel of inducing points and sampled points") # I need to add all_r here from model's Xi,Xr but change to complex

        if self.id > self.p['num_part']:  # THIS MEANS IT IS THE CENTRALIZED, we set id to be 1 + num agents

            # last_vals = [ np.max(K_uf[:, -ii]) for ii in range(1, (1+self.p['num_part'])) ]  # this gets np max of each agent's last measurement
            # for lv in last_vals:  # add those last measured max values to the re cluster list to check for thresholding
            #     self.re_cluster_list.append(lv)
            #    #print(f"\n~~~~~~~~~~~ K_uf max value for most recent measured point: {lv}")
            #
            # if self.p['counter_'] >= (self.p['num_inducing_points'] - 1):
            #     # all_maxes = np.amax(K_uf, axis=0)  # gets all max values for each measured point
            #     # last_vals = all_maxes[-self.p['num_part']:]
            #     # the_rest = all_maxes[:-self.p['num_part']]
            #     # rest_min = np.min(the_rest)
            #     # if (last_vals < rest_min).any():
            #     #     self.max_cluster_bool = True
            #     last_args = [np.argmax(K_uf[:, -ii]) for ii in range(1, (1 + self.p['num_part']))]
            #     last_points = X_comb[-self.p['num_part']:, :]  # last points sampled
            #     ind_points = np.flip(X_u_comb[last_args], axis=0)  # gets us the correct order of inducing points for last two data point maxes
            #
            #     for lp, ip in zip(last_points, ind_points):
            #         dist = get_distance( (lp[0], lp[1]), (ip[0], ip[1]) )
            #         if dist > self.p['sig_radius']:
            #             self.max_cluster_bool = True
            #             break
            self.re_cluster_list.append( np.max(K_uf[:, -2]) )  # gets max of second to last column
            self.re_cluster_list.append( np.max(K_uf[:, -1]) )  # gets max of last column

        else:
            self.re_cluster_list.append(np.max(K_uf[:, -1]))  # gets max of last column

        inv_K_uu = np.linalg.inv( K_uu )

        ''' ---- Build K_su ---- '''
        K_us = self.create_diff_list_and_K(X_test, X_u_comb, jitter=False)
        K_su = K_us.T  # m x s

        Sigma = np.linalg.inv( K_uu + ((K_uf @ K_fu) / self.wind_sensor_error) )
        self.Lambda = K_uu @ Sigma @ K_uu

        ''' Loop through each column of y to get the estimate for each column '''
        self.estimates, self.all_m = [], []
        for col_idx in range(self.y.shape[1]):
            m_i = (K_uu @ Sigma @ K_uf @ self.y[:, col_idx]) / self.wind_sensor_error
            mean_i = K_su @ inv_K_uu @ m_i
            self.all_m.append(m_i.flatten())
            self.estimates.append(mean_i.flatten())
        # print("test",self.y)
        # print("allm",self.all_m)
        self.all_m = [m_col.reshape(-1, 1) for m_col in self.all_m]
        self.all_m = np.concatenate(self.all_m, axis=1)

        self.cov = K_ss - K_su @ inv_K_uu @ K_us + K_su @ inv_K_uu @ self.Lambda @ inv_K_uu @ K_us

        return self.estimates, self.cov



    ##### Predict without updating self variables
    def prediction_no_update(self,inv_K_uu, X_test,agent,Z_comb,lambda_all,m_all):
        '''          This is the prediction step as outlined in
            https://gpflow.readthedocs.io/en/master/notebooks/theory/SGPR_notes.html#Marginal-likelihood-bound
            We follow their choices for stability and scalability
            Calculates Lambda, m, K_uu, inv_K_uu, K_uf, K_fu, K_su, K_us, A, B, L_B, c, and the mean
        '''
        ''' ---- Build K_ss ---- '''
        # kss_time = time.time()
        # print("X_test",X_test.shape)
        # print(X_test)
        K_ss = self.create_diff_list_and_K(X_test, X_test)
        ##print(f"Kss time: {time.time() - kss_time} seconds")

        # print("path planner other Z", path_planning_other_Z)
        # print("agent other Z",agent.other_Z)
        # for key in agent.other_Lambda:
        #     # print("key",key)
        #     # print()
        #     if not key in path_planning_other_Z:
        #         path_planning_other_Lambda[key] = copy.deepcopy(agent.other_Lambda[key])
        #         path_planning_other_Z[key] = copy.deepcopy(agent.other_Z[key])
        #
        # # print("path planner other Z", path_planning_other_Z)
        #
        #
        # Lambda_dict = copy.deepcopy(path_planning_other_Lambda)
        # Z_dict = copy.deepcopy(path_planning_other_Z)
        # ##print("path planning lambda",Lambda_dict)
        # ##print("real lambda", agent.other_Lambda)
        #
        # keys = list(Z_dict.keys())
        # Z_comb = self.combine_dicts_with_self(Z_dict, self.inducing_points, keys)

        ''' ---- Build K_su ---- '''
        K_us = self.create_diff_list_and_K(X_test, Z_comb, jitter=False)

        K_su = K_us.T  # m x s

        # if self.Lambda.shape[0] != self.inducing_points.shape[0]:
        #     K_uu = self.create_diff_list_and_K(self.inducing_points, self.inducing_points)
        #     K_fu = self.create_diff_list_and_K(self.inducing_points, self.X, jitter=False)
        #     K_uf = K_fu.T
        #     Sigma = np.linalg.inv(K_uu + ((K_uf @ K_fu) / self.wind_sensor_error))
        #     self.Lambda = K_uu @ Sigma @ K_uu

        #
        #

        # try:
        #     K_summed = self.compute_K_summed(keys, Lambda_dict, K_ss, K_su, inv_K_uu,return_lambda = False)
        # except:
        #     for key in Lambda_dict:
        #         print("agent",key)
        #         print("other lambda", Lambda_dict[key].shape)
        #         print("other inducing",Z_dict[key])
        #     print("my lambda", self.Lambda.shape)
        #     print("my inducing points", self.inducing_points.shape)
        #     print("ind", Z_comb)
        #     print("agent", agent.other_Z)

        # print("inv_K_uu",inv_K_uu)
        # print("lambda_all",lambda_all)

        K_summed = K_su @ inv_K_uu @ lambda_all @ inv_K_uu @ K_su.T

        K_su_uu_us = K_su @ inv_K_uu @ K_us



        dec_cov = K_ss - K_su_uu_us + K_summed
        if inv_K_uu.shape[0] != m_all.shape[0]:
            print("inv_K_uu.shape[0]",inv_K_uu.shape[0])
            print("m_all.shape[0]",m_all.shape[0])
            print("TEST")
        if K_su.shape[1] != inv_K_uu.shape[0]:
            print("TEST")
        dec_mean = K_su @ inv_K_uu @ m_all

        # print("kss",K_ss.shape)
        # print("dec_cov",dec_cov.shape)
        return dec_cov,dec_mean,K_su






    def dec_prediction(self, Z_dict, m_dict, Lambda_dict, X_test=None):
        '''
            Custom Decentralized calculation of global wind-field using received messages from
            neighbor agents. Equations derived by Grant Stagg (BYU PhD Candidate), July 2021.
        '''
        ''' ---- Build K_ss ---- '''
        # kss_time = time.time()

        if X_test is None and self.K_ss is None:
            X_test = self.p['want']
            K_ss = self.create_diff_list_and_K(X_test, X_test)
            self.K_ss = K_ss
        elif X_test is None:
            ''' when X_test is None but Kss isn't '''
            X_test = self.p['want']
            K_ss = self.K_ss
        else:
            ''' When they want K_ss according to the input '''
            K_ss = self.create_diff_list_and_K(X_test, X_test)
        ##print(f"Kss time: {time.time() - kss_time} seconds")

        # Keys refer to which agent sent the information, we will save away one list of keys to maintain order
        keys = list(Z_dict.keys())

        # Combine inducing points and m values between self and all other agents, SELF on top
        Z_comb = self.combine_dicts_with_self(Z_dict, self.inducing_points, keys)
        all_m = self.combine_dicts_with_self(m_dict, self.all_m, keys)

        K_uu = self.create_diff_list_and_K(Z_comb, Z_comb)
        inv_K_uu = np.linalg.inv(K_uu)                                        # invert K_uu

        # ---- Build K_su and K_ss ----
        K_us = self.create_diff_list_and_K(X_test, Z_comb, jitter=False) #self.create_Ks_matrix(X_test, Z_comb, self.p)
        K_su = K_us.T

       #print("Z_dict",Z_dict)
       #print("inducing points",self.inducing_points)

       #print("K_su",K_su.shape)
       #print("inv_kuu",inv_K_uu.shape)

        ''' --------------------- COMPUTE MEAN FOR PREDICTIVE POSTERIOR ----------------- '''
        self.dec_means = []
        for col_idx in range(all_m.shape[1]): # loop over all the columns
            mean_i = K_su @ inv_K_uu @ all_m[:, col_idx]
            self.dec_means.append(mean_i)
            # self.dec_mean_r = K_su @ inv_K_uu @ all_m.real
            # self.dec_mean_i = K_su @ inv_K_uu @ all_m.imag

        K_summed = self.compute_K_summed(keys, Lambda_dict, K_ss, K_su, inv_K_uu)

        # Compute "normal" GP covariance term
        K_su_uu_us = K_su @ inv_K_uu @ K_us

        # Add all final decentralized covariance terms together
        # pre = K_ss - K_su_uu_us
        self.dec_cov = K_ss - K_su_uu_us + K_summed
        # if self.id == 10:
        #     self.visualize_all_3(pre.diagonal().reshape(20,20), K_summed.diagonal().reshape(20,20), self.dec_cov.diagonal().reshape(20,20), ["Nu", "K_summed", "Full Cov"])
        #    #print(f"------------TRACE PRE:  {np.trace(pre)}")
        #    #print(f"------------TRACE FULL: {np.trace(self.dec_cov)}")
        #     # --------------------- COMPUTE COV FOR PREDICTIVE POSTERIOR  -----------------
        #     x, y = [], []
        #     for bx, by in zip(self.X_r, self.X_i):
        #         x.append(self.scale(bx, 0, 50, 20))
        #         y.append(self.scale(by, 0, 50, 20))
        #
        #     plt.scatter(x, y, label="X_r and X_i")
        #     x, y = [], []
        #     for bx, by in zip(self.X_ur, self.X_ui):
        #         x.append(self.scale(bx, 0, 50, 20))
        #         y.append(self.scale(by, 0, 50, 20))
        #     plt.scatter(x, y, label="X_ur and X_ui", color='m')
        #     plt.xlim(0, 20)
        #     plt.ylim(0, 20)
        #     plt.legend()
        #     plt.show()
        #     ##print("fin")

        return self.dec_means, self.dec_cov

    def compute_K_summed(self, keys, Lambda_dict, K_ss, K_su, inv_K_uu, return_lambda = False):
        # --------------------- COMPUTE COV FOR PREDICTIVE POSTERIOR  -----------------
        # Compute nested sums i.e. this is where the extra terms come in from the received Lambda's
        all_lambdas = [self.Lambda]  # Combine all Lambdas together in correct order
        lambda_temp = scipy.linalg.block_diag(self.Lambda)
        for key in keys:
            lambda_temp = scipy.linalg.block_diag(lambda_temp,Lambda_dict[key])
            # all_lambdas.append(Lambda_dict[key])

        K_summed = np.zeros(K_ss.shape)
        # ui_running = 0
        # ui_idx_counter = 0
        # for ii, lambda_ in enumerate(all_lambdas):
        #    #print("K_su",K_su.shape)
        #     combined = np.zeros((K_su.shape[0], lambda_.shape[0]))
        #     uj_idx_counter = 0
        #     uj_running = 0
        #     for jj, lamb in enumerate(all_lambdas):
        #         K_s_uj = K_su[:, uj_idx_counter:uj_idx_counter + lamb.shape[0]]
        #         B_uj_ui = inv_K_uu[uj_idx_counter:uj_idx_counter + lamb.shape[0],
        #                   ui_idx_counter:ui_idx_counter + lambda_.shape[0]]
        #
        #           combined = np.add(combined, (K_s_uj @ B_uj_ui))
        #
        #         uj_running += lamb.shape[0]
        #         uj_idx_counter = uj_running
        #
        #     ui_running += lambda_.shape[0]
        #     ui_idx_counter = ui_running
        #    #print("combined",combined.shape)
        #    #print("lambda_",lambda_.shape)
        #     inner_sum = combined @ lambda_ @ combined.T
        #     K_summed = np.add(K_summed, inner_sum)
        ##print(lambda_temp)

        #FIXME: this is a quick fix, does not fix the real issue
        if K_su.shape[1] != lambda_temp.shape[0]:
            lambda_temp = lambda_temp[:-1,:-1]
        K_summed = K_su @ inv_K_uu @ lambda_temp @ inv_K_uu @ K_su.T

        if return_lambda:
            return K_summed,lambda_temp

        return K_summed

    def create_diff_list_and_K(self, left, right, jitter=True):
        '''
            Takes in a left and right numpy matrix that are both of the format
            entries x dims. They must have the same number of columns for this
            method to work. Once the difference list is created the difference
            list is passed to the kernel method determined by the user. This
            method can handle any number of spatial dimensions i.e. 2D or 3D
        '''
        ''' Create a list of the differences between each column and themselves (pairwise) '''
        diff_lst = [left[:, i][np.newaxis, :] - right[:, i][:, np.newaxis] for i in range(left.shape[1])]
        ''' perform the kernel on the difference list '''
        if jitter:
            K = self.p['kernel'](diff_lst, self.p['sigma_f'],self.p['length_scale']) + self.jitter(left.shape[0])
        else:
            K = self.p['kernel'](diff_lst, self.p['sigma_f'],self.p['length_scale'])
        return K

    def scale(self, val, minn, maxx, scale_val):
        return (((val - minn) / (maxx - minn)) * scale_val)

    def visualize_all_3(self, mat1, mat2, mat3, descr):
        '''
        Used code from https://juanitorduz.github.io/gaussian_process_reg/
        '''
        sns.set_style(
            style='darkgrid',
            rc={'axes.facecolor': '.9', 'grid.color': '.8'})
        sns.set_palette(palette='deep')
        fig, ax = plt.subplots(nrows=1, ncols=3, figsize=(16, 4))

        sns.heatmap(data=mat1, cmap='Blues', ax=ax[0])
        sns.heatmap(data=mat2, cmap='Blues', ax=ax[1])
        sns.heatmap(data=mat3, cmap='Blues', ax=ax[2])
        ax[0].set(title=descr[0])
        ax[1].set(title=descr[1])
        ax[2].set(title=descr[2])
        ax[0].invert_yaxis()
        ax[1].invert_yaxis()
        ax[2].invert_yaxis()
        plt.show()

    def visualize(self, input_mat, descr):
        '''
        Used code from https://juanitorduz.github.io/gaussian_process_reg/
        '''
        sns.set_style(
            style='darkgrid',
            rc={'axes.facecolor': '.9', 'grid.color': '.8'})
        sns.set_palette(palette='deep')
        fig, ax = plt.subplots(figsize=(10, 8))

        sns.heatmap(data=input_mat, cmap='Blues', ax=ax)
        ax.set(title=descr)
        ax.invert_yaxis()
        plt.show()

    def combine_dicts_with_self(self, dict, self_in, keys):
        '''
            Dict comes in with a key value that is an integer representing the agent's ID that
            sent information. The dict value is a num_inducing_points x spatial_dims np array
            that represents all the inducing points for that agent. The keys are a list of the
            agents in order so we can ensure order is maintained because we aren't guaranteed
            ordder to be maintained when accessing a dictionary, we return the stacked np array
            of dictionary values and the current agent's inducing points on the very top of that
            stacked np array
        '''
        all_dict_values = [self_in]
        for key in keys:
            all_dict_values.append(dict[key])
        stack_dict_values = np.concatenate(all_dict_values, axis=0)
        ##print("stack_dict_values",stack_dict_values.shape)
        return stack_dict_values

    def stack_dicts(self, dict, complex_in, keys):
        form = []
        for key in keys:
            form += dict[key]
        stacked = np.asarray(form).reshape(-1, 1)
        combined = np.concatenate((complex_in, stacked), axis=0)
        return combined
        # form = []
        # for key in keys:
        #     form.append( dict[key] )
        # stacked = np.stack( form ).reshape(-1, 1)
        # combined = np.concatenate((complex_in, stacked), axis=0)
        # return combined

    # ------------------------------------------------- KERNELS --------------------------------------------------------
    def create_Ks_matrix(self, wind, want, p):
        if p['vectorize_kernel']:
            a = want[:, 0]
            b = wind[:, 0]
            ab_diff = a[np.newaxis, :] - b[:, np.newaxis]

            c = want[:, 1]
            d = wind[:, 1]
            cd_diff = c[np.newaxis, :] - d[:, np.newaxis]
            vec_Ks = self.vec_laplace_kernel(ab_diff, cd_diff, p)

            return vec_Ks
        else:
            Ks = [p['kernel'](want[:, 0], wind[i][0], want[:, 1], wind[i][1], p) for i in range(wind.shape[0])]
            Ks = np.stack(Ks)
            return Ks

    def laplace_kernel(self, real_left, real_right, imag_left, imag_right, p):
        '''
        Implementation of the Laplacian Kernel Function (very similar to SE kernel except uses L1 Norm and no 1/2)
        '''
        k = p['sigma_f'] * (np.exp(-p['length_scale'] * np.abs(np.sqrt((real_left - real_right) ** 2 + (
                imag_left - imag_right) ** 2))))
        return k

    def vec_laplace_kernel(self, reals, imags, p):
        '''
        Vectorized implementation of the Laplacian Kernel Function (very similar to SE kernel except uses L1 Norm and no 1/2)
        '''
        k = p['sigma_f'] * (np.exp(-p['length_scale'] * np.abs(self.f(reals, imags))))
        # we put a stop gradient around the square root because it's not differentiable, jax treats as identity
        return k

    def f(self, x, y):
        return np.sqrt((x) ** 2 + (y) ** 2)

    def vectorized(self, both, p):
        reals = both[:, 0]
        imags = both[:, 1]
        r_diff = reals[np.newaxis, :] - reals[:, np.newaxis]
        i_diff = imags[np.newaxis, :] - imags[:, np.newaxis]
        vec_K_GPR = self.vec_laplace_kernel(r_diff, i_diff, p)
        return vec_K_GPR
    # ------------------------------------------------- KERNELS --------------------------------------------------------

    def jitter(self, d, value=1e-6):
        return np.eye(d) * value

    def softplus(self, X):  # this is a smoothed version of ReLu
        return np.log(1 + np.exp(X))

    def softplus_inv(self, X):
        return np.log(np.exp(X) - 1)

    def pack_params(self, theta, X_u):
        return np.concatenate([self.softplus_inv(theta), X_u.ravel()])

    def unpack_params(self, params):
        return self.softplus(params[:2]), np.array(params[2:].reshape(-1, 1))













    # def prediction(self, X_test=None):
    #     '''
    #         This is the prediction step as outlined in
    #         https://gpflow.readthedocs.io/en/master/notebooks/theory/SGPR_notes.html#Marginal-likelihood-bound
    #         We follow their choices for stability and scalability
    #         Calculates Lambda, m, K_uu, inv_K_uu, K_uf, K_fu, K_su, K_us, A, B, L_B, c, and the mean
    #     '''
    #     if X_test is None:
    #         X_test = self.p['want']
    #
    #     Xs = [self.X_r, self.X_i]
    #     ys = [self.y_r, self.y_i]
    #     Us = [self.X_ur, self.X_ui]
    #     thetas = [self.theta_r, self.theta_i]
    #
    #     means, covs = [], []
    #
    #     for i, (X, y, X_u, theta) in enumerate(zip(Xs, ys, Us, thetas)):
    #         # theta = [0.1, 1]
    #
    #         # ------ Kernel Calculations ------
    #         K_uu = self.kernel( X_u, X_u, theta ) + self.jitter(X_u.shape[0])  # m x m
    #         L_u = np.linalg.cholesky(K_uu)
    #         assert np.allclose( K_uu, (L_u @ L_u.T) )
    #
    #         K_uf = self.kernel( X_u, X, theta )  # m x n
    #         K_fu = K_uf.T
    #
    #         x_test_points = X_test[:, i].reshape(-1, 1)
    #         K_su = self.kernel( x_test_points, X_u, theta )  # s x m
    #         K_us = K_su.T
    #
    #         K_ss = self.kernel( x_test_points, x_test_points, theta )
    #         # ------ Kernel Calculations ------
    #
    #
    #
    #
    #         A = scipy.linalg.solve_triangular(L_u, K_uf, lower=True) / self.wind_sensor_error
    #         # assert np.allclose( A.T @ A, K_fu @ np.linalg.inv(K_uu) @ K_uf )
    #         # assert np.allclose( A.T, K_fu @ np.linalg.inv(L_u.T) )
    #         # assert np.allclose( A, np.linalg.inv(L_u) @ K_uf )
    #
    #         AAT = A @ A.T                       # m x m
    #         B = np.eye(X_u.shape[0]) + AAT     # m x m
    #         LB = np.linalg.cholesky(B)         # m x m
    #         c = scipy.linalg.solve_triangular(LB, A.dot(y), lower=True) / self.wind_sensor_error  # m x 1
    #
    #         # --------------------------------------------- MEAN -------------------------------------------------------
    #         curr_mean = K_su @ np.linalg.inv(L_u).T.dot(np.linalg.inv(LB).T.dot(c))
    #         # quick_mean = K_su @ (scipy.linalg.solve_triangular(L_u.T, scipy.linalg.solve_triangular(LB.T, c, lower=True), lower=True))
    #         # iLB = np.linalg.cholesky(LB)
    #         # tester = scipy.linalg.solve_triangular(iLB.T, scipy.linalg.solve_triangular(iLB, c, lower=True), lower=True)
    #         ##print(np.allclose(iLB, np.linalg.inv(LB).T.dot(c)))
    #         means.append( curr_mean )
    #
    #         # TESTING
    #
    #         # precision = (1.0 / self.wind_sensor_error ** 2)
    #         # K_mm = kernel(X_u, X_u, theta) + jitter(X_u.shape[0])
    #         # K_mm_inv = np.linalg.inv(K_mm)
    #         # K_nm = kernel(X, X_u, theta)
    #         # K_mn = K_nm.T
    #         # Sigma = np.linalg.inv(K_mm + precision * K_mn @ K_nm)
    #         # mu_m = precision * (K_mm @ Sigma @ K_mn).dot(y)
    #         #
    #         # assert np.allclose(K_mm_inv.dot(mu_m), np.linalg.inv(L_u).T.dot(np.linalg.inv(LB).T.dot(c)))
    #         # assert np.allclose( K_su @ K_mm_inv.dot(mu_m), K_su @ np.linalg.inv(L_u).T.dot(np.linalg.inv(LB).T.dot(c)))
    #
    #         # TESTING
    #
    #         # --------------------------------------------- MEAN -------------------------------------------------------
    #
    #
    #         # --------------------------------------------- COV --------------------------------------------------------
    #         inner_B = (np.eye(B.shape[0]) - np.linalg.inv(B))
    #         inv_L = np.linalg.inv(L_u)
    #         temp_cov = K_su @ inv_L @ inner_B @ inv_L @ K_us
    #         final_cov = K_ss - temp_cov
    #         covs.append( final_cov )
    #         # --------------------------------------------- COV --------------------------------------------------------
    #
    #     # self.mean_r = means[0]  # don't flatten for test dataset
    #     # self.mean_i = means[1]
    #     self.mean_r = means[0].flatten()
    #     self.mean_i = means[1].flatten()
    #     self.cov_r = covs[0]
    #     self.cov_i = covs[1]
    #     return self.mean_r, self.mean_i, self.cov_r, self.cov_i