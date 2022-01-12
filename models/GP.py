import numpy as np
from ode import get_beta
from sklearn.metrics import mean_squared_error

'''
    This file contains the parent class GP. Every other model
    inherits from this parent class. The parent member variables
    will be:
        var1:
        var2:
        ...
        varN:
'''
class GP:
    def __init__(self, name, kernel_func, p):
        self.p = p
        self.name = name
        self.kernel = kernel_func
        self.initial_position, self.initial_heading, self.current_error = None, None, None
        self.current_position, self.current_heading, self.trace = None, None, None
        self.current_estimate, self.current_cov, self.current_measurement = None, None, None
        self.all_positions, self.all_headings, self.all_errors, self.all_times = [], [], [], []
        self.all_traces, self.all_measurements = [], []
        self.np_positions, self.np_measurements = None, None
        self.estimates, self.cov = None, None

    def Exact_GP_Calculation(self):
        '''
            Exact GPR calculation, utilizes all positions and measured values at those
            positions, uses a predetermined kernel function, and returns a list of all
            the estimates for each spatial dimension, and the covariance of those estimates
        '''
        sensor_err = self.p['wind_sensor_error']  # user defined sensor error

        ''' Return zeros if there is only one measurement being considered '''
        assert len(self.all_measurements) > 0
        if len(self.all_measurements) == 1 and self.all_measurements[0].shape[0] <= 1:
            zero_est = [np.zeros(self.p['want'].shape[0], 1) for _ in range(self.p['num_spatial_dims'])]
            zero_cov = np.zeros(self.p['k_ss'].shape)
            return zero_est, zero_cov
            #return [0 for _ in range(self.p["num_spatial_dims"])], np.zeros(self.p['want'].shape)  # returns zeros of correct shape

        ''' Create the K and K_star matrices...note that K_ss has already been created in utils.py '''
        K = self.create_K_matrix()
        K_s = self.create_K_s_matrix()

        ''' Determine which equations should be used to solve for the mean and covariance '''
        if self.p['use_cholesky']:
            estimates, cov = self.GPR_cholesky(K, K_s, sensor_err)
        else:  # use the normal vanilla exact GPR equations
            estimates, cov = self.GPR_vanilla(K, K_s, sensor_err)
        return estimates, cov

    def create_K_matrix(self):
        ''' Create the K matrix for the GPR calculation, can handle any number of spatial dims '''
        ''' Columns are put into a list of columns '''
        pos_columns = [ self.np_positions[:, i] for i in range(self.np_positions.shape[1])]

        ''' Create a list of the differences between each column and themselves (pairwise) '''
        diff_lst = [ col[np.newaxis, :] - col[:, np.newaxis] for col in pos_columns ]

        ''' perform the kernel on the difference list '''
        vec_K_GPR = self.p['kernel'](diff_lst, self.p)
        return vec_K_GPR

    def create_K_s_matrix(self):
        ''' Create the K_star matrix for GPR calculation, can handle any number of spatial dims '''
        ''' Columns are put into a list of columns '''
        pos_columns = [self.np_positions[:, i] for i in range(self.np_positions.shape[1])]

        ''' Create a list of the differences between each position column and want (star) column (pairwise) '''
        c_s = len(pos_columns)
        diffs = [self.p['want'][:, i][np.newaxis, :] - pos_columns[i][:, np.newaxis] for i in range(c_s)]

        ''' perform the kernel on the difference list '''
        vec_Ks = self.p['kernel'](diffs, self.p)

        return vec_Ks

    def GPR_cholesky(self, K, K_fs, sensor_err):
        ''' Calculate the mean and cov of the GP using a Cholesky decomposition and solving '''
        ''' Decompose K into a triangular matrix '''
        L = np.linalg.cholesky((K + sensor_err * np.eye(K.shape[0])))

        ''' Store the mean estimate of each dimension in a list '''
        estimates = []
        for i in range(self.np_measurements.shape[1]):
           alpha = np.linalg.solve(L.transpose(), np.linalg.solve(L, self.np_measurements[:, i]))
           estimate = K_fs.T @ alpha
           estimates.append(estimate)

        ''' Calculate the covariance '''
        v = np.linalg.solve(L, K_fs)
        cov = self.p['k_ss'] - (v.T @ v)

        ''' Return the mean in each spatial dimension (estimates) and the covariance '''
        return estimates, cov

    def GPR_vanilla(self, K, K_fs, sensor_err):
        '''
            Calculate the mean and cov of the GP using the traditional equations
            mean = K_s.T * (K + sigma*I)^-1 * y
            cov = K_ss - K_s.T @ (K + sigma*I)^-1 @ K_s
        '''
        inv_K = np.linalg.inv((K + sensor_err * np.eye(K.shape[0])))

        ''' Store the mean estimate of each dimension in a list '''
        estimates = [K_fs.T @ inv_K @ self.np_measurements[:, i] for i in range(self.np_measurements.shape[1])]

        ''' Calculate the covariance '''
        cov = self.p['k_ss'] - K_fs.T @ inv_K @ K_fs

        ''' Return the mean in each spatial dimension (estimates) and the covariance '''
        return estimates, cov

    def calculate_error(self, error_type='non_param'):
        if error_type == 'non_param':
            error_ = self.non_param_MSE_error()
        else:
            raise Exception("Other error methods not supported right now, Dec. 2021")
        self.current_error = error_
        self.all_errors.append(self.current_error)

    def non_param_MSE_error(self):
        ''' Compute the MSE error for the non-parametric estimation, i.e. looking at self.estimates '''
        bound = self.p['boundary']
        test_points = self.p['want']

        ''' Beta is the value of the wind field at each test point '''
        beta = get_beta(test_points, bound, self.p)

        ''' Stack all estimates in a similar format to beta '''
        wind_est = np.stack(self.estimates).T

        ''' Find the mse of our estimate and the ground truth using Sklearn metrics MSE '''
        mse_non_param_err = mean_squared_error(beta, wind_est)
        return mse_non_param_err

    def get_pos_and_meas_as_np(self):
        '''
            This will do a vstack on both all_positions and all_measurements such that
            we can get out the positions and measurements in a agent agnostic shape/form
        '''
        stacked_pos = np.stack(self.all_positions)
        stacked_meas = np.vstack(self.all_measurements)  # stack measurements, its in good form just needs to be stacked

        p_dim_per_col, m_dim_per_col = [], []
        for p in stacked_pos:  # loop through the rows of each pos array to grab each agent's info and stack it
            for i in range(self.p['num_part']):
                i_min = i * self.p['num_spatial_dims']
                i_max = i * self.p['num_spatial_dims'] + self.p['num_spatial_dims']
                p_dim_per_col.append( p[i_min:i_max] )
        return np.vstack(p_dim_per_col), stacked_meas


    def create_K_generic(self, positions):
        ''' Create the generic K matrix for the GPR calculation, can handle any number of spatial dims '''
        ''' Columns are put into a list of columns '''
        pos_columns = [ positions[:, i] for i in range(positions.shape[1])]

        ''' Create a list of the differences between each column and themselves (pairwise) '''
        diff_lst = [ col[np.newaxis, :] - col[:, np.newaxis] for col in pos_columns ]

        ''' perform the kernel on the difference list '''
        vec_K_GPR = self.p['kernel'](diff_lst, self.p)
        return vec_K_GPR

    def create_K_s_generic(self, positions):
        ''' Create the K_star matrix for GPR calculation, can handle any number of spatial dims '''
        ''' Columns are put into a list of columns '''
        pos_columns = [positions[:, i] for i in range(positions.shape[1])]

        ''' Create a list of the differences between each position column and want (star) column (pairwise) '''
        c_s = len(pos_columns)
        diffs = [self.p['want'][:, i][np.newaxis, :] - pos_columns[i][:, np.newaxis] for i in range(c_s)]

        ''' perform the kernel on the difference list '''
        vec_Ks = self.p['kernel'](diffs, self.p)

        return vec_Ks
