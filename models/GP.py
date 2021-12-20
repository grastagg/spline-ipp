import numpy as np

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


    def Exact_GP_Calculation(self):
        '''
            Exact GPR calculation, utilizes all positions and measured values at those
            positions, uses a predetermined kernel function, and returns a list of all
            the estimates for each spatial dimension, and the covariance of those estimates
        '''
        sensor_err = self.p['wind_sensor_error']  # user defined sensor error

        if len(self.all_measurements) <= 1:  # must have more than one measurement
            return [0 for _ in range(self.p["num_spatial_dims"])], np.zeros(self.p['want'].shape)

        K_GPR = self.create_K_GPR_matrix()

        return None, None

    def create_K_GPR_matrix(self):
        return None
        # if p['vectorize_kernel']:
        #     reals = wind[:, 0]
        #     imags = wind[:, 1]
        #     r_diff = reals[np.newaxis, :] - reals[:, np.newaxis]
        #     i_diff = imags[np.newaxis, :] - imags[:, np.newaxis]
        #     vec_K_GPR = vec_laplace_kernel(r_diff, i_diff, p)
        #     return vec_K_GPR
        # else:
        #     K_GPR = []
        #     for i in range(wind.shape[0]):
        #         row = [p['kernel'](wind[i][0], wind[j][0], wind[i][1], wind[j][1], p) for j in range(wind.shape[0])]
        #         K_GPR.append(row)
        #     K_GPR = np.stack(K_GPR)
        #     return K_GPR