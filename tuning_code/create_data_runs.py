import os
import time
import random
import numpy as np
from termcolor import colored
from main import position_calculations

def create_coeffs(p):
    # TODO: check if this really resets the random seed...I don't think it does it very well
    random.seed(int(time.time()))
    np.random.seed(int(time.time()))
    coeffs_r, coeffs_i = [], []
    for _ in range(p['num_coeff_runs']):
        x1 = np.random.rand(7)
        x2 = np.random.rand(7)
        x1[0], x1[2], x2[3] = 0.0, 0.0, 0.0
        x2[0] = x2[0] / 20
        x2[1] = x2[1] / 10
        x2[5] = 0.1 * x2[5]
        x2[6] = 0.1 * x2[6]
        coeffs_r.append( x1 / (sum(x1) + p['flow_param_float']) )
        coeffs_i.append( x2 / (sum(x2) + p['flow_param_float']) )
    return coeffs_r, coeffs_i


def create_data(p):
    print(colored("\n--- Creating Live Data ---\n", 'blue'))

    path = p['tune_data_dir']
    if os.path.isdir(path):
        raise Exception("** Cannot Create New Data in Existing Directory **")

    t_span = np.asarray([i * p['time_step'] for i in range(1 + p['num_samples'])])
    fixed_step_size = t_span[:2]
    all_r, all_z = [], []
    coeffs_r, coeffs_i = create_coeffs(p)       # creates a list of coefficients that represent multiple wind-fields

    print("Loop %s Times" % str(t_span.shape[0]))
    for i in range(t_span.shape[0]):
        print("Iteration value: %s" % str(i))
        theta_in = p['theta_d']
        p, r, z, theta = position_calculations(p, t_span, fixed_step_size, theta_in)

        all_r.append(r)
        all_z.append(z)
        # save off the position and wind measurement in a vector
        p['measurements'] = np.asarray([r.real.transpose(), r.imag.transpose(), z.real, z.imag], dtype=object)


def load_data(p):
    path = p['tune_data_dir']
    print("Directory to load data from: %s" % str(path))
    if os.path.isdir(path):
        print(colored("\n--- Loading Data ---\n", 'blue'))
        for filename in os.listdir(path):
            print("Filename: %s" % str(filename))
        print("Length of files in dir: %s" % str(len(os.listdir(path))))
        return None
    else:
        print("** Directory does not exist! Creating data in the desired directory! **")
        return create_data(p)