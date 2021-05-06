import os
import time
import math
import copy
import random
import pickle
import numpy as np
from tqdm import tqdm
from ode import get_beta
from termcolor import colored
from utils import get_spaced_X_Y
from main import position_calculations

def create_coeffs(p):
    # TODO: check if this really resets the random seed...I don't think it does it very well
    random.seed(int(time.time()))
    np.random.seed(int(time.time()))
    coeffs_r, coeffs_i = [], []
    for _ in range(p['num_coeff_runs']):
        t_b = 7
        x1 = np.random.rand(t_b)
        x2 = np.random.rand(t_b)
        num_zero = 2
        for i in range(num_zero):
            x1[np.random.random_integers(0, t_b-1)] = 0.0
            x2[np.random.random_integers(0, t_b-1)] = 0.0

        # TODO: Experiment with this and commenting a few things out and see if agents can still travel in these coeffs
        # x1[0], x1[2], x2[3] = 0.0, 0.0, 0.0
        # x2[0] = x2[0] / 20
        # x2[1] = x2[1] / 10
        # x2[5] = 0.1 * x2[5]
        # x2[6] = 0.1 * x2[6]
        coeffs_r.append( x1 / (sum(x1) + p['flow_param_float']) )
        coeffs_i.append( x2 / (sum(x2) + p['flow_param_float']) )
        # coeffs_r.append(np.asarray([0.0, 0.3420, 0.0, 0.1405, 0.1114, 0.0271, 0.0353]))  # originals
        # coeffs_i.append(np.asarray([0.0103, 0.0476, 0.3327, 0.0, 0.2336, 0.0190, 0.0167]) ) # originals
    return coeffs_r, coeffs_i

def create_start_points_and_angles(p):
    r_points, i_points, thetas = [], [], []
    bound = p['boundary']
    for _ in range(p['num_rand_starts']):
        theta = random.randrange( 0, 360 )
        # print("Angles: %s" % str(theta))
        r_rand = random.randrange( 0, bound.real )
        i_rand = random.randrange( 0, bound.imag )
        r_points.append(r_rand)
        i_points.append(i_rand)
        thetas.append( (theta * math.pi / 180) )
    complex_points = [(r + 1j*i) for r, i in zip(r_points, i_points)]
    # print("Complex Points: \n%s" % str(complex_points))
    # print("Thetas: %s" % str(thetas))
    return complex_points, thetas

def close_to_boundary(r, p):
    threshold = 4
    x = r.real
    y = r.imag
    bound = p['boundary']
    x_bound = bound.real
    y_bound = bound.imag
    if x <= (0 + threshold):                # close to west bound
        return True, 0
    elif x >= (x_bound - threshold):        # close to east bound
        return True, 1
    elif y <= (0 + threshold):              # close to south bound
        return True, 2
    elif y >= (y_bound - threshold):        # close to north bound
        return True, 3
    else:
        return False, None

def create_data(p):
    print(colored("\n--- Creating Live Data ---\n", 'blue'))
    all_data = []
    coeffs_r, coeffs_i = create_coeffs(p)       # creates a list of coefficients that represent multiple wind-fields

    print(colored("Creating Data...\n", 'magenta'))
    for cr, ci in zip(coeffs_r, coeffs_i):
        p['a_r'] = cr
        p['a_i'] = ci

        p['num_part'] = 1
        t_span = np.asarray([i * p['time_step'] for i in range(1 + p['tune_samples'])])
        fixed_step_size = t_span[:2]
        all_r, all_z = [], []

        start_points, start_angles = create_start_points_and_angles(p)

        for iter in range(p['num_rand_starts']):
            # Run Initialization
            p['r_0'] = [ start_points[iter] ]
            p['theta_d'] = start_angles[iter]
            p['theta_0'] = [ p['theta_d'] + p['d_to_0'] ]
            p['y_0'] = [p['r_0'], p['theta_0']]
            p['y_0'] = np.asarray([item for sublist in p['y_0'] for item in sublist])  # flatten and turn to numpy array
            r_s, z_s = [], []

            for i in range(t_span.shape[0]):
            # for i in tqdm(range(t_span.shape[0]), desc="Data Simulation..."):
                # Calc Position and Gather Measurement
                theta_in = p['theta_d']
                p, r, z, theta = position_calculations(p, t_span, fixed_step_size, theta_in)
                r_s.append(r[0])
                z_s.append(z[0][0])
                bool_, which_boundary = close_to_boundary(r, p)
                if bool_: # meaning we are indeed too close to a boundary
                    if which_boundary == 0:                     # close to west bound
                        p['theta_d'] = (0 * math.pi / 180)      # pushes to opposite side of west boundary
                    elif which_boundary == 1:                   # close to east bound
                        p['theta_d'] = (180 * math.pi / 180)    # pushes to opposite side of east boundary
                    elif which_boundary == 2:                   # close to south bound
                        p['theta_d'] = (90 * math.pi / 180)     # pushes to opposite side of south boundary
                    elif which_boundary == 3:                   # close to north bound
                        p['theta_d'] = (270 * math.pi / 180)    # pushes to opposite side of north boundary

            all_r.append(r_s)
            all_z.append(z_s)

        rr = [np.stack(all_r[i]) for i in range(len(all_r))]
        zz = [np.stack(all_z[i]) for i in range(len(all_z))]

        pos_meas = [ (rr[i], zz[i]) for i in range(len(all_r)) ] # combines each run into a tuple
        # pos_meas = (rr, zz)  # combines each run into a tuple

        # Get Actual Wind-Field Values at Test Points
        bound = p['boundary']
        [X, Y] = get_spaced_X_Y(p)
        beta = get_beta(X + Y * 1j, bound, p).reshape(X.shape)

        field = ( p['a_r'], p['a_i'], beta )

        data = [field, pos_meas]

        all_data.append(data)
    # Save Data to file
    path = p['tune_data_dir']
    file = path + p['tune_data_file']
    if not(os.path.isdir(path)):
        os.mkdir(path)
    with open(file, "wb") as f:
        pickle.dump(all_data, f) # pickle the data
    return all_data


def collect_data(p):
    path = p['tune_data_dir']
    print("Directory for data: %s" % str(path))
    file = path + p['tune_data_file']
    if os.path.isdir(path) and os.path.isfile(file) and not(p['overwrite_tune_data']):
        print(colored("\n--- Loading Data ---\n", 'blue'))
        with open(file, "rb") as f:
            data = pickle.load(f) # unpickle the data
        return data
    else:
        print("** Directory or File does not exist! Creating data in the desired directory! **")
        return create_data(p)