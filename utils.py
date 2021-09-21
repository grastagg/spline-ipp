import os
import copy
import math
import random
import argparse
import numpy as np
from gpr.kernels import laplace_kernel, SE_kernel, E_kernel, vec_laplace_kernel

#
# Methods for the whole file in order:
# adjust_params() - get_params() - pretty_print_params() - create_runs_dir()
# create_dir() - add_agent_dirs() - set_random_seeds()
#

def get_rand_range_complex(lower, upper):
    real = random.randrange(lower, upper)
    imag = random.randrange(lower, upper)
    return real + 1j * imag

def get_rand_3D(lower, upper):
    x = random.randrange(lower, upper)
    y = random.randrange(lower, upper)
    z = random.randrange(lower, upper)
    return (x, y, z)

def get_rand_angle_radians_3D():
    return ((random.randrange(0, 360) * math.pi / 180), (random.randrange(0, 360) * math.pi / 180))

def get_rand_angle_radians():
    return (random.randrange(0, 360) * math.pi / 180)

def adjust_params(p):
    '''
    This will compute certain values based off of given input params
    :param p: Parameters in dictionary form given by the user
    :return: returns a dictionary of the updated parameters
    '''

    # -------------- MULTI-THREADING --------------
    p['my_local_ip'] = '127.0.0.1'  # socket.gethostbyname(socket.gethostname()) # we listen on this ip
    # -------------- MULTI-THREADING --------------

    set_random_seeds(p)

    create_runs_dir(p)

    p['final_goals'] = copy.deepcopy(p['local_goal_positions'])

    if p['num_part'] == 1:
        p['theta_d'] = [0]
        p['r_0'] = [5 + 1j * 5]
        p['local_goal_positions'] = [0 + 1j * 0]
        p['final_goals'] = [0 + 1j * 0]

    if p['num_part'] == 3:
        p['theta_d'] = [ -30 * math.pi / 180, 45 * math.pi / 180, 15 * math.pi / 180 ]
        p['r_0'] = [23 + 1j*25, 25 + 1j*25, 27 + 25*1j]
        p['local_goal_positions'] = [22 + 1j*25, 25 + 1j*25, 28 + 25*1j]
        p['final_goals'] = [23 + 1j * 25, 25 + 1j * 25, 27 + 25 * 1j]

    if p['num_part'] == 4:
        p['theta_d'] = [0, 0, 0, 0]
        p['r_0'] = [0 + 1j * 0, 25 + 1j * 99, 50 + 0 * 1j, 75 + 99 * 1j]
        p['local_goal_positions'] = [0 + 1j * 0, 0 + 1j * 0, 0 + 0 * 1j, 0 + 0 * 1j]
        p['final_goals'] = [0 + 1j * 0, 0 + 1j * 0, 0 + 0 * 1j, 0 + 0 * 1j]


    if p['random_start_goal']:
        # Randomize each agents starting positions
        p['r_0'] = [get_rand_range_complex(0, p['boundary'].real) for _ in range(p['num_part'])]

        # Randomize each agents starting headings
        p['theta_d'] = [get_rand_angle_radians() for _ in range(p['num_part'])]

        # Randomize each agents starting goals
        p['local_goal_positions'] = copy.deepcopy(p['r_0'])#[get_rand_range_complex(0, p['boundary'].real) for _ in range(p['num_part'])]
        p['final_goals'] = copy.deepcopy(p['r_0'])

    if p['lawn_mower']:  # this means we will use the lawn mower path planner (creates columns for agents to follow)
        # compute the conditional independence distance
        c_d = 5  # distance in meters # TODO: stubbed conditional independence # IMPORTANT: Dr. Peterson said we don't need to do this


    p['tmp_2'] = np.linspace(0, p['boundary'].real, p['n_2'])

    p['tmp_size'] = p['tmp_2'].shape[0]

    [p['flow_x'], p['flow_y']] = np.meshgrid( p['tmp_2'], p['tmp_2'] )

    p['want'] = np.zeros( (p['tmp_size']**2, 2) )               # this is the test set data

    for i in range(p['tmp_size']):
        for j in range(p['tmp_size']):
            p['want'][ (j + (p['tmp_size'] * i)) ][0] = p['tmp_2'][j]
            p['want'][ (j + (p['tmp_size'] * i)) ][1] = p['tmp_2'][i]

    # p['distances'] = np.linalg.norm(p['want'][:, None, :] - p['want'][None, :, :], axis=-1)
    # p['k_ss'] = np.exp(-p['lambda'] * np.abs(p['distances']))
    # Save of Kernel Function
    if p['kernel'] == 'Laplace':
        p['kernel'] = laplace_kernel
    elif p['kernel'] == 'SE':
        p['kernel'] = SE_kernel
    elif p['kernel'] == 'E':
        p['kernel'] = E_kernel
    else:
        raise Warning

    w_s = p['want'].shape[0] # k_ss is the result of the kernel function on the test data

    if p['vectorize_kernel']:
        reals = p['want'][:, 0]
        imags = p['want'][:, 1]
        r_diff = reals[np.newaxis, :] - reals[:, np.newaxis]
        i_diff = imags[np.newaxis, :] - imags[:, np.newaxis]
        p['k_ss'] = vec_laplace_kernel(r_diff, i_diff, p)
    else:
        p['k_ss'] = p['kernel'](p['want'][:,0].reshape(w_s,1).transpose(), p['want'][:,0].reshape(w_s,1),
                                p['want'][:,1].reshape(w_s,1).transpose(), p['want'][:,1].reshape(w_s,1), p)


    p['theta_0'] = [ ele + p['d_to_0'] for ele in copy.deepcopy(p['theta_d']) ]     # probs need to convert these to np

    p['y_0'] = [ p['r_0'], p['theta_0'] ]
    p['y_0'] = np.asarray( [item for sublist in p['y_0'] for item in sublist] ) # flatten and turn to numpy array

    p['n'] = p['nb']**(2)+p['nb']

    p['Y_r_cen'] = np.eye( p['nb'] ) * 0.01
    p['Y_r_dec'] = np.eye( p['nb'] ) * 0.01
    p['F_r'] = np.eye(p['nb'])
    p['Q_r'] = np.eye(p['nb']) * 0.00
    p['t_hat_r_cen'] = np.zeros((p['nb'],))
    p['t_hat_r_dec'] = np.zeros((p['nb'],))

    p['Y_i_cen'] = np.eye( p['nb'] ) * 0.01
    p['Y_i_dec'] = np.eye( p['nb'] ) * 0.01
    p['F_i'] = np.eye(p['nb'])
    p['Q_i'] = np.eye(p['nb']) * 0.00
    p['t_hat_i_cen'] = np.zeros((p['nb'],))
    p['t_hat_i_dec'] = np.zeros((p['nb'],))

    t_b = p['tb']  # total number of basis vector coefficients used as ground truth
    num_zero = 2    # Number of zeros to add into the coefficient vector for simplicity
    x1 = np.random.rand( t_b )  # choose random index for a_r
    x2 = np.random.rand( t_b )  # choose another one for a_i
    for i in range(num_zero):
        x1[np.random.random_integers(0, t_b - 1)] = 0.0
        x2[np.random.random_integers(0, t_b - 1)] = 0.0
    # x1[0], x1[2], x2[3] = 0.0, 0.0, 0.0
    # x2[0] = x2[0] / 20
    # x2[1] = x2[1] / 10
    # x2[5] = 0.1 * x2[5]
    # x2[6] = 0.1 * x2[6]
    p['a_r'] = x1 / (sum(x1) + p['flow_param_float'])
    p['a_i'] = x2 / (sum(x2) + p['flow_param_float'])
    # hard code to match matlab version for rng(123)
    # p['a_r'] = np.asarray([ 0.0, 0.3420, 0.0, 0.1405, 0.1114])#, 0.0271, 0.0353 ]) # originals
    # p['a_i'] = np.asarray([ 0.0103, 0.0476, 0.3327, 0.0, 0.2336])#, 0.0190, 0.0167 ]) # originals
    # p['a_r'] = np.asarray([ 0.0, 0.2020, 0.0, 0.1005, 0.1014, 0.0271, 0.0353 ]) # lower
    # p['a_i'] = np.asarray([ 0.0103, 0.0476, 0.1327, 0.0, 0.336, 0.0190, 0.0167 ]) # lower
    # p['a_r'] = np.asarray([0.0, 0.3420, 0.0, 0.1405, 0.1114, 0.0271, 0.0353, 0.33, 0.0, 0.55, 0.1, 0.2, 0.3, 0.4, 0.5])
    # p['a_i'] = np.asarray([0.0103, 0.0476, 0.3327, 0.0, 0.2336, 0.0190, 0.0167, 0.123, 0.65, 0.0, 0.5, 0.4, 0.3, 0.2, 0.1])
    # p['a_r'] = np.asarray([0.02, 0.20, 0.0889, 0.05, 0.14, 0.71, 0.03342])
    # p['a_i'] = np.asarray([0.987, 0.0, 0.0, 0.034, 0.002336, 0.05190, 0.67])

    p['wind_field_measures'], p['wind_field_measures_res'] = np.asarray([]), np.asarray([])
    p['dec_wind_field_measures'], p['dec_wind_field_measures_res'] = np.asarray([]), np.asarray([])

    if p['3D']:  # drones work in 3D wind-field:
        p['boundary'] = (p['boundary'].real, p['boundary'].real, p['boundary'].real)  # creates cube
        if p['random_start_goal']:
            # Starting Pose
            p['r_0'] = [get_rand_3D(0, p['boundary'][0]) for _ in range(p['num_part'])]  # comes out as (x,y,z)
            p['theta_d'] = [get_rand_angle_radians_3D() for _ in range(p['num_part'])]  # comes out as (alpha, beta)
            p['local_goal_positions'] = copy.deepcopy(p['r_0'])
            p['final_goals'] = copy.deepcopy(p['r_0'])
            # Starting Pose
            # Test Points
            p['tmp_2'] = np.linspace(0, p['boundary'][0], p['n_2'])

            p['tmp_size'] = p['tmp_2'].shape[0]

            [p['flow_x'], p['flow_y'], p['flow_z']] = np.meshgrid(p['tmp_2'], p['tmp_2'], p['tmp_2'])  # outputs list of size 3, all have shape n_2 x n_2 x n_2

            p['want'] = np.zeros((p['tmp_size'] ** 3, 3))  # this is the test set data

            for i in range(p['tmp_size']):
                for j in range(p['tmp_size']):
                    for k in range(p['tmp_size']):  # not sure if this works...try graphing it next
                        computed = k + (j * p['tmp_size']) + (i * p['tmp_size']**2)
                        print(f"Computed: {computed}")
                        p['want'][computed][0] = p['tmp_2'][k]
                        p['want'][computed][1] = p['tmp_2'][j]
                        p['want'][computed][2] = p['tmp_2'][i]

        else:
            raise Exception("Have not implemented non random 3D starting positions for agents")

    return p

def get_params():
    '''
    Takes in user input regarding what parameters need to be set for this specific run
    :return: Returns a dictionary of the current params
    '''
    # PARSE ARGUMENTS
    parser = argparse.ArgumentParser()

    # COMPLEX
    parser.add_argument('--boundary', type=complex, help='Size of operating area', default=(50 + 1j*50))#(50 + 1j*50))
    parser.add_argument('--R_i', type=complex, help='??', default=(0.001 + 0.001j))#(0.001 + 0.001j))

    # INTS
    parser.add_argument('--counter_', type=int, help='Counter for number of sample timesteps', default=0)
    parser.add_argument('--n_2', type=int, help='??', default=20) #20
    parser.add_argument('--K', type=int, help='Gain Value', default=2) #2
    parser.add_argument('--num_samples', type=int, help='Number of samples', default=800)
    parser.add_argument('--nb', type=int, help='Number of estimation Basis Vectors', default=5)#5
    parser.add_argument('--tb', type=int, help='Number of groung truth Basis Vectors', default=7)#7
    parser.add_argument('--wind_field_meas_max', type=int, help='??', default=500)
    parser.add_argument('--num_potential_goals', type=int, help='Number of potential goals to find', default=5)
    parser.add_argument('--random_seed', type=int, help='Random Seed for this run', default=6787) #None #1992)
    parser.add_argument('--num_part', type=int, help='Number of particles traveling through the flow field', default=3) # 2
    parser.add_argument('--point_evaluation', type=int, help='Number of points for evaluation to solution for ode45', default=82) #41 # switching to 82 has fixed our consensus problem so far
    parser.add_argument('--intersection', type=int, help='Which covariance intersection algorithm to use 0 - 4', default=4) # can be int_trace (0), int_det (1), inv_int_trace (2), inv_int_det (3), fast_improved (4)
    parser.add_argument('--win_size', type=int, help='How many active data points used in sliding window', default=100)
    parser.add_argument('--K_points', type=int, help='Number of points to select for path plan', default=45)
    # Tune Ints
    parser.add_argument('--tune_samples', type=int, help='Number of samples', default=250)
    parser.add_argument('--num_rand_starts', type=int, help='Number of rand restarts aka num agents', default=2)
    parser.add_argument('--num_coeff_runs', type=int, help='Number of diff coeff runs', default=2) # must be even for test/train split
    # NEES Ints
    parser.add_argument('--nees_samples', type=int, help='Number of samples to be used for NEES metrics', default=-1)
    # NCI Ints
    parser.add_argument('--nci_samples', type=int, help='Number of samples to be used for NCI metrics', default=-1)
    # Sparse Ints
    parser.add_argument('--num_inducing_points', type=int, help='Number of inducing points for SGPR', default=5)
    # --------- MULTIPLEXING
    parser.add_argument('--host', type=str, help='Host for connections', default='127.0.0.1')
    parser.add_argument('--local_host', type=str, help='Host for connections', default='127.0.0.1')

    # Use this one when running on desktop
    # parser.add_argument('--ips_out', nargs='*', help='sending ips', required=False, default=['192.168.1.127',])#'192.168.1.130',])#'127.0.0.1', ])
    
    # Use this one when running tx2_01
    parser.add_argument('--ips_out', nargs='*', help='sending ips', required=False, default=['192.168.1.169',])#'192.168.1.178',])#'127.0.0.1', ])

    # Use this one when running tx2_02
    # parser.add_argument('--ips_out', nargs='*', help='sending ips', required=False, default=['192.168.1.127',])#'127.0.0.1', ])
    
    parser.add_argument('--port', type=int, help='Send port', default=44445)


    # FLOATS
    parser.add_argument('--length_scale', type=float, help='GPR Kernel Length Scale Hyper-Parameter', default=0.09)#0.00037065)#0.09 #0.018416450812058067) # may 07: 0.016782218505352706
    # may 09: 0.0199917134973488 # may 12: 0.018416450812058067 # may 13: 0.017005016187237782 # may 13: 0.017515171852692774           # SOLO May 20: 0.00034313 # SOLO May 20 Longer: 0.00037065
    parser.add_argument('--sigma_f', type=float, help='GPR Kernel Process Variance Hyper-Parameter', default=1)#0.024710213851665285) #0.002808349978205844) # longest: 0.028935679541541536 # may 07: 0.028010626689677336
    # may 09: 0.027171811490057814 # may 12: 0.024710213851665285 # may 13: 0.03003633498167997 # may 13: 0.029329409460050807
    parser.add_argument('--time_step', type=float, help='Time Step', default=0.5)
    parser.add_argument('--wind_sensor_error', type=float, help='??', default=1)  # 1
    parser.add_argument('--eith_factor', type=float, help='Increases magnitude of agents velocity vec', default=2.0)
    parser.add_argument('--flow_param_float', type=float, help='Adds to create a_i and a_r', default=0.3) #0.7 original
    parser.add_argument('--d_to_0', type=float, help='Added to desired heading to create initial heading', default=0.3)
    parser.add_argument('--message_drop_perc', type=float, help='Percent that messages will be dropped', default=-1)
    parser.add_argument('--goal_radius', type=float, help='Distance at which the agent can considered it has reached the goal position', default=3)
    parser.add_argument('--collision_radius', type=float, help='If agent positions are closer than this radius it is considered a collision', default=2)
    parser.add_argument('--obs_radius', type=float, help='Default radius for all obstacles', default=1)
    parser.add_argument('--neighbor_radius', type=float, help='Default radius neighborhoods', default=75)
    parser.add_argument('--greedy_radius', type=float, help='Radius for which greedy agents max distance', default=10)
    parser.add_argument('--cov_trace_threshold', type=float, help='Default radius neighborhoods', default=5.5)
    parser.add_argument('--visited_threshold', type=float, help='Threshold meaning a point is visted', default=0.04)
    parser.add_argument('--re_cluster_threshold', type=float, help='Threshold for triggering sparse re-clustering', default=0.6)


    # LISTS
    parser.add_argument('--theta_d', nargs='*', help='desired heading in radians', required=False,
                        default=[ -30 * math.pi / 180, 45 * math.pi / 180 ]) # original MatLab (-0.5235987, 0.785398) radians, (-30, 45) degrees
                        # default=[135 * math.pi / 180, 45 * math.pi / 180]) # good for bottoms
                        # default=[45 * math.pi / 180, 45 * math.pi / 180])
    parser.add_argument('--r_0', nargs='*', help='initial positions for each agent', required=False,
                        default=[ -0.5 + 1j * 40, -0.5 + 1j * 0.5 ]) # original MatLab
                        # default=[-0.5 + 1j * 90, -0.5 + 1j * 0.5]) # for the 100 x 100 boundary
                        # default = [49.5 + 1j * 0.5, -0.5 + 1j * 0.5]) # bottoms
                        # default=[-0.5 + 1j * 0.51, -0.5 + 1j * 0.5])
                        # default=[-0.5 + 1j * 50, -0.5 + 1j * 0])
    parser.add_argument('--created_dirs', nargs='*', help='names of dirs created', required=False, default=[])
    # parser.add_argument('--goal_positions', nargs='*', help='goal positions for each agent', required=False,
    #                     default=[ 85 + 1j * 50, 15 + 1j * 10 ]) # remember that Real is x and Imag is y in 2D # FOR LARGE 100 x 100
    parser.add_argument('--local_goal_positions', nargs='*', help='goal positions for each agent', required=False,
                        default=[4 + 1j * 35, 4 + 1j * 4])  # remember that Real is x and Imag is y in 2D
    parser.add_argument('--preset_obs', nargs='*', help='Obstacles fed into the system, (x,y) coords', required=False,
                        default=[])  # [ (25,25) ]

    # STRINGS
    parser.add_argument('--ode_function', type=str, help='Which function to use for ode45', default='particle_ode')
    parser.add_argument('--which_controller', type=str, help='Which controller to use', default='PID') # options are PID
    parser.add_argument('--which_path', type=str, help='Which path planning alg to use', default='RRT')  # options are RRT
    parser.add_argument('--decentralized_filter', type=str, help='Which function to use for parametric filter', default='dhif') # can be consensus or dhif or no_filter ## Consensus only working with 2 agents
    parser.add_argument('--kernel', type=str, help='Which Kernel function to use for GPR', default='Laplace') # can be Laplace, SE, E  --- for some reason with SE, the K_ss matrix is non PSD
    # parser.add_argument('--runs_dir', type=str, help='Directory where this run is stored',
    #                     default='/Users/tannernorton/Documents/byu/masters/thesis/repos/wind_estimation/runs/')
    parser.add_argument('--runs_dir', type=str, help='Directory where this run is stored',
                        default='/home/tannort5/repos/wind_estimation/runs/')
    parser.add_argument('--t_board_dir', type=str, help='Directory where this tensorboard runs are stored',
                        default='/home/tannort5/repos/wind_estimation/t_board/')
    # parser.add_argument('--runs_dir', type=str, help='Directory where this run is stored',
    #                     default='/home/nvidia/tannort5/wind_estimation/runs/')
    # parser.add_argument('--t_board_dir', type=str, help='Directory where this tensorboard runs are stored',
    #                     default='/home/nvidia/tannort5/wind_estimation/t_board/')
    parser.add_argument('--nees_dir', type=str, help='Directory where all nees are stored',
                        default='/Users/tannernorton/Documents/byu/masters/thesis/repos/wind_estimation/NEES/')
    parser.add_argument('--nci_dir', type=str, help='Directory where all nci are stored',
                        default='/Users/tannernorton/Documents/byu/masters/thesis/repos/wind_estimation/NCI/')
    parser.add_argument('--tune_data_dir', type=str, help='Directory where tune data is stored',
                        default='/Users/tannernorton/Documents/byu/masters/thesis/repos/wind_estimation/tuning_data/third_try/')
    parser.add_argument('--tune_data_file', type=str, help='File where tune data is stored', default='data.py')
    parser.add_argument('--run_name', type=str, help='Unique run name', default='Sept_20_3D_01')


    # BOOLS
    parser.add_argument("--print_whole_arrays", help="Whether or not to print the whole np array for params printing",
                        default=False, type=lambda x: (str(x).lower() in ['true', '1', 'yes']))
    parser.add_argument("--show_plots", help="Whether or not to show plots of the estimations",
                        default=False, type=lambda x: (str(x).lower() in ['true', '1', 'yes']))
    parser.add_argument("--save_plots", help="Whether or not to save plots of the estimations",
                        default=False, type=lambda x: (str(x).lower() in ['true', '1', 'yes']))
    parser.add_argument("--show_central_quiver", help="Whether or not to show central quiver plot only",
                        default=True, type=lambda x: (str(x).lower() in ['true', '1', 'yes']))
    parser.add_argument("--save_animations", help="Whether or not to save error animations",
                        default=False, type=lambda x: (str(x).lower() in ['true', '1', 'yes']))
    parser.add_argument("--add_noise", help="Whether or not to add noise to the measurements",
                        default=False, type=lambda x: (str(x).lower() in ['true', '1', 'yes']))
    parser.add_argument("--distributed", help="Whether or not to use distributed versions of Info_Filter and GP",
                        default=True, type=lambda x: (str(x).lower() in ['true', '1', 'yes']))
    parser.add_argument("--after_first_time_step", help="Whether or not its the first time step",
                        default=False, type=lambda x: (str(x).lower() in ['true', '1', 'yes']))
    parser.add_argument("--after_second_time_step", help="Whether or not its the second time step",
                        default=False, type=lambda x: (str(x).lower() in ['true', '1', 'yes']))
    parser.add_argument("--sliding_data_window", help="Whether or not to use a sliding window for streaming data",
                        default=False, type=lambda x: (str(x).lower() in ['true', '1', 'yes']))
    parser.add_argument("--all_intersection_algs", help="Whether or not to use simulate all intersection algorithms",
                        default=False, type=lambda x: (str(x).lower() in ['true', '1', 'yes']))
    parser.add_argument("--swapped_central", help="Orders wind_measurement matrix by blocks of agent instead of mixed",
                        default=False, type=lambda x: (str(x).lower() in ['true', '1', 'yes']))
    parser.add_argument("--stdout_to_file", help="Whether or not we should write all stdout to a file instead",
                        default=False, type=lambda x: (str(x).lower() in ['true', '1', 'yes']))
    parser.add_argument("--PID", help="Whether or not we should move towards goal states",
                        default=True, type=lambda x: (str(x).lower() in ['true', '1', 'yes']))
    parser.add_argument("--murphy_semi", help="Whether or not to use the semi-param model from murphy text book",
                        default=True, type=lambda x: (str(x).lower() in ['true', '1', 'yes']))
    parser.add_argument("--turn_off_B", help="Whether or not to turn off the B term, murphy_semi must be True",
                        default=False, type=lambda x: (str(x).lower() in ['true', '1', 'yes']))
    parser.add_argument("--use_cholesky", help="Whether or not to do cholesky decomposition instead of inversion",
                        default=True, type=lambda x: (str(x).lower() in ['true', '1', 'yes']))
    parser.add_argument("--asserts", help="Whether or not to have asserts on (more computation)",
                        default=False, type=lambda x: (str(x).lower() in ['true', '1', 'yes']))
    parser.add_argument("--pass_dhif_later", help="Whether or not to pass dhif message after semi calc",
                        default=True, type=lambda x: (str(x).lower() in ['true', '1', 'yes']))
    parser.add_argument("--overwrite_tune_data", help="Whether or not to over-write tune data",
                        default=True, type=lambda x: (str(x).lower() in ['true', '1', 'yes']))
    parser.add_argument("--random_gp_noise", help="Whether or not to use random GPR noise or fixed wind sensor noise",
                        default=False, type=lambda x: (str(x).lower() in ['true', '1', 'yes']))
    parser.add_argument("--random_start_goal", help="Whether or not starting positions & start goals are randomized",
                        default=True, type=lambda x: (str(x).lower() in ['true', '1', 'yes']))
    parser.add_argument("--save_tune_data_from_main", help="Whether or not save main data run for tuning",
                        default=False, type=lambda x: (str(x).lower() in ['true', '1', 'yes']))
    parser.add_argument("--ranked_path_planning", help="Whether or not to use ranked points in the path planning",
                        default=False, type=lambda x: (str(x).lower() in ['true', '1', 'yes']))
    parser.add_argument("--greedy_path_planning", help="Whether or not to use uncertainty greedy path planning alg",
                        default=False, type=lambda x: (str(x).lower() in ['true', '1', 'yes']))
    parser.add_argument("--random_path_planning", help="Whether or not to use random choices",
                        default=True, type=lambda x: (str(x).lower() in ['true', '1', 'yes']))
    parser.add_argument("--K_point_path_planning", help="Whether or not to choose K point method for path planning",
                        default=False, type=lambda x: (str(x).lower() in ['true', '1', 'yes']))
    parser.add_argument("--redraw_plot", help="Whether or not to have the redraw plot on",
                        default=False, type=lambda x: (str(x).lower() in ['true', '1', 'yes']))
    parser.add_argument("--vectorize_kernel", help="Whether or not to use the vectorized kernel",
                        default=True, type=lambda x: (str(x).lower() in ['true', '1', 'yes']))
    parser.add_argument("--torch_opt", help="Whether or not to use the pytorch parameter optimization for semi-SGPR",
                        default=True, type=lambda x: (str(x).lower() in ['true', '1', 'yes']))
    parser.add_argument("--re_cluster_next", help="Whether or not to do sparse re-cluster next time step",
                        default=False, type=lambda x: (str(x).lower() in ['true', '1', 'yes']))
    parser.add_argument("--save_to_t_board", help="Whether or not to save to tensor board",
                        default=False, type=lambda x: (str(x).lower() in ['true', '1', 'yes']))
    parser.add_argument("--consistency_stuff", help="Whether or not to do consistency calcs",
                        default=False, type=lambda x: (str(x).lower() in ['true', '1', 'yes']))
    parser.add_argument("--lawn_mower", help="Whether or not to do consistency calcs",
                        default=True, type=lambda x: (str(x).lower() in ['true', '1', 'yes']))
    parser.add_argument("--3D", help="Drones work and estimate in 3D wind-field instead of 2D",
                        default=False, type=lambda x: (str(x).lower() in ['true', '1', 'yes']))
    # -------------- Which models to run:
    parser.add_argument("--run_cent_param", help="Whether or not to run the centralized parametric model",
                        default=False, type=lambda x: (str(x).lower() in ['true', '1', 'yes']))
    parser.add_argument("--run_cent_gpr", help="Whether or not to run the centralized exact gpr model",
                        default=False, type=lambda x: (str(x).lower() in ['true', '1', 'yes']))
    parser.add_argument("--run_cent_semi_exact", help="Whether or not to run the centralized semi-param exact model",
                        default=False, type=lambda x: (str(x).lower() in ['true', '1', 'yes']))
    parser.add_argument("--run_cent_sgpr", help="Whether or not to run the centralized sgpr model",
                        default=False, type=lambda x: (str(x).lower() in ['true', '1', 'yes']))
    parser.add_argument("--run_cent_semi_sgpr", help="Whether or not to run the centralized semi sgpr model",
                        default=False, type=lambda x: (str(x).lower() in ['true', '1', 'yes']))
    parser.add_argument("--run_dec_param", help="Whether or not to run the decentralized parametric model",
                        default=False, type=lambda x: (str(x).lower() in ['true', '1', 'yes']))
    parser.add_argument("--run_dec_gpr", help="Whether or not to run the decentralized exact gpr model",
                        default=False, type=lambda x: (str(x).lower() in ['true', '1', 'yes']))
    parser.add_argument("--run_dec_semi_exact", help="Whether or not to run the decentralized semi-param exact model",
                        default=False, type=lambda x: (str(x).lower() in ['true', '1', 'yes']))
    parser.add_argument("--run_dec_sgpr", help="Whether or not to run the decentralized sgpr model",
                        default=True, type=lambda x: (str(x).lower() in ['true', '1', 'yes']))
    parser.add_argument("--run_dec_semi_sgpr", help="Whether or not to run the decentralized semi sgpr model",
                        default=False, type=lambda x: (str(x).lower() in ['true', '1', 'yes']))
    # -------------- MULTIPLEXING:
    parser.add_argument("--use_multiplexing", help="Whether or not to use multiplexing for testing",
                        default=False, type=lambda x: (str(x).lower() in ['true', '1', 'yes']))

    args = parser.parse_args()

    # Create Dictionary
    p = {}
    for arg in vars(args):
        p[arg] = getattr(args, arg)

    return p

def get_spaced_X_Y(p):
    bound = p['boundary']
    alen = bound.real
    alen_linspace = np.linspace(0, alen, p['n_2'])
    [X, Y] = np.meshgrid(alen_linspace, alen_linspace)
    return X, Y


def pretty_print_params(params):
    '''
    Prints the parameters in a pretty way
    :param params: Input is the dictionary containing all the current parameters
    :return: No return since we are just writing to stdout
    '''
    print("\nParameters:")
    print("{:<50} {:<25}".format('Key:', 'Value:'))
    for k, v in params.items():
        if 'numpy' in str(type(v)) and not(params['print_whole_arrays']):
            v = 'Numpy Array with shape: ' + str(v.shape)
        print("{:<50} {:<25}".format(k, str(v)))
    print()


def create_runs_dir(p):
    path = p['runs_dir'] + p['run_name']
    if os.path.isdir(path):
        print("%s Directory already exists in the runs directory!" % p['run_name'])
    else:
        print("Creating %s in runs directory!" % p['run_name'])
        os.mkdir(path)

def create_dir(dir_name, p):
    path = p['runs_dir'] + p['run_name'] + '/' + dir_name
    if os.path.isdir(path):
        print("%s Directory already exists in the runs directory!" % p['run_name'])
    else:
        os.mkdir(path)
    p['created_dirs'].append(dir_name)
    return p

def add_agent_dirs(p, agents):
    dirs = []
    dirs.append('Central')
    dirs.append('Central/Param')
    dirs.append('Central/Semi')
    dirs.append('Central/Non')
    dirs.append('Central/Param/Quiver')
    dirs.append('Central/Semi/Quiver')
    dirs.append('Central/Non/Quiver')
    dirs.append('Central/Param/Heat')
    dirs.append('Central/Semi/Heat')
    dirs.append('Central/Non/Heat')
    dirs.append('Central/Param/Error')
    dirs.append('Central/Semi/Error')
    dirs.append('Central/Non/Error')
    dirs.append('Central/Non/Simple_Quiver')
    dirs.append('Central/Sparse')
    dirs.append('Central/Semi_Sparse')
    dirs.append('Central/Sparse/Heat')
    dirs.append('Central/Semi_Sparse/Heat')
    dirs.append('Video')
    for ij in range(len(agents)):
        name_ = "Agent_" + str(ij)
        agents[ij].my_dir = name_
        rrt = name_ + '/RRT'
        unc = name_ + '/RRT/Uncertainty'
        param = name_ + '/Param'
        semi = name_ + '/Semi'
        non = name_ + '/Non'
        sparse = name_ + '/Sparse'
        p_quiv = name_ + '/Param/Quiver'
        s_quiv = name_ + '/Semi/Quiver'
        n_quiv = name_ + '/Non/Quiver'
        p_heat = name_ + '/Param/Heat'
        s_heat = name_ + '/Semi/Heat'
        n_heat = name_ + '/Non/Heat'
        p_err = name_ + '/Param/Error'
        s_err = name_ + '/Semi/Error'
        n_err = name_ + '/Non/Error'
        sp_ind = name_ + '/Sparse/Inducing'
        dirs.append(name_)
        dirs.append(rrt)
        dirs.append(unc)
        dirs.append(param)
        dirs.append(semi)
        dirs.append(non)
        dirs.append(sparse)
        dirs.append(p_quiv)
        dirs.append(s_quiv)
        dirs.append(n_quiv)
        dirs.append(p_heat)
        dirs.append(s_heat)
        dirs.append(n_heat)
        dirs.append(p_err)
        dirs.append(s_err)
        dirs.append(n_err)
        dirs.append(sp_ind)
    for d in dirs:
        p = create_dir(d, p)
    return p, agents


def set_random_seeds( p ):
    '''
    Sets the seed for all our libraries
    :param p: Input is the dictionary containing all the current parameters
    :return: returns nothing because it is just setting the seed for all the libraries we are using
    '''
    if p['random_seed'] is None:
        return
    random.seed(p["random_seed"])
    np.random.seed(p["random_seed"])
