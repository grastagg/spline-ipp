import os
            # cProfile.run('main(p)','stats')
import copy
import math
import random
import argparse
import datetime
from re import I
import numpy as np
# from spline_ipp.gpr.kernels import laplace_kernel, SE_kernel, E_kernel, vec_laplace_kernel, unbound_vec_laplace_kernel,shorter_unbound_vec_laplace_kernel
# from gpr.kernels import laplace_kernel, SE_kernel, E_kernel, vec_laplace_kernel, unbound_vec_laplace_kernel,shorter_unbound_vec_laplace_kernel
from termcolor import colored

def make_directory_and_sub(dir, num_part):
    runs_list = ['/spline','/greedy','/lawn_mower']
    save_list = ['/f1','/percent_correct','/dist','/time']
    print(dir)
    try:
        os.mkdir(dir)
    except:
        print(colored('run directory already exists','red',attrs=['blink']))
        
    for run in runs_list:
        try:
            os.mkdir(dir + run)
        except:
            pass
        for sav in save_list:
            try:
                os.mkdir(dir+run+sav)
            except:
                pass
            if sav == '/time':
                for i in range(num_part):
                    try:
                        os.mkdir(dir+run+sav+'/agent_' + str(i))
                    except:
                        pass
                    

            
def make_hardware_directory(dir):
    con_list = ['pos','v','u']
    meas_save_list = ['/measurements/', '/inducing_points']
    print("MAKING HARDWARE DIRECTORY")
    print(dir)
    try:
        os.mkdir(dir + '/hardware/')
    except:
        pass
    for i in range(2):
        try:
            os.mkdir(dir + '/hardware/agent_'+str(i)+'/')
        except:
            pass
        try:
            os.mkdir(dir + '/hardware/agent_'+str(i)+'/constraints/')
        except:
            pass
        for con in con_list:
            try:
                os.mkdir(dir + '/hardware/agent_'+str(i)+'/constraints/' + con + '/')
            except:
                pass
        for sav in meas_save_list:
            try:
                os.mkdir(dir + '/hardware/agent_'+str(i)+sav)
            except:
                pass
            

    
def adjust_params(p):
    if p['ground_truth_run']:
        p['path_planner'] = 'lawn_mower'
        p['time_step_measurement'] = 0.3
        p['num_part'] = 1
        p['max_turn_rate'] = 3
        p['num_iterations'] = 2000

    if p['is_hardware_test']:
        from spline_ipp.gpr.kernels import laplace_kernel, SE_kernel, E_kernel, vec_laplace_kernel, unbound_vec_laplace_kernel,shorter_unbound_vec_laplace_kernel
    else:
        from gpr.kernels import laplace_kernel, SE_kernel, E_kernel, vec_laplace_kernel, unbound_vec_laplace_kernel,shorter_unbound_vec_laplace_kernel
    '''
    This will compute certain values based off of given input params
    :param p: Parameters in dictionary form given by the user
    :return: returns a dictionary of the updated parameters
    '''

    # -------------- PATH-PLANNING --------------
    if p['path_planner'] == "lawn_mower":
        p['lawn_mower'] = True
    elif p['path_planner'] == "spline_no_waypoints":
        p['spline_ipp'] = True
        p['spline_waypoints'] = False
    elif p['path_planner'] == "spline_with_waypoints":
        p['spline_ipp'] = True
        p['spline_waypoints'] =True
    elif p['path_planner'] == "greedy":
        p['greedy'] = True

    tmp_dir = p['runs_dir'] + p['run_directory_name'] 
    make_directory_and_sub(tmp_dir, p['num_part'])

    if p['is_hardware_test']:
        make_hardware_directory(tmp_dir)




    set_random_seeds(p)


    # ----------------INITIAL-POSITION-AND_HEADING------------
    p['r_0'] =2 * np.ones(p['num_spatial_dims'] * p['num_part'])
    p['theta_d'] = (45 * np.pi / 180.0)*np.ones(p['num_part'])

    p['tmp_2'] = np.linspace(0, p['boundary'], p['n_2'])

    p['tmp_size'] = p['tmp_2'].shape[0]
    #p['tmp_sizes'] = [dim.shape[0] for dim in p['tmp_dims']]
    # p['flows'] = np.meshgrid(*(dim for i, dim in enumerate(p['tmp_dims'])))  # if i < 3))  # this creates a meshgrid for all our spatial input dimensions
    # tup = tuple([flow.reshape(p['n_2']**len(p['dim_sizes']), 1) for i, flow in enumerate(p['flows'])])
    # p['want'] = np.concatenate(tup, axis=1)

    if p['num_spatial_dims'] == 2:
        [p['flow_x'], p['flow_y']] = np.meshgrid( p['tmp_2'], p['tmp_2'] )
        p['want'] = np.concatenate((p['flow_x'].reshape(p['n_2']**2, 1), p['flow_y'].reshape(p['n_2']**2, 1)), axis=1)
    elif p['num_spatial_dims'] == 3:
        [p['flow_x'], p['flow_y'], p['flow_z']] = np.meshgrid(p['tmp_2'], p['tmp_2'], p['tmp_2'])
        p['want'] = np.concatenate((p['flow_x'].reshape(p['n_2'] ** 3, 1), p['flow_y'].reshape(p['n_2'] ** 3, 1),
                                    p['flow_z'].reshape(p['n_2'] ** 3, 1)), axis=1)
    else:
        raise Exception("Cannot handle this number of dims for flows")

    p['want'] = np.zeros( (p['tmp_size']**p['num_spatial_dims'], p['num_spatial_dims']) )


    if p['num_spatial_dims'] == 2:
        for i in range(p['tmp_size']):
            for j in range(p['tmp_size']):
                p['want'][(j + (p['tmp_size'] * i))][0] = p['tmp_2'][j]
                p['want'][(j + (p['tmp_size'] * i))][1] = p['tmp_2'][i]
    else: # == 3
        for i in range(p['tmp_size']):
            for j in range(p['tmp_size']):
                p['want'][ (j + (p['tmp_size'] * i)) ][0] = p['tmp_2'][j]
                p['want'][ (j + (p['tmp_size'] * i)) ][1] = p['tmp_2'][i]

        for i in range(p['tmp_size']):
            for j in range(p['tmp_size']):
                for k in range(p['tmp_size']):  # not sure if this works...try graphing it next
                    computed = k + (j * p['tmp_size']) + (i * p['tmp_size'] ** 2)
                    # print(f"Computed: {computed}")
                    p['want'][computed][0] = p['tmp_2'][k]
                    p['want'][computed][1] = p['tmp_2'][j]
                    p['want'][computed][2] = p['tmp_2'][i]

    if p['kernel'] == 'Laplace':
        p['kernel'] = shorter_unbound_vec_laplace_kernel#laplace_kernel
    elif p['kernel'] == 'SE':
        p['kernel'] = SE_kernel
    elif p['kernel'] == 'E':
        p['kernel'] = E_kernel

    # CREATE KSS
    alls = [p['want'][:, i] for i in range(p['want'].shape[1])]
    diffs = [dim[np.newaxis, :] - dim[:, np.newaxis] for dim in alls]
    p['k_ss'] = p['kernel'](diffs,p['sigma_f'],p['length_scale']) #unbound_vec_laplace_kernel(diffs, p)



    p['theta_0'] = [ ele  for ele in copy.deepcopy(p['theta_d']) ]


    p['y_0'] = [ p['r_0'], p['theta_d'] ] # p['theta_0'] ]
    p['y_0'] = np.asarray( [item for sublist in p['y_0'] for item in sublist] ) # flatten and turn to numpy array

    p['dec_wind_field_measures'], p['dec_wind_field_measures_res'] = np.asarray([]), np.asarray([])

    if p['num_spatial_dims'] == 2:
        p['2D'] = True
    else:
        p['2D'] = False

    p['cov_threshold_counter_'] = -1

    end_time = p['time_step_measurement'] * p['num_samples']
    num_ode_steps = int(end_time / p['time_step_ode'])

    p['t_span'] = np.asarray([i * p['time_step_ode'] for i in range(1 + num_ode_steps)])

    p['fixed_step_size'] = p['t_span'][:2]




    return p

def get_params():
    '''
    Takes in user input regarding what parameters need to be set for this specific run
    :return: Returns a dictionary of the current params
    '''
    # PARSE ARGUMENTS
    parser = argparse.ArgumentParser()

    # INTS
    parser.add_argument('--boundary', type=int, help='One side of square boundary space', default=100)
    parser.add_argument('--hardware_origin', type=list, help='the locaiton of the 0,0 point in hardward', default=[-2.5,-2.3])


    parser.add_argument('--counter_', type=int, help='Counter for number of sample timesteps', default=0)
    parser.add_argument('--n_2', type=int, help='??', default=100) #20
    parser.add_argument('--K', type=int, help='Gain Value', default=100) #2
    parser.add_argument('--num_samples', type=int, help='Number of samples', default=10)

    parser.add_argument('--random_seed', type=int, help='Random Seed for this run', default=101)#12)

    parser.add_argument('--num_part', type=int, help='Number of particles', default=2) # y

    parser.add_argument('--point_evaluation', type=int, help='Number of points for evaluation to solution for ode45', default=82) #41 # switching to 82 has fixed our consensus problem so far
    parser.add_argument('--num_spatial_dims', type=int, help='Number of spatial dimensions', default=2)
    parser.add_argument('--num_output_dims', type=int, help='Number of output dimensions', default=1)

    # Tune Ints
    parser.add_argument('--tune_samples', type=int, help='Number of samples', default=250)
    parser.add_argument('--num_rand_starts', type=int, help='Number of rand restarts aka num agents', default=3)
    parser.add_argument('--num_coeff_runs', type=int, help='Number of diff coeff runs', default=2) # must be even for test/train split
    # NEES Ints
    # Sparse Ints
    parser.add_argument('--num_inducing_points', type=int, help='Number of inducing points for SGPR', default=1)

    # FLOATS
    # parser.add_argument('--length_scale', type=float, help='GPR Kernel Length Scale Hyper-Parameter', default=0.05)#0.00037065)#0.09 #0.018416450812058067) # may 07: 0.016782218505352706
    parser.add_argument('--length_scale', type=float, help='GPR Kernel Length Scale Hyper-Parameter', default=0.05)#* 200)#0.00037065)#0.09 #0.018416450812058067) # may 07: 0.016782218505352706
    # may 09: 0.0199917134973488 # may 12: 0.018416450812058067 # may 13: 0.017005016187237782 # may 13: 0.017515171852692774           # SOLO May 20: 0.00034313 # SOLO May 20 Longer: 0.00037065
    parser.add_argument('--sigma_f', type=float, help='GPR Kernel Process Variance Hyper-Parameter', default=1)#0.024710213851665285) #0.002808349978205844) # longest: 0.028935679541541536 # may 07: 0.028010626689677336
    # may 09: 0.027171811490057814 # may 12: 0.024710213851665285 # may 13: 0.03003633498167997 # may 13: 0.029329409460050807
    parser.add_argument('--sig_factor', type=float, help='The sig factor set by user', default=0.8)
    parser.add_argument('--low_sig_factor', type=float, help='The lower sig factor set by user', default=0.05)  # low_sf, we compare with 0.1 and 0.05 and 0.01, lower val = more and larger messages


    ##Grant Added these to make the ode solver run more frequenctly than when measurments are taken
    parser.add_argument('--time_step_ode', type=float, help='how frequently to run ode', default=0.01)
    parser.add_argument('--time_step_measurement', type=float, help='how freqeuntly to take a measurment', default=1.0)
    parser.add_argument('--time_step_plot', type=float, help='how frequently to plot', default=0.1)

    ##plume parameters
    parser.add_argument("--measure_plume", help="use a 1D gaussian plume measurment instead of wind",
                        default=True, type=lambda x: (str(x).lower() in ['true', '1', 'yes']))
    parser.add_argument('--num_plume_centers', type=int, help='how many hotspots for plume', default=6)

    #spline path planning parameters
    parser.add_argument('--max_turn_rate', type=float, help='maximum turn rate for vehicle', default=5)
    parser.add_argument('--max_curvature', type=float, help='maximum curvature for vehicle', default=0.0002)
    parser.add_argument('--min_velocity', type=float, help='minimum velocity for vehicles', default=7)
    parser.add_argument('--max_velocity', type=float, help='maximum velocity for vehicles', default=10)
    parser.add_argument('--is_hardware_test', type=bool, help='used to switch between ODE measurements + plume measurements to ROS code', default=False)
    parser.add_argument('--ground_truth_run', type=bool, help='used to measure ground truth data for hardware tests', default=False)
    parser.add_argument('--alpha', type=float, help='how much to favor uncertainty or mean value', default=0.9)
    parser.add_argument('--look_ahead_time', type=float, help='how far to plan path into future', default=10.0)
    parser.add_argument('--replan_time', type=float, help='how far to travel down planned path before replanning', default=2.0)
    parser.add_argument("--spline_waypoints", help="whether or not to supply spline path planner with waypoints",
                        default=False,type=lambda x: (str(x).lower() in ['true', '1', 'yes']))
    parser.add_argument('--BCA_iterations', type=int, help='how many times to loop through BCA algorithm', default=2)
    parser.add_argument('--nominal_speed', type=float, help='speed at which greedy and lawn_mower will travel', default=7)
    parser.add_argument("--plot_path_planner_live", help="adsf",
                        default=True,type=lambda x: (str(x).lower() in ['true', '1', 'yes']))

    parser.add_argument("--plot_path_planner_dir", help="adsf", default="/home/ggs24/repos/magiccvs/spline-ipp/src/spline_ipp/src/spline_ipp/runs/test_video/",type=str)

    #level set parameters
    parser.add_argument('--lse_beta', type=float, help='how large to create confidence interval for level set estimation', default=1.0)
    parser.add_argument('--lse_epsilon', type=float, help='accuracy parameter to relax level set detection', default=0.6)
    parser.add_argument('--lse_threshold', type=float, help='cutoff for level set estimation', default=0.0)
    parser.add_argument('--num_control_points', type=int, help='number of control points for the spline', default=9)
    parser.add_argument('--num_samples_spline', type=int, help='number of discrete samples for integral and other calculations', default=20)

    parser.add_argument('--hardware_LSE_threshold', type=float, help='LSE threshold for hardware tests', default=3)
    
    #path planning 
    parser.add_argument('--path_planner', type=str, help='which path planner to use', default='spline_no_waypoints')#,spline_no_waypointsgreedy spline_with_waypoints,spline_no_waypoints, greedy
    parser.add_argument("--spline_ipp", help="whether or not to use a spline ipp path planner",
                        default=False,type=lambda x: (str(x).lower() in ['true', '1', 'yes']))

    parser.add_argument("--greedy", help="whether or not to use the greedy algorithm for path planning",
                        default=False,type=lambda x: (str(x).lower() in ['true', '1', 'yes']))
    parser.add_argument("--lawn_mower", help="Whether or not to use lawn mower path planner",
                        default=False, type=lambda x: (str(x).lower() in ['true', '1', 'yes']))

    parser.add_argument("--save_LSE_hist", help="whether or not to save the percent correct data",
                        default=True,type=lambda x: (str(x).lower() in ['true', '1', 'yes']))

    parser.add_argument('--run_directory_name', type=str, help='', default='paper_test_100_iter/')#lawn_mower, spline_with_waypoints,spline_no_waypoints, greedy
    parser.add_argument('--num_iterations', type=int, help='number of iterations for run', default=50)

    parser.add_argument('--agent_send_trigger', type=float, help='Agent interal threshold for message sending', default=0.01)  # bhatta 0.1 and 0.01
    parser.add_argument('--sensor_error', type=float, help='??', default=0.0001)  # 1
    parser.add_argument('--message_drop_perc', type=float, help='Percent that messages will be dropped', default=-1)
    parser.add_argument('--neighbor_radius', type=float, help='Default radius neighborhoods', default=1000)
    parser.add_argument('--cov_trace_threshold', type=float, help='Default radius neighborhoods', default=5.5)
    parser.add_argument('--re_cluster_threshold', type=float, help='Threshold for triggering sparse re-clustering', default=0.6)
    # parser.add_argument('--Lambda_change_threshold', type=float, help='Threshold when Lambda can remain unchanged', default=1e-05) # this gets calculated now using low_sig_factor in main support^^



    # LISTS
    # STRINGS
    parser.add_argument('--ode_function', type=str, help='Which function to use for ode45', default='particle_ode')
    parser.add_argument('--kernel', type=str, help='Which Kernel function to use for GPR', default='Laplace') # can be Laplace, SE, E  --- for some reason with SE, the K_ss matrix is non PSD

    parser.add_argument('--runs_dir', type=str, help='Directory where this run is stored',
                        default='/home/ggs24/repos/magiccvs/spline-ipp/src/spline_ipp/src/spline_ipp/runs/')
    parser.add_argument('--run_name', type=str, help='Unique run name', default='spline_IPP')


    # BOOLS
    parser.add_argument("--print_whole_arrays", help="Whether or not to print the whole np array for params printing",
                        default=False, type=lambda x: (str(x).lower() in ['true', '1', 'yes']))
    parser.add_argument("--add_noise", help="Whether or not to add noise to the measurements",
                        default=False, type=lambda x: (str(x).lower() in ['true', '1', 'yes']))
    parser.add_argument("--re_cluster_next", help="Whether or not to do sparse re-cluster next time step",
                        default=False, type=lambda x: (str(x).lower() in ['true', '1', 'yes']))
    parser.add_argument("--2D", help="Drones work and estimate in 2D wind-field",
                        default=True, type=lambda x: (str(x).lower() in ['true', '1', 'yes']))
    # -------------- Which models to run:
    parser.add_argument("--reduce_Lambdas", help="Whether or not to reduce the lambdas in message passing",
                        default=True, type=lambda x: (str(x).lower() in ['true', '1', 'yes']))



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
    with open(params['runs_dir'] + params['run_directory_name'] + "/params.txt",'w') as f:
        f.write("\nParameters:")
        f.write("{:<50} {:<25}".format('Key:', 'Value:'))
        for k, v in params.items():
            if 'numpy' in str(type(v)) and not(params['print_whole_arrays']):
                v = 'Numpy Array with shape: ' + str(v.shape)
            if 'list' in str(type(v)) and len(v) > 0:
                if 'numpy' in str(type(v[0])):
                    v = 'List has numpy array elements of shape: ' + str(v[0].shape)
            f.write("{:<50} {:<25}".format(k, str(v)))
            f.write('\n')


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
