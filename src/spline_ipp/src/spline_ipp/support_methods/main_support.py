import numpy as np
from termcolor import colored

from ode import calc_ode45
from sparse.sparse_GPR import sparse_gpr
from utils import pretty_print_params
from path_planning.lawn_mower_control import LawnMowerControl
from metrics.bhatta import multivariate_bhattacharyya_gaussian_distance
from path_planning.spline_ipp_no_waypoints import Spline_Ipp_no_waypoints
from path_planning.spline_ipp_with_waypoints import Spline_Ipp_with_waypoints
from path_planning.block_coordinat_accent_no_waypoints import BCA_no_waypoints
from path_planning.block_coordinat_accent_with_waypoints import BCA_with_waypoints
from path_planning.greedy import greedy

# from spline_ipp.ode import calc_ode45
# from spline_ipp.sparse.sparse_GPR import sparse_gpr
# from spline_ipp.utils import pretty_print_params
# from spline_ipp.path_planning.lawn_mower_control import LawnMowerControl
# from spline_ipp.metrics.bhatta import multivariate_bhattacharyya_gaussian_distance
# from spline_ipp.path_planning.spline_ipp_no_waypoints import Spline_Ipp_no_waypoints
# from spline_ipp.path_planning.spline_ipp_with_waypoints import Spline_Ipp_with_waypoints
# from spline_ipp.path_planning.block_coordinat_accent_no_waypoints import BCA_no_waypoints
# from spline_ipp.path_planning.block_coordinat_accent_with_waypoints import BCA_with_waypoints
# from spline_ipp.path_planning.greedy import greedy

np.set_printoptions(threshold=100000)

def get_total_dist_traveled(r1,r2,p):
    total_dist = 0
    for g in range(p['num_part']):
        tmp1 = np.array(r1[p["num_spatial_dims"] * g:p["num_spatial_dims"] * g + p["num_spatial_dims"]])
        tmp2 = np.array(r2[p["num_spatial_dims"] * g:p["num_spatial_dims"] * g + p["num_spatial_dims"]])
        dist = np.linalg.norm(tmp1-tmp2)
        total_dist += dist
    return total_dist

def laplace_kernel(diffs, sig_f, len_scale):
    k = sig_f * (np.exp(-len_scale * np.abs(np.sqrt( np.sum(np.asarray([diff**2 for diff in diffs]), axis=0) ))))
    return k

def SE_kernel(diffs, sig_f, len_scale):
    k = sig_f * (np.exp( -(np.abs(np.sqrt( np.sum(np.asarray([diff**2 for diff in diffs]), axis=0) )))/ (2 * len_scale**2)) )
    return k

def create_K_matrix(pos_1, pos_2, sig_f, len_scale):
    pos_1_cols = [ pos_1[:, i] for i in range(pos_1.shape[1])]
    pos_2_cols = [pos_2[:, i] for i in range(pos_2.shape[1])]
    diff_lst = [ pos_1_cols[i][np.newaxis, :] - pos_2_cols[i][:, np.newaxis] for i in range(len(pos_1_cols)) ]
    vec_K_GPR = laplace_kernel(diff_lst, sig_f, len_scale)
    # vec_K_GPR = SE_kernel(diff_lst, sig_f, len_scale)
    return vec_K_GPR

def estimate_Bhatta_distance_threshold(low_sf, low_sr, p):
    ''' Create measured points and inducing points '''
    first_f_point = np.array([[0, 0, 0]])
    second_f_point = np.array([[2, 0, 0]])
    first_y = np.array([[0.25, 0.25, 0.25]])
    second_y = np.array([[0.3, 0.3, 0.3]])
    first_i_point = np.array([[1, 0, 0]])
    last_f_point = np.array([[(low_sr + 1), 0, 0]])
    last_y = np.array([[0.9, 0.9, 0.9]])
    first_two_f_points = np.concatenate((first_f_point, second_f_point), axis=0)
    first_two_y = np.concatenate((first_y, second_y), axis=0)
    all_f_points = np.concatenate((first_f_point, second_f_point, last_f_point), axis=0)
    all_y = np.concatenate((first_y, second_y, last_y), axis=0)

    ''' Kernel matrices '''
    K_uu = create_K_matrix(first_i_point, first_i_point, p['sigma_f'], p['length_scale'])
    first_two_K_fu = create_K_matrix(first_i_point, first_two_f_points, p['sigma_f'], p['length_scale'])
    all_K_fu = create_K_matrix(first_i_point, all_f_points, p['sigma_f'], p['length_scale'])
    all_K_uf = all_K_fu.T
    first_two_K_uf = first_two_K_fu.T
    all_Sigma = np.linalg.inv(K_uu + all_K_uf @ all_K_fu)
    first_two_Sigma = np.linalg.inv(K_uu + first_two_K_uf @ first_two_K_fu)

    ''' Find the m value '''
    ft_m_0 = K_uu @ first_two_Sigma @ first_two_K_uf @ first_two_y[:, 0]
    ft_m_1 = K_uu @ first_two_Sigma @ first_two_K_uf @ first_two_y[:, 1]
    ft_m_2 = K_uu @ first_two_Sigma @ first_two_K_uf @ first_two_y[:, 2]
    ft_m = np.concatenate((ft_m_0, ft_m_1, ft_m_2), axis=0).reshape(-1, 1).T

    all_m_0 = K_uu @ all_Sigma @ all_K_uf @ all_y[:, 0]
    all_m_1 = K_uu @ all_Sigma @ all_K_uf @ all_y[:, 1]
    all_m_2 = K_uu @ all_Sigma @ all_K_uf @ all_y[:, 2]
    all_m = np.concatenate((all_m_0, all_m_1, all_m_2), axis=0).reshape(-1, 1).T

    ''' Find the Lambdas '''
    first_two_Lambda = K_uu @ first_two_Sigma @ K_uu
    all_Lambda = K_uu @ all_Sigma @ K_uu

    dist = multivariate_bhattacharyya_gaussian_distance(ft_m, all_m, first_two_Lambda, all_Lambda)
    print(f"Bhatta distance: {dist}\twhen low sig factor: {low_sf}")

    return dist

def estimate_Lambda_change_threshold(low_sf, low_sr, p):
    '''
        This method will determine the Lambda change threshold for determining
        how much of a Lambda matrix needs to be sent when the other party knows
        about a version matrix.
        low_sf: (low significance factor) comes in as a float, it is a user
                defined variable that shows how much significance is no longer
                really significant in the exponential i.e. a small decimal value
        low_sr: (low significance radius) This is the corresponding radius (distance)
                where the low_sf occurs
        return: small decimal value that will be the Lambda change threshold where
                if a value in the Lambda matrix only changes by the return value
                then it isn't considered significant enough to send
        ** Note that this is only a heuristic, no guarantee about the covariance values
    '''
    first_f_point = np.array([[0,0,0]])
    second_f_point = np.array([[2,0,0]])
    first_i_point = np.array([[1,0,0]])  # position of first toy inducing point

    last_f_point = np.array([[(low_sr + 1),0,0]])  # position of the distant measured point that has distance low_sr
    first_two_f_points = np.concatenate((first_f_point, second_f_point), axis=0)
    all_f_points = np.concatenate((first_f_point, second_f_point, last_f_point), axis=0)

    K_uu = create_K_matrix(first_i_point, first_i_point, p['sigma_f'], p['length_scale'])
    # K_ff = create_K_matrix(all_f_points, all_f_points, p['sigma_f'], p['length_scale'])
    first_two_K_fu = create_K_matrix(first_i_point, first_two_f_points, p['sigma_f'], p['length_scale'])
    all_K_fu = create_K_matrix(first_i_point, all_f_points, p['sigma_f'], p['length_scale'])

    all_K_uf = all_K_fu.T
    first_two_K_uf = first_two_K_fu.T
    all_Sigma = np.linalg.inv(K_uu + all_K_uf @ all_K_fu)
    first_two_Sigma = np.linalg.inv(K_uu + first_two_K_uf @ first_two_K_fu)

    all_Lambda = K_uu @ all_Sigma @ K_uu
    print(f"all_Lambda:\n{all_Lambda}")

    first_two_Lambda = K_uu @ first_two_Sigma @ K_uu
    print(f"first_two_Lambda:\n{first_two_Lambda}")

    Lambda_diff = np.abs( first_two_Lambda - all_Lambda )
    print(f"Lambda difference: {Lambda_diff}\nUsing low_sf: {low_sf}")

    return Lambda_diff[0][0]


def save_measurements(r, z, all_r, all_z):
    ''' Save off measurements from calculate positions method '''
    all_r.append(r)
    all_z.append(z)
    temp_meas = np.asarray([r.real.transpose(), r.imag.transpose(), z.real, z.imag], dtype=object)
    return all_r, all_z, temp_meas

def update_agents_path_planning(agents, r, z, theta, p):
    '''
        This method is called after the calculate positions method
        Essentially this method updates all the agent variables
        that resulted from that method
    '''

    for g, ag in enumerate(agents):
        flat_z = z.flatten()
        n_angles = p['num_spatial_dims'] - 1
        ag.current_position = r[p["num_spatial_dims"] * g:p["num_spatial_dims"] * g + p[
            "num_spatial_dims"]]  # grab xyz etc from r [x1, y1, z1, x2, y2, z2]
        ag.current_heading = theta[n_angles * g: n_angles * g + n_angles]
        ag.r, ag.z = ag.current_position, flat_z[p["num_output_dims"] * g: p["num_output_dims"] * g + p[
            "num_output_dims"]]  # tuple(ag.current_position), tuple(ag.current_heading)

        ag.path_coordsx.append(ag.current_position[0])  # this is where we have been, each agent's old path
        ag.path_coordsy.append(ag.current_position[1])
        if p['num_spatial_dims'] == 3:
            ag.path_coordsz.append(ag.current_position[2])
    return agents

def perform_path_planning(agents, path_planners, sparse_models, theta_in, p):
    # print(path_planners)
    ''' Find the correct heading for each agent for this time step '''
    if p['lawn_mower']:
        if p['is_hardware_test']:
           velocity_in = []
           theta_in = [] 
        else:
            for k, age in enumerate(agents):
                theta_in[k] = path_planners[k].get_u(age.current_position, age.current_heading)
                age.current_target = path_planners[k].waypoints[path_planners[k].current_waypoint]
                velocity_in = p['nominal_speed'] * np.ones(p['num_part'])
    elif p["spline_ipp"]:
        theta_in,velocity_in = path_planners.get_control(sparse_models,agents)

    elif p["greedy"]:
        for k, age in enumerate(agents):
            other_waypoints = []
            for j, age2 in enumerate(agents):
                if j != k:
                    other_waypoints.append(path_planners[j].waypoint)

            theta_in[k] = path_planners[k].get_u(age.current_position, sparse_models[k],p, other_waypoints)
            # age.current_target = path_planners[k].waypoints[path_planners[k].current_waypoint]
            velocity_in = p['nominal_speed'] * np.ones(p['num_part'])
    
    return theta_in, velocity_in, agents

def initialize_path_planners(agents, p, routes = None, Waypoints = None):
    if p['lawn_mower']:
        path_planners, theta_in = initialize_lawn_mowers(agents, p, routes, Waypoints)
    
    elif p['spline_ipp']:
        path_planners, theta_in = initialize_spline_path_planner(p)
    
    elif p['greedy']:
        path_planners, theta_in = initialize_greedy(agents, p)
    # print(path_planners)
    return path_planners,theta_in

def initialize_spline_path_planner(p):
    if p['spline_ipp']:
        spline_path_planners = []
        for i in range(p["num_part"]):
            # routes[i][0] = 0
            # routes[i] = np.append(routes[i],0)
            # spline_path_planners.append(Spline_Ipp(waypoints[routes[i][1:]], p,i))
            if p['spline_waypoints']:
                spline_path_planners.append(Spline_Ipp_with_waypoints(p, i))
            else:
                # TODO make Spline_Ipp_no_waypoints work with our software!
                spline_path_planners.append(Spline_Ipp_no_waypoints(p, i))
            
            # splinn of a Python package using Pip by running the pip install <package_name>==<version> command. For example, to install version 1.3. 4 of Pandas, execute the ner = BCA(spline_path_planners,p,bca_iterations)
        if p['spline_waypoints']:
            BCA_planner = BCA_with_waypoints(spline_path_planners,p,p['BCA_iterations'])
        else:
            BCA_planner = BCA_no_waypoints(spline_path_planners,p,p['BCA_iterations'])
        path_planner = BCA_planner
        theta_in = np.zeros(p['num_part'])
    return path_planner, theta_in


def initialize_greedy(agents, p):
    '''
        Initialize the path planning for the LawnMower option
        Outputs lawn_mowers and the theta_in variable essential
        for the position calculation in main
    '''
    greedy_path_planners, theta_in = None, None
    greedy_path_planners = [greedy(p, a_id) for a_id, agent in enumerate(agents)]
    theta_in = np.zeros(p['num_part'])
    # print(greedy_path_planners)
    return greedy_path_planners, theta_in

def initialize_lawn_mowers(agents, p,routes = None,waypoints = None):
    '''
        Initialize the path planning for the LawnMower option
        Outputs lawn_mowers and the theta_in variable essential
        for the position calculation in main
    '''
    lawn_mowers, theta_in = None, None
    if p['lawn_mower']:
        if routes == None:
            lawn_mowers = [ LawnMowerControl( p, a_id ) for a_id, agent in enumerate(agents) ]
            theta_in = np.zeros((p['num_part'],p['num_spatial_dims'] - 1))
        else:
            lawn_mowers = [LawnMowerControl(p, a_id,waypoints[routes[a_id][1:]]) for a_id, agent in enumerate(agents)]

    if p['num_part'] == 1:
        # lawn_mowers[0].waypoints = np.array([ [0,0,0], [25,25,50], [25,25,0], [0,0,25], [25,50,25], [50,0,0] ])
        lawn_mowers[0].waypoints = np.array([[0, 0, 25], [25, 25, 25], [25, 15, 25], [25, 50, 25], [25, 50, 50], [50, 50, 50]])
    return lawn_mowers, theta_in

def create_GP_models(agents, p):
    '''
        Create lists of models for the number of agents we are using,
        each agent has their own model, and create the centralized models
        We return the agent models and a dictionary of the centralized
        models with a string key with the name of that centralized model
    '''
    ''' Create models for each agent '''
    sparse_models = [sparse_gpr(p, i) for i in range(len(agents))]

    return sparse_models

def determine_sig_rad(p):
    ''' Determine the significance radius given the sig factor and length scale and sigma_f '''
    significance_factor = p['sig_factor']
    length_scale = p['length_scale']
    sigma_f = p['sigma_f']
    sig_rad = (np.log(significance_factor) / (sigma_f * -length_scale))
    print(f"Significance Radius: {sig_rad}")
    return significance_factor, length_scale, sigma_f, sig_rad

def special_determine_sig_rad(sig_factor, length_scale, sig_f):
    ''' Determine the significance radius given the sig factor and length scale and sigma_f '''
    sig_rad = (np.log(sig_factor) / (sig_f * -length_scale))
    return sig_rad

def position_calculations(p, theta_in,velocity_in,plume = None, agents = None):
    '''
    # print("theta",theta)
        Using the ode45 calculator we are able to compute
        the positions of each agent after one time step
        according to the generated wind-field and heading

    # ignore ALL ODE solving if we use hardware... the TURTLEBOT publishes it's position and pose
    '''
    ''' Implied Else '''


    if (p['is_hardware_test']):
        # on the hardware tests, we pass in agents, so we know that agents != None...
        r = []
        theta = []
        z = []
        y_0 = []
        for agent in agents:
            # update their r, z, and theta and add them to the stack...
            # TODO ensure that these aren't None... (probably won't be)
            # if agent.hardware_xpos is not None:
            #     r.append(agent.hardware_xpos - p['hardware_origin'][0])
            #     r.append(agent.hardware_ypos - p['hardware_origin'][1])
            # else:
            while True:
                if agent.hardware_xpos is not None:
                    r.append(agent.hardware_xpos)
                    r.append(agent.hardware_ypos)
                    y_0.append(agent.hardware_xpos)
                    y_0.append(agent.hardware_ypos)
                    break
                
            theta.append(agent.hardware_theta)
            # print("agent.hardware_light_reading",agent.hardware_light_reading)
            # while agent.hardware_light_reading is None:
            while True:
                if agent.hardware_light_reading is not None:
                    z.append(agent.hardware_light_reading - p['hardware_LSE_threshold'])
                    break
        for agent in agents:
            # print("agent", agent.id)
            # print("agent.hardware_theta",agent.hardware_theta)
            y_0.append(agent.hardware_theta)

        r = np.array(r)
        theta = np.array(theta)
        z = np.array(z)
        p['y_0'] = np.array(y_0)

        return p, r, z, theta

    else:
        t, y = calc_ode45(p['fixed_step_size'], theta_in,velocity_in, p)
        r = y[:, :p["num_spatial_dims"]*p['num_part']] # x, y position (numpy array) (with multiple agents: x1, y1, x2, y2)
        theta = y[-1][-p["num_part"]*(p["num_spatial_dims"]-1):] # heading (theta1, theta2, theta3)

        # get initial starting conditions for next iteration
        #TODO update p["y_0"] in the hardware section above
        p['y_0'] = y[-1] # update this value with position of ROBOT in ROS... full state (x, y, theta)
        r = r[-1]

        nsd = p['num_spatial_dims']
        column_dims = np.stack([r[i * nsd: ((i * nsd) + nsd)] for i in range(int(r.shape[0] / nsd))])

        z = plume.get_feild_value(r)

        if p['add_noise']:
            noise = np.random.randn(p['num_part'], 1) * np.sqrt(p['R_i'].real) + np.random.randn(p['num_part'],1) * np.sqrt(p['R_i'].imag * 1j)
            z = (z.transpose() + noise).flatten()

        return p, r, z, theta

def print_details(p):
    # print(colored("---Top of the Main Method For Spline IPP for Level Set Estimation---\n", 'green'))
    # np.warnings.filterwarnings('ignore', category=np.VisibleDeprecationWarning)
    pretty_print_params(p)
