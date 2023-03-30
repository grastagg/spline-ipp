import sys
import pickle
import numpy as np
import seaborn as sns
from termcolor import colored
import matplotlib.pyplot as plt
from ode import calc_ode45
from sparse.sparse_GPR import sparse_gpr
import matplotlib.animation as animation
from utils import pretty_print_params, get_spaced_X_Y
from path_planning.lawn_mower_control import LawnMowerControl
from metrics.NCI import prep_for_NCI, print_NCI_results, run_NCI_tests
from metrics.bhatta import multivariate_bhattacharyya_gaussian_distance

from path_planning.spline_ipp import Spline_Ipp, get_vehicle_routes

from path_planning.spline_ipp_no_waypoints import Spline_Ipp_no_waypoints

from path_planning.spline_ipp_with_waypoints import Spline_Ipp_with_waypoints

from path_planning.block_coordinat_accent import BCA

from path_planning.block_coordinat_accent_no_waypoints import BCA_no_waypoints
from path_planning.block_coordinat_accent_with_waypoints import BCA_with_waypoints
from path_planning.greedy import greedy

np.set_printoptions(threshold=100000)

def get_total_dist_traveled(r1,r2,p):
    total_dist = 0
    for g in range(p['num_part']):
        tmp1 = np.array(r1[p["num_spatial_dims"] * g:p["num_spatial_dims"] * g + p["num_spatial_dims"]])
        tmp2 = np.array(r2[p["num_spatial_dims"] * g:p["num_spatial_dims"] * g + p["num_spatial_dims"]])
        dist = np.linalg.norm(tmp1-tmp2)
        total_dist += dist
    return total_dist


def write_to_file(name_, list_):
    with open(name_, "w") as file1:
        for l in list_:
            file1.write(l)
            file1.write('\n')

def save_off_agent_info_to_file(agents, sparse_models, p):
    name_front = p['runs_dir'] + p['run_name']
    for agent in agents:
        ''' Path points '''
        name_ = name_front + '/Path_Files/Agent_' + str(agent.id) + '_path_epochs_' + str(p['counter_']) + '.txt'
        write_to_file(name_, [str(ar) for ar in agent.all_r])

        ''' Dec Sparse MSE errors'''
        if p['run_dec_sgpr']:
            name_ = name_front + '/All_Dec_MSE/Agent_' + str(agent.id) + '_mse_epochs_' + str(p['counter_']) + '.txt'
            write_to_file(name_, [str(ele) for ele in agent.all_sparse_err])
            name_ = name_front + '/All_DSGPR_Times/Agent_' + str(agent.id) + '_time_epochs_' + str(p['counter_']) + '.txt'
            write_to_file(name_, [str(ele) for ele in agent.all_sgpr_times])

            ''' Save off most recent calculated inducing points, m values, and Lambda '''
            s_m = sparse_models[agent.id]
            name_ = name_front + '/Local_Models/Agent_' + str(agent.id) + '_Z_epochs_' + str(p['counter_']) + '.npy'
            np.save(name_, s_m.inducing_points)
            name_ = name_front + '/Local_Models/Agent_' + str(agent.id) + '_m_epochs_' + str(p['counter_']) + '.npy'
            np.save(name_, s_m.all_m)
            name_ = name_front + '/Local_Models/Agent_' + str(agent.id) + '_A_epochs_' + str(p['counter_']) + '.npy'
            np.save(name_, s_m.Lambda)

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

    # Lower sig rad: 25.58427881104495
    # all_Lambda: [[0.3730591]]
    # first_two_Lambda: [[0.37445604]]
    # Lambda difference: [[0.00139694]] Using low_sf: 0.1
    # Bhatt distance: 0.00036228469926469323
    #
    # Lower sig rad: 33.2859141505999
    # all_Lambda: [[0.37410583]]
    # first_two_Lambda: [[0.37445604]]
    # Lambda difference: [[0.00035022]] Using low_sf: 0.05
    # Bhatta distance: 9.273678114432708e-05
    #
    # Lower sig rad: 51.1685576220899
    # all_Lambda: [[0.37444202]]
    # first_two_Lambda: [[0.37445604]]
    # Lambda difference: [[1.40212078e-05]] Using low_sf: 0.01
    # Bhatta distance: 3.775401159893473e-06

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

    # third_f_point = np.array([[4,0,0]])
    # fourth_f_point = np.array([[6,0,0]])
    # second_i_point = np.array([[5, 0, 0]])
    # first_two_f_points = np.concatenate((first_f_point, second_f_point, third_f_point, fourth_f_point), axis=0)
    # all_f_points = np.concatenate((first_f_point, second_f_point, third_f_point, fourth_f_point, last_f_point), axis=0)
    # last_f_point = np.array([[(low_sr + 5), 0, 0]])
    # all_inds = np.concatenate((first_i_point, second_i_point), axis=0)
    # K_uu = create_K_matrix(all_inds, all_inds, p['sigma_f'], p['length_scale'])
    # first_two_K_fu = create_K_matrix(all_inds, first_two_f_points, p['sigma_f'], p['length_scale'])
    # all_K_fu = create_K_matrix(all_inds, all_f_points, p['sigma_f'], p['length_scale'])
    ''' 
        ^^ these commented out pieces were used to show that if we add more f points with another inducing
        point that the resulting difference would show that the inducing point further away would have 
        a lower Lambda change threshold than the one that is closer, it is more of a sanity check than
        anything that our assumptions about significance factors and distances regarding how Lambdas are 
        formulated are correct, this code does show the aforementioned assumption is true
    '''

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

    # Lower sig rad: 25.58427881104495
    # all_Lambda: [[0.3730591]]
    # first_two_Lambda: [[0.37445604]]
    # Lambda difference: [[0.00139694]] Using low_sf: 0.1
    #
    # Lower sig rad: 33.2859141505999
    # all_Lambda: [[0.37410583]]
    # first_two_Lambda: [[0.37445604]]
    # Lambda difference: [[0.00035022]] Using low_sf: 0.05
    #
    # Lower sig rad: 51.1685576220899
    # all_Lambda: [[0.37444202]]
    # first_two_Lambda: [[0.37445604]]
    # Lambda difference: [[1.40212078e-05]] Using low_sf: 0.01



def check_if_mat_psd(mat, places):
    eigs = np.linalg.eigvals(mat).round(places)  # rounding for those eigs that are negatively small
    is_psd = np.all(eigs >= 0)
    return is_psd


''' Start of covariance comparisons '''
def analyze_Lambda_matrices(agents, p):
    change_threshold = 1e-05
    for agent in agents:
        all_below, all_over = [], []
        # pairwise = [count_changed_Lambda_vals(Lambda, agent.all_my_Lambda, p) for Lambda in agent.all_my_Lambda]
        for i, Lambda in enumerate(agent.all_my_Lambda):
            is_psd = check_if_mat_psd(Lambda, 13)
            if is_psd:
                pass
            else:
                raise Exception("Lambda was NOT PSD!")
            below, over = count_changed_Lambda_vals(Lambda, agent.all_my_Lambda, change_threshold, i, p)
            all_below.append(below)
            all_over.append(over)
        plot_all_below(all_below, agent.id, change_threshold)
        # print(f"Agent {agent.id} clustered at timestep(s):\n{agent.clustered_at}")

# from sklearn import covariance
# # sklearn.covariance.graphical_lasso
def count_changed_Lambda_vals(Lambda, all_Lambda, change_threshold, iter, p):
    total_below, total_over = [], []
    # cov, precision = covariance.graphical_lasso(Lambda, 0.1)
    # print(f'dang')

    for jk, L in enumerate(all_Lambda):
        counter = 0
        smaller, larger = determine_Lambda_size(Lambda, L)
        sub_matrix = larger[0:smaller.shape[0], 0:smaller.shape[0]]
        diff = np.abs(sub_matrix - smaller)
        below = np.count_nonzero(diff <= change_threshold)
        over = np.count_nonzero(diff > change_threshold)
        total_below.append(below)
        total_over.append(over)
    if iter == (len(all_Lambda) - 1):  # last one
        diff = np.abs(all_Lambda[-1] - all_Lambda[-2])
        plot_all_below(diff, 23, "Diff of last two matrices")
    return total_below, total_over

def determine_Lambda_size(Lambda, L):
    if Lambda.shape[0] > L.shape[0]:  # this means that L is from an EARLIER timestep than Lambda
        return np.copy(L), np.copy(Lambda)
    elif Lambda.shape[0] < L.shape[0]:  # this means that L is from an LATER timestep than Lambda
        return np.copy(Lambda), np.copy(L)
    else:  # this means that Lambda and L are same shape, but hot necessarily from same timestep
        return np.copy(L), np.copy(Lambda)

def plot_all_below(all_below, agent_id, change_threshold):
    ''' all_below comes in as list of lists '''
    below = np.array(all_below)
    title_ = "Agent " + str(agent_id) + " Lambda comparisons with diff threshold: " + str(change_threshold)
    sns.set_style(style='darkgrid', rc={'axes.facecolor': '.9', 'grid.color': '.8'})
    sns.set_palette(palette='deep')
    fig, ax = plt.subplots()
    sns.heatmap(data=below, cmap='Blues')
    plt.title(title_)
    plt.show()

''' End of covariance comparisons '''

def write_to_tensorboard(writer, agents, cent_results_p, central_models, p):
    # TENSORBOARD WRITING
    if p['save_to_t_board']:
        times_tag_name = p['run_name'] + ' Running Centralized Model Times'
        mse_tag_name = p['run_name'] + ' Running Centralized MSE'

        p_time = cent_results_p['cent_p_time'][-1] if p['run_cent_param'] else 0
        gp_time = central_models['exact'].all_times[-1] if p['run_cent_gpr'] else 0
        sgp_time = cent_results_p['cent_sgp_time'][-1] if p['run_cent_sgpr'] else 0
        opt_sgp_time = central_models['opt_sgpr'].all_times[-1] if p['run_cent_opt_sgpr'] else 0
        semi_sgp_time = cent_results_p['cent_semi_sgp_time'][-1] if p['run_cent_semi_sgpr'] and p['run_cent_param'] else 0

        writer.add_scalars(times_tag_name, {'Parametric': np.asarray(p_time), 'GPR': np.asarray(gp_time),
                                            'Semi SGPR': np.asarray(semi_sgp_time), 'SGPR': np.asarray(sgp_time),
                                            'Opt_SGPR': np.array(opt_sgp_time)},(p['counter_'] - 1))

        cpe = cent_results_p['cent_param_err'][-1] if p['run_cent_param'] else 0
        csemipe = cent_results_p['cent_semi_param_err'][-1] if p['run_cent_semi_exact'] and p['run_cent_param'] else 0
        cnpe = central_models['exact'].all_errors[-1] if p['run_cent_gpr'] else 0
        c_opt_var_e = central_models['opt_sgpr'].all_errors[-1] if p['run_cent_opt_sgpr'] else 0
        csgpre = cent_results_p['cent_sparse_gpr_err'][-1] if p['run_cent_sgpr'] else 0
        csemisgpre = cent_results_p['cent_semi_sgpr_err'][-1] if p['run_cent_semi_sgpr'] and p['run_cent_param'] else 0

        a1_sgpr = agents[0].all_sparse_err[-1] if p['run_dec_sgpr'] else 0
        if p['num_part'] == 2:
            a2_sgpr = agents[1].all_sparse_err[-1] if p['run_dec_sgpr'] else 0
            a3_sgpr = 0
        elif p['num_part'] == 3:
            a2_sgpr = agents[1].all_sparse_err[-1] if p['run_dec_sgpr'] else 0
            a3_sgpr = agents[2].all_sparse_err[-1] if p['run_dec_sgpr'] else 0
        else:
            a2_sgpr, a3_sgpr = 0, 0

        writer.add_scalars(mse_tag_name, {'C Param MSE': np.asarray(cpe), 'C Semi Exact': np.asarray(csemipe),
                                          'C GPR Exact': np.asarray(cnpe), 'C SGPR': np.asarray(csgpre),
                                          'Central_Opt_Var_SGPR': np.asarray(c_opt_var_e),
                                          'C Semi SGPR': np.asarray(csemisgpre), 'A1 SGPR': np.asarray(a1_sgpr),
                                          'A2 SGPR': np.asarray(a2_sgpr), 'A3 SGPR': np.asarray(a3_sgpr)},
                           (p['counter_'] - 1))  # (len(cpe) - 1))

    if p['counter_'] % 50 == 0:
        writer.flush()
        # TENSORBOARD WRITING
        # TIME
        # print("\n--- ALL TIMES ---")
        # print(f"Cent Exact GPR Times: {cent_results_p['cent_gp_time']}")
        # print(f"Cent SGPR Times: {cent_results_p['cent_sgp_time']}")
        if p['num_part'] == 2:
            # avg_list = [(x + y) / 2 for x, y in zip(agents[0].all_sgpr_times, agents[1].all_sgpr_times)]
            avg_list = agents[0].all_sgpr_times
            # print(f"Average Agent Dec SGPR Times: {avg_list}")
        else:
            for i, agent in enumerate(agents):
                #print(f"Agent {i} Dec SGPR Times: {agent.all_sgpr_times}")
                pass

        egpr_file_title = p['runs_dir'] + p['run_name'] + "/cent_exact_gpr_times.txt"
        sgpr_file_title = p['runs_dir'] + p['run_name'] + "/cent_sgpr_times.txt"
        dsgpr_file_title = p['runs_dir'] + p['run_name'] + "/dec_sgpr_times.txt"
        if p['num_part'] == 2:
            with open(egpr_file_title, 'w') as f:
                for item in cent_results_p['cent_gp_time']:
                    f.write("%s\n" % item)
            with open(sgpr_file_title, 'w') as f:
                for item in cent_results_p['cent_sgp_time']:
                    f.write("%s\n" % item)
            with open(dsgpr_file_title, 'w') as f:
                for item in avg_list:
                    f.write("%s\n" % item)

        # TIME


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
                spline_path_planners.append(Spline_Ipp_no_waypoints(p, i))
            
            # spline_path_planners.append(Spline_Ipp(waypoints[i], p, i))
        bca_iterations= p['BCA_iterations']
        # BCA_planner = BCA(spline_path_planners,p,bca_iterations)
        if p['spline_waypoints']:
            BCA_planner = BCA_with_waypoints(spline_path_planners,p,bca_iterations)
        else:
            BCA_planner = BCA_no_waypoints(spline_path_planners,p,bca_iterations)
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

def get_cfp(p):
    cfp = None
    if p['decentralized_filter'] == 'consensus':
        cfp = consensus_initialization(p)  #
    return cfp

def plot_if_3D(p):
    ''' Will only plot if it is 3D '''
    if len(p['dim_sizes']) > 2:  # i.e. not 2D
        current_state_fs_agents(p['r_0'], p['theta_d'], "Current State", p)

def write_stdout(p):
    '''
        Takes in the parameters and if stdout_to_file bool
        is set to True then it will write all stdout to
        the specified file
    '''
    if p['stdout_to_file']:
        file_ = p['runs_dir'] + p['run_name'] + "/out.txt"
        sys.stdout = open(file_, 'w')

def set_empty_lists_for_cent_p():
    '''
        This method creates all the lists that gather information
        from the centralized runs that we use for plotting and
        evaluating tests
    '''
    cent_results_p = {}
    cent_results_p['norm_nees'], cent_results_p['semi_nees'], cent_results_p['coeffs_r'] = [], [], []
    cent_results_p['coeffs_i'], cent_results_p['coeffs_P'], cent_results_p['gpr_r'] = [], [], []
    cent_results_p['gpr_i'], cent_results_p['gpr_cov'], cent_results_p['semi_r'] = [], [], []
    cent_results_p['semi_i'], cent_results_p['semi_cov'] = [], []
    cent_results_p['cent_param_err'], cent_results_p['cent_non_param_err'] = [], []
    cent_results_p['cent_semi_param_err'], cent_results_p['cent_total_cov_sums'] = [], []
    cent_results_p['cent_sparse_gpr_err'], cent_results_p['cent_semi_sgpr_err'] = [], []
    cent_results_p['semi_cov_mean'], cent_results_p['gpr_cov_mean'], cent_results_p['param_cov_mean'] = [], [], []
    cent_results_p['coeff_abs_err'], cent_results_p['coeff_diag_P'] = [], []
    cent_results_p['all_r'], cent_results_p['all_z'] = [], []
    cent_results_p['cent_gp_time'], cent_results_p['cent_sgp_time'], cent_results_p['cent_semi_sgp_time'] = [], [], []
    cent_results_p['cent_p_time'] = []
    cent_results_p['cent_gp_trace'], cent_results_p['cent_sgp_trace'], cent_results_p['cent_semi_sgp_trace'] = [], [], []
    cent_results_p['bhatta_cent_gp_to_sgp'], cent_results_p['bhatta_cent_semi_to_ssgp'] = [], []
    cent_results_p['central_time_step_cluster'] = []
    return cent_results_p


def save_stuff(all_r, all_z, cov):
    r_str = ""
    z_str = ""
    c_str = ""
    for r, z, c in zip(all_r, all_z, cov):
        r_str += (str(r) + "\n")
        z_str += (str(z) + "\n")
        c_str += (str(c) + "\n")
    with open('/Users/tannernorton/Documents/byu/masters/thesis/repos/wind_estimation/real_data.txt', 'w') as reader:
        reader.write("\nR\n")
        reader.write(r_str)
        reader.write("\nZ\n")
        reader.write(z_str)
        reader.write("\nC\n")
        reader.write(c_str)
    return


def post_centralized_if_and_appends(cent_results_p, param_err_total, non_param_err_total, semi_param_err_total):
    if len(cent_results_p['gpr_cov']) > 0:
        if is_pos_def(cent_results_p['gpr_cov'][-1]):
            pass
        else:
            print("!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!")
        assert np.all(cent_results_p['gpr_cov'][-1]) > 0
        cent_results_p['cent_total_cov_sums'].append(np.sum(cent_results_p['gpr_cov'][-1]))
    cent_results_p['cent_param_err'].append(param_err_total)
    cent_results_p['cent_non_param_err'].append(non_param_err_total)
    cent_results_p['cent_semi_param_err'].append(semi_param_err_total)
    return cent_results_p

def post_param_agent_errors(agents):
    param_err = [agent.param_err_post_list for agent in agents]
    return param_err
def post_non_agent_errors(agents):
    non_param_err = [agent.non_param_err_post_list for agent in agents]
    return non_param_err
def post_semi_agent_errors(agents):
    semi_param_err = [agent.semi_param_err_post_list for agent in agents]
    return semi_param_err

def position_calculations(p, theta_in,velocity_in,plume):
    '''
        Using the ode45 calculator we are able to compute
        the positions of each agent after one time step
        according to the generated wind-field and heading
    '''
    ''' Implied Else '''
    t, y = calc_ode45(p['fixed_step_size'], theta_in,velocity_in, p)
    # print("y_ode",y)
    # write_y(i, y)
    # get r out of y
    r = y[:, :p["num_spatial_dims"]*p['num_part']]
    # get theta out of y
    theta = y[-1][-p["num_part"]*(p["num_spatial_dims"]-1):]
    # print("theta",theta)

    # get initial starting conditions for next iteration
    p['y_0'] = y[-1]
    r = r[-1]

    nsd = p['num_spatial_dims']
    column_dims = np.stack([r[i * nsd: ((i * nsd) + nsd)] for i in range(int(r.shape[0] / nsd))])

    # ''' We can quicken our computation time by using saved wind that's loaded from a file, or we can save new wind '''
    # if p['use_saved_wind']:  # pull the wind from the loaded dictionary object (key is agent.id, value is list of winds)
    #     f_field = p['loaded_wind'][p['counter_']]
    # else:
    #     f_field = get_beta(column_dims, p['boundary'], p)  # this is the normal version of our project
    #     if p['save_the_wind']:
    #         p['saving_wind'][p['counter_']] = f_field  # save off the wind with key as counter_ and value as np.array


    z = plume.get_feild_value(r)
    # z = get_beta(r, p['boundary'], p)

    if p['add_noise']:
        noise = np.random.randn(p['num_part'], 1) * np.sqrt(p['R_i'].real) + np.random.randn(p['num_part'],1) * np.sqrt(p['R_i'].imag * 1j)
        z = (z.transpose() + noise).flatten()

    return p, r, z, theta

def error_comparison_conditional(cent_non_param_err, cent_param_err, agents):
    if cent_non_param_err[-1] > agents[0].non_param_err_post[-1] or cent_non_param_err[-1] > agents[1].non_param_err_post[-1]:
        print("Non Post is better than Central!")
    if cent_non_param_err[-1] > agents[0].non_param_err_pre[-1] or cent_non_param_err[-1] > agents[1].non_param_err_pre[-1]:
        print("Non Pre was better than Central!")
    if cent_param_err[-1] > agents[0].param_err_post[-1] or cent_param_err[-1] > agents[1].param_err_post[-1]:
        print("Param Post is better than Central!")
    if cent_param_err[-1] > agents[0].param_err_pre[-1] or cent_param_err[-1] > agents[1].param_err_pre[-1]:
        print("Param Pre was better than Central!")

def write_y(i, y):
    name = '/Users/tannernorton/Documents/byu/masters/thesis/repos/wind_estimation/images/text_files/two/' + str(i) + '.txt'
    with open(name, "w") as file1:
        file1.write(str(y))

def print_details(p):
    print(colored("---Top of the Main Method For Wind Estimation---\n", 'green'))
    np.warnings.filterwarnings('ignore', category=np.VisibleDeprecationWarning)
    pretty_print_params(p)

def is_pos_def(x):
    return np.all(np.linalg.eigvals(x) > 0)

def get_distance(p1, p2):
    '''
    p1: comes in as (x,y) tuple
    p2: comes in as (x,y) tuple
    return dist: returns the Euclidean distance between the two points
    '''
    return ((p1[0] - p2[0])**2 + (p1[1] - p2[1])**2)**(1 / 2)
