import sys
import time
import pickle
import numpy as np
import matplotlib as mpl
from simple_pid import PID
from termcolor import colored
import matplotlib.pyplot as plt
from ode import calc_ode45, get_beta
from matplotlib.patches import Rectangle
import matplotlib.animation as animation
from efficient_agent import create_agents
from osvgpr.osvgpr_main import main_osvgpr
from metrics.NCI import calc_non_cred_index
from metrics.estimation_metrics import ANEES
from path_planning.Controller import get_theta_from_controller
from centralized.main_centralized import centralized_main
from filters.consensus_filter import consensus_initialization
from decentralized.main_decentralized import decentralized_main
from utils import get_params, pretty_print_params, adjust_params, add_agent_dirs, get_spaced_X_Y
from plot_code.visualize import param_error_plot_comparisons, non_param_error_plot_comparisons, \
    uncertainty_comparisons, mean_summed_comparisons, semi_param_error_plot_comparisons, plot_matlab_errors, \
    animated_error_plots, all_methods_error_comparison, overall_run_plot, initialize_interactive_plots

#
# Methods for the whole file in order:
# main() - error_decrease_values() - post_param_agent_errors() - post_non_agent_errors() - post_semi_agent_errors()
# position_calculations() - error_comparison_conditional() - write_y() - print_details()
#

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



def main(p):
    print_details(p)

    all_data, alls_r, alls_z, r_s, z_s, r_s_1, z_s_1 = [], [], [], [], [], [], []

    cent_results_p = {}
    cent_results_p['norm_nees'], cent_results_p['semi_nees'], cent_results_p['coeffs_r'] = [], [], []
    cent_results_p['coeffs_i'], cent_results_p['coeffs_P'], cent_results_p['gpr_r'] = [], [], []
    cent_results_p['gpr_i'], cent_results_p['gpr_cov'], cent_results_p['semi_r'] = [], [], []
    cent_results_p['semi_i'], cent_results_p['semi_cov'] = [], []

    # Initializations
    agents = create_agents(p)
    p, agents = add_agent_dirs(p, agents)
    t_span = np.asarray([i * p['time_step'] for i in range(1 + p['num_samples'])])
    fixed_step_size = t_span[:2]
    cent_param_err, cent_non_param_err, cent_semi_param_err, cent_total_cov_sums, all_r, all_z = [], [], [], [], [], []
    non_param_err_total, semi_param_err_total, param_err_total, drop_counter, total_messages = 0, 0, 0, 0, 0
    p['cov_threshold_counter_'] = -1

    pids = [ PID(1.0, 0.2, 0.3) for _ in range(p['num_part']) ] # 1, 0.01, 0.1
    cfp = None
    if p['decentralized_filter'] == 'consensus':
        cfp = consensus_initialization(p)  # returns dictionary of parameters for the consensus filter

    ##### Interactive Plot Details #####
    if p['redraw_plot']:
        mpl.use('macosx')
        plt.ion()
        fig = plt.figure()
        plt_ax = fig.add_subplot(111)
        plt_ax, plt_positions, plt_final_goals, plt_greedy_rad = initialize_interactive_plots(plt_ax, agents, p)
    ##### Interactive Plot Details #####

    print("Loop %s Times" % str(t_span.shape[0]))
    for i in range( t_span.shape[0] ):

        ##### Interactive Plot Details #####
        if p['redraw_plot']: # and i % 2 == 0:  # only replots every even time step
            start = time.time()
            for iiter, agent in enumerate(agents):
                (ag_x, ag_y) = agent.get_current_position_as_xy()
                (g_x, g_y) = agent.get_final_goal_position_as_xy()
                plt_positions[iiter][0].set_xdata(ag_x)
                plt_positions[iiter][0].set_ydata(ag_y)
                plt_final_goals[iiter][0].set_xdata(g_x)
                plt_final_goals[iiter][0].set_ydata(g_y)
                if p['greedy_path_planning']:
                    plt_greedy_rad[iiter].center = ag_x, ag_y
            fig.canvas.draw()
            plt.pause(0.0001)
            fig.canvas.flush_events()
            print("-=-=-=-=-=-=-=-=-=-=-=-=-= The redraw stuff took: %s seconds" % str(time.time() - start))
        ##### Interactive Plot Details #####

        print(colored('\n---Iteration value: {0} ---'.format(i), 'cyan', attrs=['bold']))
        start = time.time()
        theta_in = get_theta_from_controller(agents, pids, p)
        print("Elapse Time for get_theta: %s" % str(time.time() - start))
        p, r, z, theta = position_calculations(p, t_span, fixed_step_size, theta_in)

        r_s.append(r[0])
        z_s.append(z[0][0])
        if p['num_part'] > 1:
            r_s_1.append(r[1])
            z_s_1.append(z[0][1])

        check_for_collisions(r, p)

        all_r.append(r)
        all_z.append(z)
        # save off the position and wind measurement in a vector
        p['measurements'] = np.asarray( [ r.real.transpose(), r.imag.transpose(), z.real, z.imag ], dtype=object )

        start = time.time()
        # ------------------------------ CENTRALIZED ------------------------------------------
        # non_param_err_total, semi_param_err_total, param_err_total, c_est_X, c_est_Y, non_cov, norm_nees, semi_nees, cen_x_hat2_r, cen_x_hat2_i = centralized_main( r, z, p )
        non_param_err_total, semi_param_err_total, param_err_total, cent_results_p = centralized_main(r, z, p, cent_results_p)

        if is_pos_def(cent_results_p['gpr_cov'][-1]):
            pass
        else:
            print("!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!")
        assert np.all(cent_results_p['gpr_cov'][-1]) > 0
        cent_total_cov_sums.append(np.sum(cent_results_p['gpr_cov'][-1]))
        cent_param_err.append(param_err_total)
        cent_non_param_err.append(non_param_err_total)
        cent_semi_param_err.append(semi_param_err_total)
        # ------------------------------ CENTRALIZED ------------------------------------------

        # ------------------------------ DECENTRALIZED ----------------------------------------
        agents, total_messages, drop_counter, cfp = decentralized_main(agents, r, z.flatten(), p, total_messages, drop_counter, cfp)
        # ------------------------------ DECENTRALIZED ----------------------------------------

        # ------------------------------ OSVGPR -----------------------------------------------
        # non_param_err_total, semi_param_err_total, param_err_total, non_cov = main_osvgpr( r, z, p )
        # ------------------------------ OSVGPR -----------------------------------------------
        print("Elapse Time for ALL Estimations: %s" % str(time.time() - start))
        if p['after_first_time_step']:
            p['after_second_time_step'] = True
        p['after_first_time_step'] = True
        p['counter_'] += 1

        # error_comparison_conditional(cent_non_param_err, cent_param_err, agents)

    if p['save_tune_data_from_main']:
        alls_r.append(r_s)
        alls_z.append(z_s)
        alls_r.append(r_s_1)
        alls_z.append(z_s_1)
        rr = [np.stack(alls_r[i]) for i in range(len(alls_r))]
        zz = [np.stack(alls_z[i]) for i in range(len(alls_z))]
        pos_meas = [(rr[i], zz[i]) for i in range(len(alls_r))]  # combines each run into a tuple
        # Get Actual Wind-Field Values at Test Points
        bound = p['boundary']
        [X, Y] = get_spaced_X_Y(p)
        beta = get_beta(X + Y * 1j, bound, p).reshape(X.shape)
        field = (p['a_r'], p['a_i'], beta)
        data = [field, pos_meas]
        all_data.append(data)
        all_data.append(data)
        # Save Data to file
        import os
        path = p['tune_data_dir']
        file = path + p['tune_data_file']
        if not (os.path.isdir(path)):
            os.mkdir(path)
        with open(file, "wb") as f:
            pickle.dump(all_data, f)  # pickle the data


    # Save off all agent positions
    a_pos = [[] for _ in range(all_r[0].shape[0])] # creates a list for each agent
    for row in all_r: # a row is a single time step in this case
        for i in range(row.shape[0]): # loop through each agent in a row
            a_pos[i].append(row[i])
    # plot position and quiver summary
    p['show_plots'] = False
    if p['show_plots'] or p['save_plots']:
        overall_run_plot(agents[0].semi_gp_x, agents[0].semi_gp_y, a_pos, p)
    p['show_plots'] = False


    error_decrease_values(param_err_total, semi_param_err_total, non_param_err_total, agents)

    print("Total Possible Messages: %s" % str(total_messages + drop_counter))
    print("Total Messages Sent: %s" % str(total_messages))
    print("Total Messages Dropped: %s" % str(drop_counter))

    total_dist = calculate_total_combined_distance(all_r, p['cov_threshold_counter_'], p)
    print("\nTotal_Distance Traveled by all agents combined: %s\tbefore total "
          "Uncertainty Threshold was reached at time step: %s" % (str(total_dist), str(p['cov_threshold_counter_'])))

    # ANEES
    all_semi_nees, all_norm_nees, all_dhif_nees = [], [], [] # the total nees for each agent
    for agent in agents:
        all_norm_nees.append( [r+i for r,i in zip(agent.r_norm_nees_list, agent.i_norm_nees_list)] )
        all_semi_nees.append( [r+i for r,i in zip(agent.r_semi_nees_list, agent.i_semi_nees_list)] )
        if p['nb'] == p['tb']:
            all_dhif_nees.append( [r+i for r,i in zip(agent.r_dhif_nees_list, agent.i_dhif_nees_list)] )

    semi_stacked = np.stack(all_semi_nees)
    norm_stacked = np.stack(all_norm_nees)
    if p['nb'] == p['tb']:
        dhif_stacked = np.stack(all_dhif_nees)
    semi_avg = np.mean(semi_stacked, axis=0)
    norm_avg = np.mean(norm_stacked, axis=0)
    if p['nb'] == p['tb']:
        dhif_avg = np.mean(dhif_stacked, axis=0)

    if p['nees_samples'] == p['num_samples']:
        # meaning this run can be included in our overall nees metric across M number of runs
        # create dictionary of lists to save
        pickle_dict = {}
        pickle_dict['central_gpr_nees'] = cent_results_p['norm_nees']
        pickle_dict['central_semi_gpr_nees'] = cent_results_p['semi_nees']
        pickle_dict['agent_gpr_nees'] = norm_avg
        pickle_dict['agent_semi_gpr_nees'] = semi_avg
        if p['nb'] == p['tb']:
            pickle_dict['agent_dhif_nees'] = dhif_avg
        file = p['nees_dir'] + p['run_name'] + '.py'
        with open(file, 'wb') as f:
            pickle.dump(pickle_dict, f)

    # # # # # # # # # # # # # # # # # # # Non-credible Indices Calculations # # # # # # # # # # # # # # # # # # #
    bound = p['boundary']
    [X, Y] = get_spaced_X_Y(p)
    beta = get_beta(X + Y * 1j, bound, p).reshape(X.shape)  # get true wind-field values for Test Set X_*
    cent_gpr_r_truth = (beta.real).flatten().reshape(cent_results_p['gpr_r'][0].shape[0], 1)  # flatten and reshape
    cent_gpr_i_truth = (beta.imag).flatten().reshape(cent_results_p['gpr_r'][0].shape[0], 1)

    #  Now stack and transpose our lists of estimates and covs for each timestep in this Monte Carlo Run
    c_g_r_est, c_g_i_est, c_g_P = prep_for_NCI( cent_results_p['gpr_r'], cent_results_p['gpr_i'], cent_results_p['gpr_cov'] )

    #  Run the determined number of NCI metrics
    r_gpr_nci_2, r_gpr_nci_3 = run_NCI_tests(cent_gpr_r_truth, c_g_r_est, c_g_P, [2, 3])
    i_gpr_nci_2, i_gpr_nci_3 = run_NCI_tests(cent_gpr_i_truth, c_g_i_est, c_g_P, [2, 3])

    c_s_r_est, c_s_i_est, c_s_P = prep_for_NCI(cent_results_p['semi_r'], cent_results_p['semi_i'], cent_results_p['semi_cov'])
    r_semi_nci_2, r_semi_nci_3 = run_NCI_tests(cent_gpr_r_truth, c_s_r_est, c_s_P, [2, 3])
    i_semi_nci_2, i_semi_nci_3 = run_NCI_tests(cent_gpr_i_truth, c_s_i_est, c_s_P, [2, 3])

    r_truth = p['a_r'].reshape(p['a_r'].shape[0], 1)  # get ground truth for parametric estimation
    i_truth = p['a_i'].reshape(p['a_i'].shape[0], 1)
    r_est, i_est, coeff_P = prep_for_NCI( cent_results_p['coeffs_r'], cent_results_p['coeffs_i'], cent_results_p['coeffs_P'] )

    r_nci_1, r_nci_2, r_nci_3 = run_NCI_tests(r_truth, r_est, coeff_P, [1, 2, 3])
    i_nci_1, i_nci_2, i_nci_3 = run_NCI_tests(i_truth, i_est, coeff_P, [1, 2, 3])

    nci_std = 3 / np.sqrt( len(cent_results_p['coeffs_r']) )  # this is the std upper bound for NCI-2 and std for NCI-3

    print("\nCentral Param NCI Results")
    print_NCI_results( [r_nci_1, r_nci_2, r_nci_3], "Central Param Reals" )
    print_NCI_results( [i_nci_1, i_nci_2, i_nci_3], "Central Param Imags" )
    print("\nCentral GPR NCI Results")
    print_NCI_results( [None, r_gpr_nci_2, r_gpr_nci_3], "Central GPR Reals" )
    print_NCI_results( [None, i_gpr_nci_2, i_gpr_nci_3], "Central GPR Imags")
    print("\nCentral Semi NCI Results")
    print_NCI_results( [None, r_semi_nci_2, r_semi_nci_3], "Central Semi Reals" )
    print_NCI_results( [None, i_semi_nci_2, i_semi_nci_3], "Central Semi Imags" )

    print("NCI STD: %s" % str(nci_std))

    for agent in agents:
        r_nci_1, r_nci_2, r_nci_3, i_nci_1, i_nci_2, i_nci_3, nci_std = agent.parametric_nci()
        print("\nParametric NCI Results for Agent %s" % str(agent.id))
        r_str_print = "Agent " + str(agent.id) + " Param Reals"
        i_str_print = "Agent " + str(agent.id) + " Param Imags"
        print_NCI_results([r_nci_1, r_nci_2, r_nci_3], r_str_print)
        print_NCI_results([i_nci_1, i_nci_2, i_nci_3], i_str_print)

        r_nci_2, r_nci_3, i_nci_2, i_nci_3, nci_std = agent.non_params_nci(semi=False)
        print("\nGPR NCI Results for Agent %s" % str(agent.id))
        r_str_print = "Agent " + str(agent.id) + " GPR Reals"
        i_str_print = "Agent " + str(agent.id) + " GPR Imags"
        print_NCI_results([None, r_nci_2, r_nci_3], r_str_print)
        print_NCI_results([None, i_nci_2, i_nci_3], i_str_print)

        r_nci_2, r_nci_3, i_nci_2, i_nci_3, nci_std = agent.non_params_nci(semi=True)
        print("\nSemi NCI Results for Agent %s" % str(agent.id))
        r_str_print = "Agent " + str(agent.id) + " Semi Reals"
        i_str_print = "Agent " + str(agent.id) + " Semi Imags"
        print_NCI_results([None, r_nci_2, r_nci_3], r_str_print)
        print_NCI_results([None, i_nci_2, i_nci_3], i_str_print)

        print("NCI STD: %s" % str(nci_std))

    # # # # # # # # # # # # # # # # # # # Non-credible Indices Calculations # # # # # # # # # # # # # # # # # # #



    if p['show_plots']:
        fig, (ax1, ax2) = plt.subplots(2) #(1,2)
        ax1.plot(cent_results_p['norm_nees'], color='orange', label='Central_GPR')
        ax1.legend()
        ax2.plot(norm_avg, color='orange', label='Agent_GPR')
        ax2.legend()
        ax1.set_title("Centralized GPR Nees")
        ax2.set_title("Avg Agent GPR Nees")
        plt.legend()
        plt.show()

        fig, (ax1, ax2) = plt.subplots(2) #(1,2)
        ax1.plot(cent_results_p['semi_nees'], color='blue', label='Central_Semi-GPR')
        ax1.legend()
        ax2.plot(semi_avg, color='blue', label='Agent_Semi-GPR')
        ax2.legend()
        ax1.set_title("Centralized Semi-GPR Nees")
        ax2.set_title("Avg Agent Semi-GPR Nees")
        plt.legend()
        plt.show()

    # --------------------------------------------- ANIMATION ----------------------------------------------------------
    if p['save_animations']:
        print(colored("Animating Errors...\n", 'blue'))
        Writer = animation.writers['ffmpeg']
        writer = Writer(fps=20, metadata=dict(artist='Me'), bitrate=1800)
        animated_error_plots(cent_param_err, post_param_agent_errors(agents), p, writer, 'Parametric')
        animated_error_plots(cent_non_param_err, post_non_agent_errors(agents), p, writer, 'Non-Parametric')
        animated_error_plots(cent_semi_param_err, post_semi_agent_errors(agents), p, writer, 'Semi-Parametric')

    # --------------------------------------------- ANIMATION ----------------------------------------------------------

    # param_error_plot_comparisons(cent_param_err, agents, p)
    # semi_param_error_plot_comparisons(cent_semi_param_err, agents, p)
    # non_param_error_plot_comparisons(cent_non_param_err, agents, p)
    # plot_matlab_errors()
    # uncertainty_comparisons(cent_total_cov_sums, agents, p)

    # all_methods_error_comparison(cent_param_err, cent_semi_param_err, cent_non_param_err, agents, p)
    # for agent in agents:
    #     agent.show()

    if p['show_plots']:
        all_methods_error_comparison(cent_param_err, cent_semi_param_err, cent_non_param_err, agents, p)
        param_error_plot_comparisons(cent_param_err, agents, p)
        semi_param_error_plot_comparisons(cent_semi_param_err, agents, p)
        non_param_error_plot_comparisons(cent_non_param_err, agents, p)
        uncertainty_comparisons(cent_total_cov_sums, agents, p)
        mean_summed_comparisons(agents, p)
    return

def print_NCI_results( nci, title_ ):
    for i in range(len(nci)):
        if nci[i] is None:
            continue
        print_str = title_ + " NCI " + str(i) + ": " + str(nci[i])
        print(print_str)

def run_NCI_tests(truth, est, cov, type_list):
    nci = []
    for i in range(len(type_list)):
        nci.append( calc_non_cred_index(truth, est, cov, type_list[i]) )
    return nci

def prep_for_NCI(est_r, est_i, cov):
    t_r_est = np.stack(est_r).transpose()
    t_i_est = np.stack(est_i).transpose()
    t_gpr_P = np.stack(cov).transpose()
    return t_r_est, t_i_est, t_gpr_P

def error_decrease_values(param_err_total, semi_param_err_total, non_param_err_total, agents):
    # Since we are working with error, we want to find the percentage decrease of the two error values
    # --------------------------------------------- CENTRALIZED --------------------------------------------------------
    parametric_decrease = (param_err_total - semi_param_err_total) / param_err_total
    non_parametric_decrease = (non_param_err_total - semi_param_err_total) / non_param_err_total
    print("Centralized Error Decreased Compared to Parametric by %f%%" % (100 * parametric_decrease))
    print("Centralized Error Decreased Compared to Non-Parametric by %f%%" % (100 * non_parametric_decrease))
    # --------------------------------------------- CENTRALIZED --------------------------------------------------------

    # --------------------------------------------- DECENTRALIZED ------------------------------------------------------
    for agent in agents:
        parametric_decrease = (agent.param_error - agent.semi_error) / agent.param_error
        non_parametric_decrease = (agent.non_param_error - agent.semi_error) / agent.non_param_error
        print("Agent %d Error Decreased Compared to Parametric by %f%%" % (agent.id, (100 * parametric_decrease)) )
        print("Agent %d Error Decreased Compared to Non-Parametric by %f%%" % (agent.id, (100 * non_parametric_decrease)) )
    # --------------------------------------------- DECENTRALIZED ------------------------------------------------------

def calculate_total_combined_distance(all_r, time_step, p):
    '''
        Calculates total combined distance traveled by all agents stopping at time_step
    '''
    if time_step == -1:
        return " Threshold Never Reached "
    xy_pos = [[] for _ in range(p['num_part'])]
    # Turn positions into xy tuples
    for iter, row in enumerate(all_r):
        if iter > time_step:
            break
        for i in range(p['num_part']):
            xy_pos[i].append((row[i].real, row[i].imag))
    # Turn positions into xy tuples
    # Calc Distance for each agent separately
    all_dists = []
    for i in range(p['num_part']):
        all_dists.append([get_distance(xy_pos[i][j], xy_pos[i][j + 1]) for j in range(len(xy_pos[i]) - 1)])
    # Calc Distance for each agent separately
    # Sum up total distances for all agents combined
    sums = [sum(dist) for dist in all_dists]
    total_dist = sum(sums)
    return total_dist


def post_param_agent_errors(agents):
    param_err = [agent.param_err_post_list for agent in agents]
    return param_err
def post_non_agent_errors(agents):
    non_param_err = [agent.non_param_err_post_list for agent in agents]
    return non_param_err
def post_semi_agent_errors(agents):
    semi_param_err = [agent.semi_param_err_post_list for agent in agents]
    return semi_param_err

def position_calculations(p, t_span, fixed_step_size, theta_in):
    t, y = calc_ode45(fixed_step_size, theta_in, p)
    # write_y(i, y)
    # get r out of y
    r = y[:, :p['num_part']]
    # get theta out of y
    theta = y[:, p['num_part']:2 * p['num_part']]

    # get initial starting conditions for next iteration
    p['y_0'] = y[-1]
    r = r[-1]
    z = get_beta(r, p['boundary'], p)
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

def check_for_collisions(positions, p):
    '''
    This method is more of an omniscient view to see if a collision has occurred, i.e. path planning failed
    '''
    for i, pos in enumerate(positions): # contains the positions for each agent
        for j, o_pos in enumerate(positions): # loop through other agent positions
            if i == j:
                continue
            dist = get_distance( (pos.real, pos.imag), (o_pos.real, o_pos.imag) )
            if dist <= p['collision_radius']:
                raise Exception("*!*!*!*!*!* A COLLISION HAS OCCURRED at time step: %s *!*!*!*!*!*!" % str(p['counter_']))
    return

if __name__ == '__main__':
    # import matplotlib as mpl
    # import matplotlib.pyplot as plt
    # import numpy as np
    # import time
    #
    # mpl.use('macosx')
    # x = np.linspace(0, 6 * np.pi, 100)
    # y = np.sin(x)
    #
    # # You probably won't need this if you're embedding things in a tkinter plot...
    # plt.ion()
    #
    # fig = plt.figure()
    # ax = fig.add_subplot(111)
    # line1, = ax.plot(x, y, 'r-')  # Returns a tuple of line objects, thus the comma
    #
    # for phase in np.linspace(0, 10 * np.pi, 500):
    #     line1.set_ydata(np.sin(x + phase))
    #     fig.canvas.draw()
    #     plt.pause(0.0001)
    #     fig.canvas.flush_events()


    # np.warnings.filterwarnings('error', category=np.VisibleDeprecationWarning)
    p = get_params()
    p = adjust_params(p)
    if p['stdout_to_file']:
        file_ = p['runs_dir'] + p['run_name'] + "/out.txt"
        sys.stdout = open(file_, 'w')
    start = time.time()
    main(p)
    print("The main method took: %s seconds" % str(time.time()-start))
    sys.exit(0)