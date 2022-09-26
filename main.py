# import os
import sys
import time
import copy
import json
import struct
import socket
import random
import pickle
import signal
import warnings
import subprocess
import numpy as np
import socketserver

import matplotlib.pyplot as plt

import scipy.stats.qmc

from ode import get_beta
# from simple_pid import PID
from termcolor import colored
warnings.filterwarnings("ignore")
from threading import Thread, Lock
from efficient_agent import create_agents
from torch.utils.tensorboard import SummaryWriter
from multiplex.multiplex_class import multiplexing
from multiplex.multi_main import multiplexing_option
from multiplex.server_of_socketserver import start_stuff
from utils import get_params, adjust_params, add_agent_dirs
from semi_sparse.semi_sparse_main import semi_sparse_main_method
from Messages.message_logic import logic_send_information_between_agents
from centralized.main_centralized import centralized_main, update_centralized_models
from sparse.dec_sgpr_main import decent_sparse_gpr_main, send_information_between_agents, \
    decentralized_predictions, SGPR_re_clustering_check

from plot_code.visualize import param_error_plot_comparisons, non_param_error_plot_comparisons, \
    uncertainty_comparisons, mean_summed_comparisons, semi_param_error_plot_comparisons, plot_matlab_errors, \
    all_methods_error_comparison, overall_run_plot, initialize_interactive_plots, plot_NEES, redraw_positions, \
    semi_mean_variance_plots, gpr_mean_variance_plots, sigma_3_a1, modded_sigma_3_a1, all_times_comparison, \
    all_traces_comparison, bhatta_comparison, wind_var_plot, avg_times_comparison, video_plot, inducing_vid, \
    visualize_cov, current_state_fs_agents_non_tuple, sent_messages_visual, agent_message_sending_memory, \
    agent_message_size_per_time_step, plot_inducing_points, temporary_times_comps, pairwise_distances, \
    all_methods_trace_comparison,plot_path_planning,plot_level_set_error,plot_path_planning_level_sets

from support_methods.main_support import print_details, save_tune_data_from_main, \
    position_calculations, check_for_collisions, error_decrease_values, NCI_results, \
    calculate_total_combined_distance, get_all_agent_positions, animation_saving, pickle_nees, \
    ANEES_calculation, post_centralized_if_and_appends, pickle_nci, get_all_agent_measurements, \
    plot_if_3D, write_stdout, set_empty_lists_for_cent_p, get_cfp, determine_sig_rad, create_GP_models, \
    initialize_lawn_mowers, perform_path_planning, update_agents_path_planning, save_measurements, video_plot, \
    write_to_tensorboard, analyze_Lambda_matrices, special_determine_sig_rad, estimate_Lambda_change_threshold, \
    estimate_Bhatta_distance_threshold, save_off_agent_info_to_file, initialize_path_planners,get_total_dist_traveled

import pickle

from level_set_estimation.gaussian_plume import gaussianPlume

from level_set_estimation.level_set_estimation_main import initialize_level_sets,update_level_sets

# # -------------- MULTI-THREADING --------------
# # GLOBALS
# global received_dict
# global listen_bool
# received_dict = {}
# listen_bool = True
# # -------------- MULTI-THREADING --------------

def main(p):
    '''
        def main(p, lock=None) is the method that directs the flow of each
        test, it calls all the sub-processes for each test
        - p is a var that comes in as a dictionary with keys that are strings
        with names corresponding to what is set in utils.py
        - lock=None is used for the multi-threading section...not sure if
        it is currently being used
    '''
    plume = gaussianPlume(p['num_plume_centers'], p)
    # plume.plot_feild(20)
    if p['measure_plume']:
        # print(p['test_point_beta'].shape)
        p['test_point_beta'] = plume.get_feild_value_xy(p['want'][:, 0], p['want'][:, 1])
        # print(p['test_point_beta'])
        # print(p['test_point_beta'].shape)

    ''' Print parameters of the run to record what was set for these results '''
    print_details(p)

    plot_if_3D(p)

    ''' Lists to store various values below '''
    all_data, alls_r, alls_z, r_s, z_s, r_s_1, z_s_1, all_r, all_z, my_file_size, clusters = [], [], [], [], [], [], \
                                                                                             [], [], [], [], []

    ''' Create lists and dicts to store our centralized results '''
    cent_results_p = set_empty_lists_for_cent_p()

    ''' Initialize Agents and their Dirs '''
    agents = create_agents(p)
    # p, agents = add_agent_dirs(p, agents)

    ''' Create counter variables '''
    non_err_total, semi_err_total, param_err_total, drop_counter, total_messages = 0, 0, 0, 0, 0

    ''' Create lists of models for the number of agents we are using, each agent has their own model '''
    sparse_models, semi_SGPRs, central_models = create_GP_models(agents, p)

    ''' Returns dictionary of parameters for the consensus filter '''
    cfp = get_cfp(p)

    ''' Perform live plotting if Bool True '''
    if p['redraw_plot']:
        fig, plt_ax, plt_positions, plt_greedy_rad = initialize_interactive_plots(agents, p)

    ''' Set up TensorBoard SummaryWriter '''
    writer = SummaryWriter(log_dir=p['t_board_dir'])

    ''' Calculate length scale circle of significance radius '''
    significance_factor, length_scale, sigma_f, p['sig_radius'] = determine_sig_rad(p)
    p['low_sig_rad'] = special_determine_sig_rad(p['low_sig_factor'], p['length_scale'], p['sigma_f'])  #(sig_factor, length_scale, sig_f)
    print(f"Lower sig rad: {p['low_sig_rad']}")
    p['Lambda_change_threshold'] = estimate_Lambda_change_threshold(p['low_sig_factor'], p['low_sig_rad'], p)
    p['agent_send_trigger'] = estimate_Bhatta_distance_threshold(p['low_sig_factor'], p['low_sig_rad'], p)



    print(f"Loop {p['t_span'].shape[0]} Times")


    #create level set estimator for each agent
    level_set_estimators = initialize_level_sets(p)


    ###Grant's path planning initialization
    # waypoints =np.array([[0,0],[20,20],[45,15],[5,45],[45,45],[40,0],[25,25],[30,5],[5,30],[45,30],[26,45]])
    # waypoints = np.array([[0, 0], [950, 950], [950, 50], [50, 950], [500, 500], [20, 500], [500, 20], [950, 500], [500, 950], [800, 600]])
    # waypoints = np.array([[[45, 25], [5, 45], [45, 45], [5, 45], [45, 45], [5, 5]],[[25, 45],[45, 5], [5, 25], [45, 5], [5, 45], [45, 45], [5, 5]],[[5, 45],[5, 25], [35, 45], [25, 5], [25, 45], [45, 24], [18, 16]]])
    # # waypoints = np.array([[[45, 4], [5, 45], [45, 5], [45, 45], [45, 5], [5, 5],[45, 4], [5, 45], [45, 5], [45, 45], [45, 5], [5, 5],[45, 4], [5, 45], [45, 5], [45, 45], [45, 5], [5, 5],],[[45, 45],[5, 5], [5, 45], [45, 5], [5, 45], [45, 45], [5, 5]],[[5, 45],[5, 25], [35, 45], [25, 5], [25, 45], [45, 24], [18, 16]]])
    # waypoints = np.array([[[40,40], [10, 40], [40, 10], [40, 40], [40, 10], [10, 10],[40, 10]],
    #                       [[10, 40],[40, 40], [40, 10], [10, 10], [10, 40], [40, 40], [10, 10]]])
    # waypoints = np.array([[[45, 5], [10, 40], [40, 10], [40, 40], [40, 10], [10, 10],[40, 10]],
    #                       [[45, 45],[10, 10], [10, 40], [40, 10], [10, 40], [40, 40], [10, 10]],
    #                       [[5, 45],[5, 25], [35, 45], [25, 5], [25, 45], [45, 24], [18, 16]]])



    # num_waypoints = 50
    # waypoints = np.zeros((num_waypoints,p['num_spatial_dims']))
    # for i in range(num_waypoints):
    #     waypoints[i,:] = np.random.uniform(5,45,(1,2))

    # sampler = scipy.stats.qmc.LatinHypercube(2,seed=1)
    # waypoints = sampler.random(n=50)
    # waypoints = scipy.stats.qmc.scale(waypoints,[2,2],[p['boundary']-2,p['boundary']-2])

    # print("waypoints", waypoints)

    # waypoints = np.array([[10 , 10], [85 , 85], [85 , 15]])

    # waypoints = np.array([[5, 5], [45, 45], [45, 15],
    #                       [15, 45], [20, 40], [40, 10], [8, 40], [12, 2]])
    # locations = np.array([[10 + 10j], [85 + 85j], [85 + 15j],
    #                       [15 + 85j], [20 + 60j], [90 + 40j]], dtype=complex)
    #

    #
    # routes = get_vehicle_routes(waypoints, p["num_part"], 0)
    path_planner,theta_in = initialize_path_planners(agents,p)
    ''' Initialize Path Planning for the LawnMower option '''
    if p['lawn_mower']:
        lawn_mowers, theta_in = initialize_lawn_mowers(agents, p)
        path_planner = lawn_mowers


    theta_in = np.zeros(p["num_part"])
    velocity_in = np.zeros(p["num_part"])#spline_path_planner.v_lower_limit*np.ones(p["num_part"])
    plot_index = 0


    num_steps_between_measurments = int(p['time_step_measurment']/p['time_step_ode'])

    num_steps_between_plots = int(p['time_step_plot']/p['time_step_ode'])
    time_steps_since_last_plot = 0
    path_replan_trigger = True

    MSE_plot = []
    previous_r = []
    previous_y0 = []
   
    dist_list = []
    dist_traveled = 0

    path_planning_time_list = []
    for i in range(p['num_iterations']):
        ''' --- Interactive Plot Details --- '''
        if p['redraw_plot']: # and i % 2 == 0:  # only replots every even time step
            plt_positions, plt_greedy_rad, fig = redraw_positions(agents, plt_positions, plt_greedy_rad, fig, p)

        print(colored('\n---Iteration value: {0} ---'.format(i), 'cyan', attrs=['bold']))

        ''' Get the correct heading according to our path planning '''
        # theta_in, agents = perform_path_planning(agents, lawn_mowers, theta_in, p)


        ''' ------------------------------ Spline IPP --------------------------------------------- '''
        time_steps_since_last_measurment = 0

        
        while time_steps_since_last_measurment < num_steps_between_measurments:

            if i == 0:
                p, r, z, theta = position_calculations(p, theta_in, velocity_in,plume)
                time_steps_since_last_measurment = num_steps_between_measurments
                previous_r = r
                previous_y0 = p['y_0']
            else:
                time_steps_since_last_measurment += 1
                time_steps_since_last_plot += 1
                
                start = time.time()
                theta_in, velocity_in, agents = perform_path_planning(agents, path_planner, sparse_models, theta_in, p) 
                path_planning_time = time.time()-start
                
                p, r, z, theta = position_calculations(p, theta_in, velocity_in,plume)
                path_planning_time_list.append(path_planning_time)
                dist_traveled += get_total_dist_traveled(previous_r,r,p)
                if np.isnan(p['y_0']).any():
                    p['y_0'] = previous_y0
                # print(r)
                previous_r = r
                previous_y0 = p['y_0']
                for g,agent in enumerate(agents):
                    agent.past_path.append(r[2*g:2*g+2])


            # if time_steps_since_last_plot > num_steps_between_plots and p['plot_path_planner_live']:
            if i == p['num_iterations'] - 1 and p['plot_path_planner_live'] and plot_index == 0:
                file = p['plot_path_planner_dir'] + str(p['random_seed']) + ".eps"
                time_steps_since_last_plot = 0
                plot_path_planning_level_sets(level_set_estimators[0], path_planner, agents, p, file)
                    # plot_path_planning(sparse_models[0], agents, p, file, i, path_planner)
                    # plot_path_planning(sparse_models[0], agents, p, file, i, spline_path_planners,plot_plume=True)

                plot_index += 1
            ''' Update all agent positions and path planning info '''
            agents = update_agents_path_planning(agents, r, z, theta, p)


        dist_list.append(dist_traveled)

        ''' Update all agent positions and path planning info '''
        agents = update_agents_path_planning(agents, r, z, theta, p)


        ''' Save off measurements/calculations '''
        all_r, all_z, p['measurements'] = save_measurements(r, z, all_r, all_z)

        ''' ------------------------------ CENTRALIZED ------------------------------------------ '''

        # print("Starting centralized...")
        # s_time = time.time()
        # central_models = update_centralized_models(r, z, p, cent_results_p, theta[-1].real, central_models)
        # print("Centralized ended...\t %s seconds" % str(time.time() - s_time))

        ''' OLD CENTRALIZED CALCULATION STUFFS '''
        # non_err_total, semi_err_total, param_err_total, cent_results_p = centralized_main(r, z, p, cent_results_p, central_models, theta[-1].real)
        # cent_results_p = post_centralized_if_and_appends(cent_results_p, param_err_total, non_err_total, semi_err_total)

        ''' ------------------------------ CENTRALIZED ------------------------------------------ '''


        # ''' ------------------------------ DECENTRALIZED ---------------------------------------- '''
        # print("Staring decentralized...")
        # s_time = time.time()
        # agents, total_messages, drop_counter, cfp = decentralized_main(agents, r, z.flatten(), p, total_messages, drop_counter, cfp)
        # print("Decentralized ended...\t %s seconds" % str(time.time()-s_time))
        # ''' ------------------------------ DECENTRALIZED ---------------------------------------- '''

        ''' ------------------------------ SPARSE ----------------------------------------------- '''
        agents = decent_sparse_gpr_main(agents, sparse_models, p)

        ''' ------------------------------ SEMI-GPR --------------------------------------------- '''
        # agents = semi_sparse_main_method(agents, semi_SGPRs, p)

        ''' ---- Send Inducing Point Distribution and Dec Predictions for SPARSE ONLY ---- '''
        if p['run_dec_sgpr']:
            # Message Passing
            if p['use_multiplexing']:
                agents, sparse_models, my_file_size = multiplexing_option(agents, sparse_models, my_file_size, p)
            else:
                # agents, sparse_models = send_information_between_agents(agents, sparse_models, p)
                agents, sparse_models = logic_send_information_between_agents(agents, sparse_models, p)

            agents, sparse_models = decentralized_predictions(agents, sparse_models, p)

            # This makes the optimized cent version have the same inducing points as the clustered agents
            # if p['counter_'] > 5:
            #     all_inds = [s_m.inducing_points for s_m in sparse_models]
            #     central_models['opt_sgpr'].inducing_pos = np.concatenate(([l for l in all_inds]), axis=0)

        agents, sparse_models = SGPR_re_clustering_check(agents, sparse_models, p)

        # print(f"sparse_models[0].Lambda.shape: {sparse_models[0].Lambda.shape}\tsparse_models[0].inducing_points.shape: {sparse_models[0].inducing_points.shape}")
        # print(f"sparse_models[1].Lambda.shape: {sparse_models[1].Lambda.shape}\tsparse_models[1].inducing_points.shape: {sparse_models[1].inducing_points.shape}")
        # print(f"sparse_models[2].Lambda.shape: {sparse_models[2].Lambda.shape}\tsparse_models[2].inducing_points.shape: {sparse_models[2].inducing_points.shape}")

        agents = video_plot(agents, r, theta, sparse_models, p)

        if p['counter_'] > 120 and p['counter_'] in agents[0].clustered_at and False:
            plot_inducing_points(agents, sparse_models, p['sig_radius'], p)  # this will plot inducing and data for recent clustering events
            # IMPORTANT: don't forget to get rid of this if statement, but you still need to figure out the overlap
            # IMPORTANT: stuff, also don't forget that you changed how the waypoints works for one agent.
            # IMPORTANT: Next you'll need to implement the actual new message passing system that only does pieces of Lambda

        # print("Elapse Time for ALL Estimations: %s" % str(time.time() - start))
        p['after_first_time_step'] = True
        p['counter_'] += 1

        ''' Write to tensorboard '''
        # write_to_tensorboard(writer, agents, cent_results_p, central_models, p)

        MSE_plot.append(agents[0].sparse_err)

        level_set_estimators = update_level_sets(sparse_models,level_set_estimators)


        ''' END OF FOR LOOP FOR TIME STEPS '''


    # print(dist_list)
    "Grant's MSE plotting"
    # tmp = np.linspace(0,len(path_planning_time_list),len(path_planning_time_list))
    # plt.plot(tmp,path_planning_time_list)
    # plt.show()
    if p['save_LSE_hist']:
        if p['lawn_mower']:
            filename = p['runs_dir'] + p['run_directory_name'] + '/lawn_mower/f1/' + str(p['random_seed'])
            outfile = open(filename, 'wb')
            pickle.dump(level_set_estimators[0].f1_score_history, outfile)
            outfile.close()
            filename = p['runs_dir'] +  p['run_directory_name'] + '/lawn_mower/percent_correct/' + str(p['random_seed'])
            outfile = open(filename, 'wb')
            pickle.dump(level_set_estimators[0].percent_correct_history, outfile)
            outfile.close()
            filename = p['runs_dir'] +  p['run_directory_name'] + '/lawn_mower/dist/' + str(p['random_seed'])
            outfile = open(filename, 'wb')
            pickle.dump(dist_list, outfile)
            outfile.close()
        elif p['greedy']:   
            filename = p['runs_dir'] +  p['run_directory_name'] + '/greedy/f1/' + str(p['random_seed'])
            outfile = open(filename, 'wb')
            pickle.dump(level_set_estimators[0].f1_score_history, outfile)
            outfile.close()
            filename = p['runs_dir'] +  p['run_directory_name'] + '/greedy/percent_correct/' + str(p['random_seed'])
            outfile = open(filename, 'wb')
            pickle.dump(level_set_estimators[0].percent_correct_history, outfile)
            outfile.close()
            filename = p['runs_dir'] +  p['run_directory_name'] + '/greedy/dist/' + str(p['random_seed'])
            outfile = open(filename, 'wb')
            pickle.dump(dist_list, outfile)
            outfile.close()
        elif p['spline_ipp']:
            filename = p['runs_dir'] + p['run_directory_name'] + '/spline/f1/' + str(p['random_seed'])
            outfile = open(filename, 'wb')
            pickle.dump(level_set_estimators[0].f1_score_history, outfile)
            outfile.close()
            filename = p['runs_dir'] + p['run_directory_name'] + '/spline/percent_correct/' + str(p['random_seed'])
            outfile = open(filename, 'wb')
            pickle.dump(level_set_estimators[0].percent_correct_history, outfile)
            outfile.close()
            filename = p['runs_dir'] + p['run_directory_name'] + '/spline/dist/' + str(p['random_seed'])
            outfile = open(filename, 'wb')
            pickle.dump(dist_list, outfile)
            outfile.close()
    
    # filename = 'runs/saved_data/lawn_mower_LSE_f1'
    # infile = open(filename, 'rb')
    # lawn_mower_percent_correct = pickle.load(infile)
    # infile.close()
    # 
    # filename = 'runs/saved_data/greedy_LSE_f1'
    # infile = open(filename, 'rb')
    # greedy_percent_correct = pickle.load(infile)
    # infile.close()
    # file = 'runs/LSE_plots/test_f1' + '.png'
    # level_set_errors = [lawn_mower_percent_correct,greedy_percent_correct,level_set_errors[0].f1_score_history]
    # labels = ['lawn mower', 'greedy','spline']
# 
    # plot_level_set_error(level_set_errors,labels,file)
    # if p['save_tune_data_from_main']:  # saves this run's data to tune data file for use in tuning
    #     save_tune_data_from_main(alls_r, alls_z, r_s, z_s, r_s_1, z_s_1, all_data, p)
    #
    # a_pos = get_all_agent_positions(all_r, p)  # Gets all agent positions in list of lists
    #
    # print("Total Possible Messages: %s" % str(total_messages + drop_counter))
    # print("Total Messages Sent: %s" % str(total_messages))
    # print("Total Messages Dropped: %s" % str(drop_counter))
    #
    # print(f"Boundary space: {p['boundary']} with radius: {p['sig_radius']} with length scale: {p['length_scale']}")
    # for sparse_model in sparse_models:
    #     print(f"Agent: {sparse_model.id} ended with a total number of inducing points: {sparse_model.inducing_points.shape}")
    #
    # if p['use_multiplexing']:
    #     file_title = p['runs_dir'] + p['run_name'] + "/" + str(agents[0].uuid) + "_file_sizes.txt"
    #     with open(file_title, 'w') as f:
    #         for item in my_file_size:
    #             f.write("%s\n" % item)
    #
    # total_dist = calculate_total_combined_distance(all_r, p['cov_threshold_counter_'], p)
    # print("\nTotal_Distance Traveled by all agents combined: %s\tbefore total "
    #       "Uncertainty Threshold was reached at time step: %s" % (str(total_dist), str(p['cov_threshold_counter_'])))
    #
    #
    # # writes all of agent 0's position to a file
    # # with open("./pos_meas_05.py", 'wb') as f:
    # #     pos = agents[0].all_r
    # #     meas = agents[0].all_z
    # #     all_them = np.stack( (np.asarray(pos), np.asarray(meas)), axis=1)
    # #     pickle.dump(all_them, f)
    #
    # # --------------------------------------------- ANIMATION ----------------------------------------------------------
    # if p['save_animations']:
    #     animation_saving(agents, cent_results_p['cent_param_err'], cent_results_p['cent_non_param_err'], cent_results_p['cent_semi_param_err'], p)
    # # --------------------------------------------- ANIMATION ----------------------------------------------------------
    #
    # # --------------------------------------------- VISUALIZE ----------------------------------------------------------
    # # semi_mean_variance_plots(cent_results_p, agents, p)
    # # gpr_mean_variance_plots(cent_results_p, agents, p)
    # if p['nb'] == p['tb']:
    #     sigma_3_a1(cent_results_p['coeff_abs_err'], cent_results_p['coeff_diag_P'], 'central', p)
    #     # modded_sigma_3_a1(cent_results_p['coeff_abs_err'], cent_results_p['coeff_diag_P'], 'central', p)
    #     sigma_3_a1(agents[0].p_abs_err, agents[0].p_a, agents[0].id, p)
    #     # modded_sigma_3_a1(agents[0].p_abs_err, agents[0].p_a, agents[0].id, p)
    #     # sigma_3_a1(agents, p)
    #     # modded_sigma_3_a1(agents, p)
    #
    # ''' Here we analyze the lists of Lambda matrices for each matrix to determine how much they change over time '''
    # # pairwise_distances(agents, p)
    # # analyze_Lambda_matrices(agents, p)
    # for agent in agents:
    #     print(f"Agent {agent.id} clustered at timestep(s):\n{agent.clustered_at}")
    #
    #
    # p['show_plots'] = False
    # if p['show_plots']:
    #     all_methods_error_comparison(cent_results_p['cent_param_err'], cent_results_p['cent_semi_param_err'], cent_results_p['cent_non_param_err'], agents, p)
    #     param_error_plot_comparisons(cent_results_p['cent_param_err'], agents, p)
    #     semi_param_error_plot_comparisons(cent_results_p['cent_semi_param_err'], agents, p)
    #     non_param_error_plot_comparisons(cent_results_p['cent_non_param_err'], agents, p)
    #     uncertainty_comparisons(cent_results_p['cent_total_cov_sums'], agents, p)
    #     mean_summed_comparisons(agents, p)
    #     plot_matlab_errors()
    #     if p['run_dec_param'] and p['run_dec_semi_exact']:
    #         overall_run_plot(agents[0].semi_gp_x, agents[0].semi_gp_y, a_pos, p)
    # p['show_plots'] = False
    # # overall_run_plot(agents[0].dec_sgpr_r, agents[0].dec_sgpr_i, a_pos, p)
    # # all_methods_error_comparison(cent_results_p['cent_param_err'], cent_results_p['cent_semi_param_err'],
    # #                              central_models['exact'].all_errors, cent_results_p['cent_sparse_gpr_err'],
    # #                              cent_results_p['cent_semi_sgpr_err'], central_models['opt_sgpr'].all_errors,
    # #                              agents, p)
    # all_methods_trace_comparison(central_models['exact'].all_traces, central_models['opt_sgpr'].all_traces, agents, p)
    # temporary_times_comps(central_models['exact'].all_times, central_models['opt_sgpr'].all_times, agents, p)
    #
    # p['show_plots'] = True
    # plot_inducing_points(agents, sparse_models, p['sig_radius'], p)
    #
    # p['show_plots'] = False
    # p['save_plots'] = True
    # if False:
    #     sent_messages_visual(agents, p)
    # agent_message_sending_memory(agents, p)
    # agent_message_size_per_time_step(agents, p)
    # if p['super_save']:
    #     save_off_agent_info_to_file(agents, sparse_models, p)
    # for agent in agents:
    #     print(f"Agent: {agent.id} sent an average of {sum(agent.memory_list)/len(agent.memory_list)} KB "
    #           f"per timestep for {p['counter_']} timesteps and the highest memory timestep was "
    #           f"{max(agent.memory_list)} KB")
    #     non_zero = 0
    #     for step in agent.memory_list:
    #         if step > 0:
    #             non_zero += 1
    #     print(f"Agent: {agent.id} sent {non_zero} messages")
    # print(f"file times: {p['file_times']}")
    #
    # # --------------------------------------------- VISUALIZE ----------------------------------------------------------
    # print(f"!!!!!!!!!!!!!!!!!!!!! cent_results_p['central_time_step_cluster']: {cent_results_p['central_time_step_cluster']}")
    # print(f"Total times clustered: {len(cent_results_p['central_time_step_cluster'])}")
    # if p['num_spatial_dims'] == 3 and False:
    #     current_state_fs_agents_non_tuple(r, theta, "test", p, pathsx=agents[0].path_coordsx, pathsy=agents[0].path_coordsy,
    #                                       pathsz=agents[0].path_coordsz)
    #     current_state_fs_agents_non_tuple(r, theta, "test", p, pathsx=agents[1].path_coordsx, pathsy=agents[1].path_coordsy,
    #                                       pathsz=agents[1].path_coordsz)
    #
    # ''' save off the wind into a new file '''
    # if p['save_the_wind']:
    #     with open(p['saved_wind_file'], 'wb') as handle:
    #         pickle.dump(p['saving_wind'], handle, protocol=pickle.HIGHEST_PROTOCOL)
    return

# IMPORTANT: NOTE THAT WE ARE NOT ADDING NOISE TO OUR MEASUREMENTS RIGHT NOW, MAKE SURE YOU CHANGE THAT FOR THE TESTS

if __name__ == '__main__':
    '''
        The __main__ will: 
        1). Gather the parameters for the run
        2). Perform multi-threading for TX2 tests
        3). Call the main() method for the actual run
        4). Time the whole run to see how fast it was
    '''

    ''' 
        Gather the parameters i.e. get them from argparse
        Adjust the params meaning build K_ss and the 'want' var etc.
    '''
    start_seed = 165
    end_seed = 199
    # start_alpha = 0
    # end_alpha = 1
    # num_alpha = 11
    # alpha_list = np.linspace(start_alpha,end_alpha,num_alpha)
    alpha_list = [0.9]
    print(alpha_list)
    

    random_seed_list = np.linspace(start_seed,end_seed,abs(start_seed-end_seed)+1)
    # random_seed_list = [103]
    print(random_seed_list)


    for i in range(len(random_seed_list)):
        for k in range(len(alpha_list)):
            random_seed = int(random_seed_list[i])
            print(random_seed)
            print(alpha_list[k])
            # p = get_params()
            # p['random_seed'] = random_seed
            # p['path_planner'] = 'lawn_mower'
            # p['run_directory_name'] = 'monte_carlo/alpha_test/' + str(alpha_list[k]) 
            # p['alpha'] = alpha_list[k]
            # p = adjust_params(p)
        
            # main(p)
            p = get_params()
            p['random_seed'] = random_seed
            p['path_planner'] = 'greedy'
            p['run_directory_name'] = 'monte_carlo/alpha_test_new_4_agents/' + str(alpha_list[k]) 
            p['alpha'] = alpha_list[k]
            p = adjust_params(p)
            main(p)

            p = get_params()
            p['random_seed'] = random_seed
            p['path_planner'] = 'spline_no_waypoints'
            p['run_directory_name'] = 'monte_carlo/alpha_test_new_4_agents/' + str(alpha_list[k]) 
            p['alpha'] = alpha_list[k]
            p = adjust_params(p)
            print("alpha",p['alpha'])
            main(p)



    # print("The main method took: %s seconds" % str(time.time()-start))
