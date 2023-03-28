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


    ''' Lists to store various values below '''
    all_data, alls_r, alls_z, r_s, z_s, r_s_1, z_s_1, all_r, all_z, my_file_size, clusters = [], [], [], [], [], [], \
                                                                                             [], [], [], [], []


    ''' Initialize Agents and their Dirs '''
    agents = create_agents(p)
    # p, agents = add_agent_dirs(p, agents)


    ''' Create lists of models for the number of agents we are using, each agent has their own model '''
    sparse_models, semi_SGPRs, central_models = create_GP_models(agents, p)


    ''' Perform live plotting if Bool True '''
    if p['redraw_plot']:
        fig, plt_ax, plt_positions, plt_greedy_rad = initialize_interactive_plots(agents, p)


    ''' Calculate length scale circle of significance radius '''
    significance_factor, length_scale, sigma_f, p['sig_radius'] = determine_sig_rad(p)
    p['low_sig_rad'] = special_determine_sig_rad(p['low_sig_factor'], p['length_scale'], p['sigma_f'])  #(sig_factor, length_scale, sig_f)
    print(f"Lower sig rad: {p['low_sig_rad']}")
    p['Lambda_change_threshold'] = estimate_Lambda_change_threshold(p['low_sig_factor'], p['low_sig_rad'], p)
    p['agent_send_trigger'] = estimate_Bhatta_distance_threshold(p['low_sig_factor'], p['low_sig_rad'], p)



    print(f"Loop {p['t_span'].shape[0]} Times")


    #create level set estimator for each agent
    level_set_estimators = initialize_level_sets(p)


    path_planner,theta_in = initialize_path_planners(agents,p)
    ''' Initialize Path Planning for the LawnMower option '''
    # if p['lawn_mower']:
    #     lawn_mowers, theta_in = initialize_lawn_mowers(agents, p)
    #     path_planner = lawn_mowers


    theta_in = np.zeros(p["num_part"])
    velocity_in = np.zeros(p["num_part"])#spline_path_planner.v_lower_limit*np.ones(p["num_part"])
    plot_index = 0


    num_steps_between_measurments = int(p['time_step_measurment']/p['time_step_ode'])

    num_steps_between_plots = int(p['time_step_plot']/p['time_step_ode'])
    time_steps_since_last_plot = 0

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


        ''' ------------------------------ SPARSE ----------------------------------------------- '''
        agents = decent_sparse_gpr_main(agents, sparse_models, p)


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
    
    return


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
