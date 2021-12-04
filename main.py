import os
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
from ode import get_beta
from simple_pid import PID
from termcolor import colored
warnings.filterwarnings("ignore")
from threading import Thread, Lock
from message import JSON_Message_SGPR
from gpr.gp import murphy_semi_method
from sparse.sparse_GPR import sparse_gpr
from efficient_agent import create_agents
from osvgpr.osvgpr_main import main_osvgpr
from gpr.kernels import vec_laplace_kernel
from file_methods import update_dicts_from_files
from semi_sparse.semi_sparseGPR import semi_SGPR
from torch.utils.tensorboard import SummaryWriter
from multiplex.multiplex_class import multiplexing
from multiplex.server_of_socketserver import start_stuff
from centralized.main_centralized import centralized_main
from utils import get_params, adjust_params, add_agent_dirs
from path_planning.lawn_mower_control import LawnMowerControl
from filters.consensus_filter import consensus_initialization
from path_planning.Controller import get_theta_from_controller
from decentralized.main_decentralized import decentralized_main
from clustering.cluster_positions import cluster_past_positions
from calc_error import semi_parametric_error, non_parametric_error


from plot_code.visualize import param_error_plot_comparisons, non_param_error_plot_comparisons, \
    uncertainty_comparisons, mean_summed_comparisons, semi_param_error_plot_comparisons, plot_matlab_errors, \
    all_methods_error_comparison, overall_run_plot, initialize_interactive_plots, plot_NEES, redraw_positions, \
    semi_mean_variance_plots, gpr_mean_variance_plots, sigma_3_a1, modded_sigma_3_a1, all_times_comparison, \
    all_traces_comparison, bhatta_comparison, wind_var_plot, avg_times_comparison, video_plot, inducing_vid, \
    current_state_fs_agents, visualize_cov, current_state_fs_agents_non_tuple

from support_methods.main_support import print_details, save_tune_data_from_main, \
    position_calculations, check_for_collisions, error_decrease_values, NCI_results, \
    calculate_total_combined_distance, get_all_agent_positions, animation_saving, pickle_nees, \
    ANEES_calculation, post_centralized_if_and_appends, pickle_nci, get_all_agent_measurements


# # -------------- MULTI-THREADING --------------
# # GLOBALS
# global received_dict
# global listen_bool
# received_dict = {}
# listen_bool = True
# # -------------- MULTI-THREADING --------------

def main(p, lock=None):
    print_details(p)

    if len(p['dim_sizes']) > 2:  # i.e. not 2D
        current_state_fs_agents(p['r_0'], p['theta_d'], "Current State", p)
        # visualize_cov(p['k_ss'], "3D Kss")


    p['file_mods'], p['file_times'] = {}, {}
    all_data, alls_r, alls_z, r_s, z_s, r_s_1, z_s_1, all_r, all_z = [], [], [], [], [], [], [], [], []
    my_file_size = []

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

    # Initializations
    agents = create_agents(p)
    p, agents = add_agent_dirs(p, agents)
    t_span = np.asarray([i * p['time_step'] for i in range(1 + p['num_samples'])])
    fixed_step_size = t_span[:2]
    non_err_total, semi_err_total, param_err_total, drop_counter, total_messages = 0, 0, 0, 0, 0
    p['cov_threshold_counter_'] = -1

    pids = [ PID(1.0, 0.2, 0.3) for _ in range(p['num_part']) ] # 1, 0.01, 0.1 # 1.0, 0.2, 0.3 long time

    sparse_models = [ sparse_gpr(p, i) for i in range(len(agents)) ]
    cent_sparse_gpr = sparse_gpr(p, len(agents) + 1, title="Central Sparse GPR")
    semi_SGPRs = [ semi_SGPR(p, i) for i in range(len(agents)) ]
    cent_semi_sgpr = semi_SGPR(p, len(agents) + 1, title="Central Semi SGPR")
    central_sparse = [ cent_sparse_gpr, cent_semi_sgpr ]

    cfp = None
    if p['decentralized_filter'] == 'consensus':
        cfp = consensus_initialization(p)  # returns dictionary of parameters for the consensus filter

    if p['redraw_plot']:
        fig, plt_ax, plt_positions, plt_greedy_rad = initialize_interactive_plots(agents, p)
    # TENSORBOARD WRITER
    writer = SummaryWriter(log_dir=p['t_board_dir'])

    # Calculate length scale circle of significance radius
    significance_factor = 0.8
    length_scale = p['length_scale']
    sigma_f = p['sigma_f']
    p['sig_radius'] = (np.log(significance_factor) / (sigma_f * -length_scale))
    print(f"Significance Radius: {p['sig_radius']}")

    additive_time_step = 0

    clusters = []

    # Path Planning
    if p['lawn_mower']:
        lawn_mowers = [ LawnMowerControl( p, a_id ) for a_id, agent in enumerate(agents) ]
        theta_in = np.zeros((p['num_part'],p['num_spatial_dims'] - 1))
    if p['lawn_mower']:
        for i, agent in enumerate(agents):
            if i % 2 != 0:  # meaning its even
                lawn_mowers[i].waypoints = np.flip(lawn_mowers[i].waypoints)

    print("Loop %s Times" % str(t_span.shape[0]))
    for i in range( t_span.shape[0] ):
        additive_time_step += fixed_step_size[-1]
        ##### Interactive Plot Details #####
        if p['redraw_plot']: # and i % 2 == 0:  # only replots every even time step
            plt_positions, plt_greedy_rad, fig = redraw_positions(agents, plt_positions, plt_greedy_rad, fig, p)
        ##### Interactive Plot Details #####

        print(colored('\n---Iteration value: {0} ---'.format(i), 'cyan', attrs=['bold']))

        if p['lawn_mower']:
            for k, age in enumerate(agents):
                theta_in[k] = lawn_mowers[k].get_u(age.current_position, age.current_heading)
                age.current_target = lawn_mowers[k].waypoints[lawn_mowers[k].current_waypoint]

        else:
            # theta_in = get_theta_from_controller(agents, pids, additive_time_step, p)
            raise Exception("No other path planner supported at this time")

        # print("Starting Position Calculations...")
        p, r, z, theta = position_calculations(p, t_span, fixed_step_size, theta_in)



        # print("Positions have been calculated...")
        # print("positions", r)
        # print("current heading", theta)
        # print("desired heading", theta_in)

        if p['lawn_mower']:
            for g, ag in enumerate(agents):
                flat_z = z.flatten()
                n_angles = p['num_spatial_dims'] - 1
                ag.current_position = r[p["num_spatial_dims"]*g:p["num_spatial_dims"]*g+p["num_spatial_dims"]] # grab xyz etc from r [x1, y1, z1, x2, y2, z2]
                ag.current_heading = theta[n_angles * g: n_angles * g + n_angles]
                ag.r, ag.z = ag.current_position, flat_z[p["num_spatial_dims"] * g: p["num_spatial_dims"] * g + p["num_spatial_dims"]]  #tuple(ag.current_position), tuple(ag.current_heading)
                ag.path_coordsx.append(ag.current_position[0])  # this is where we have been, each agent's old path
                ag.path_coordsy.append(ag.current_position[1])
                if p['num_spatial_dims'] == 3:
                    ag.path_coordsz.append(ag.current_position[2])

        # current_state_fs_agents_non_tuple(r, theta, "test", p,pathsx = agents[0].path_coordsx,pathsy = agents[0].path_coordsy,pathsz = agents[0].path_coordsz)
        # r_s.append(r[0])
        # z_s.append(z[0][0])
        # if p['num_part'] > 1:
        #     r_s_1.append(r[1])
        #     z_s_1.append(z[0][1])

        # check_for_collisions(r, p)  # check if any of the agents have collided with each other

        all_r.append(r)
        all_z.append(z)
        # save off the position and wind measurement in a vector
        p['measurements'] = np.asarray( [ r.real.transpose(), r.imag.transpose(), z.real, z.imag ], dtype=object )

        # start = time.time()
        # ------------------------------ CENTRALIZED ------------------------------------------
        # print("Starting centralized...")
        # s_time = time.time()
        # non_err_total, semi_err_total, param_err_total, cent_results_p = centralized_main(r, z, p, cent_results_p, central_sparse, theta[-1].real)
        # print("Centralized ended...\t %s seconds" % str(time.time()-s_time))
        # cent_results_p = post_centralized_if_and_appends(cent_results_p, param_err_total, non_err_total, semi_err_total)
        # ------------------------------ CENTRALIZED ------------------------------------------

        # ------------------------------ DECENTRALIZED ----------------------------------------
        # print("Staring decentralized...")
        # s_time = time.time()
        # agents, total_messages, drop_counter, cfp = decentralized_main(agents, r, z.flatten(), p, total_messages, drop_counter, cfp)
        # print("Decentralized ended...\t %s seconds" % str(time.time()-s_time))
        # ------------------------------ DECENTRALIZED ----------------------------------------



        # ------------------------------ SPARSE -----------------------------------------------
        if p['run_dec_sgpr']:
            # s_time = time.time()
            for i, agent in enumerate(agents):

                # TIME
                agent.running_time = 0
                a_start = time.time()
                # TIME

                agent.all_r.append(agent.r)
                agent.all_z.append(agent.z)
                sparse_mod = sparse_models[i]
                sparse_mod.update_data(agent.all_r, agent.all_z)

                sparse_mod.prediction(p['want'])
                r_est, i_est = sparse_mod.mean_r, sparse_mod.mean_i
                agent.sparse_err = non_parametric_error(r_est, i_est, p)

                # TIME
                whole_time = time.time() - a_start
                agent.running_time += whole_time
                # TIME

                # print("------------AGENT %s LOCAL SPARSE ERROR: %s --------------" % (str(agent.id), str(agent.sparse_err)))
            # print("\nTotal time all sparse calculations: %s\n" % str(time.time() - s_time))
        # ------------------------------ SPARSE -----------------------------------------------


        # ------------------------------ SEMI-GPR ---------------------------------------------
        if p['run_dec_param'] and p['run_dec_semi_sgpr']:
            for i, agent in enumerate(agents):
                semi_sparse = semi_SGPRs[i]
                semi_sparse.update_data(agent.all_r, agent.all_z)
                # semi_sparse.add_temp_inducing([agent.r.real], [agent.r.imag])
                if p['counter_'] % 45 == 0 and p['counter_'] >= p['num_inducing_points']:  # only optimize every 15 timesteps
                # if agent.re_cluster_next:
                    cluster_time = time.time()
                    num_cluster, centers = cluster_past_positions(agent.all_r, p)
                    cl_time = time.time() - cluster_time
                    print(f"Sparse Cluster time for agent {agent.id}: {cl_time} seconds")
                    semi_sparse.optimize_params_and_inducing(seeds=centers)
                    # semi_sparse.optimize_params_and_inducing()

                semi_sparse.semi_prediction( agent.global_x_hat2_r, agent.global_x_hat2_i, agent.global_Y_i, agent.global_Y_r, X_test=p['want'] )
                r_est, i_est = semi_sparse.mean_r, semi_sparse.mean_i
                agent.semi_SGPR_err = semi_parametric_error(r_est, i_est, agent.global_x_hat2_r, agent.global_x_hat2_i, p, murphy_check=p['murphy_semi'])
                agent.all_semi_SGPR_err.append(agent.semi_SGPR_err)
                print("------------AGENT %s Semi SGPR ERROR: %s --------------" % (str(agent.id), str(agent.semi_SGPR_err)))
        # ------------------------------ SEMI-GPR ---------------------------------------------


        # ---- Send Inducing Point Distribution and Dec Predictions for SPARSE ONLY ----
        if p['run_dec_sgpr']:
            s_time = time.time()
            # Message Passing
            if p['use_multiplexing']:
                global received_dict
                if len(agents) > 1:
                    raise Exception("Should NOT be doing multiplexing with more than 1 agent -!-!-!-!-!-!")
                for i, agent in enumerate(agents):
                    sparse_mod = sparse_models[i]
                    message_obj = JSON_Message_SGPR(agent, sparse_mod, p)  # create JSON object of message info for sgpr
                    my_file_size.append( message_obj.MB )
                    # print(f"Created Message Object: \n{message_obj}")
                    message_obj.send_message()
                    agent.message_counter += 1
                    agent = update_dicts_from_files(agent, p)

            else:
                for i, agent in enumerate(agents):

                    # TIME
                    a_start = time.time()
                    # TIME

                    sparse_mod = sparse_models[i]
                    for ii, oa in enumerate(agents):
                        if i == ii:  # skip current agent
                            continue
                        else:
                            oa.other_Z[agent.id] = (sparse_mod.X_ur + 1j * sparse_mod.X_ui).flatten().tolist()  # send complex Z inducing points
                            oa.other_m[agent.id] = (sparse_mod.m_r + 1j * sparse_mod.m_i).flatten().tolist()    # sends the m values computed locally
                            oa.other_Lambda[agent.id] = sparse_mod.Lambda                                       # Sends computed local Lambda

                    # TIME
                    whole_time = time.time() - a_start
                    agent.running_time += whole_time
                    # TIME

            # Decentralized predictions
            for i, agent in enumerate(agents):

                # TIME
                a_start = time.time()
                # TIME

                sparse_mod = sparse_models[i]

                # calculate the decentralized posterior here using received messages
                sparse_mod.dec_prediction(agent.other_Z, agent.other_m, agent.other_Lambda, X_test=p['want'])

                r_est, i_est = sparse_mod.dec_mean_r, sparse_mod.dec_mean_i  # we grab the decentralized mean not the normal one
                agent.dec_sgpr_r, agent.dec_sgpr_i = r_est, i_est
                agent.sparse_err = non_parametric_error(r_est, i_est, p)        # calculate the decentralized sgpr error
                agent.all_sparse_err.append(agent.sparse_err)
                if agent.id > 0 and p['counter_'] > 85:
                    p['show_plots'] = True
                    p['save_plots'] = False
                    wind_var_plot(sparse_mod.dec_cov, p, "Decentralized Sparse Cov", inducing_points=[sparse_mod.X_ur, sparse_mod.X_ui])#, sampled_points=[sparse_mod.X_r, sparse_mod.X_i])
                    p['save_plots'], p['show_plots'] = False, False

                # TIME
                whole_time = time.time() - a_start
                agent.running_time += whole_time
                # TIME

                # print("------------AGENT %s GLOBAL SGPR ERROR: %s --------------" % (str(agent.id), str(agent.sparse_err)))
            # print("\nTotal time for Decentralized SGPR message passing and calculations: %s\n" % str(time.time() - s_time))

        # ---- Send Inducing Point Distribution and Dec Predictions for SPARSE ONLY ----


        # ---- SGPR RE-CLUSTERING CHECK ----
        if p['run_dec_sgpr']:
            for agent in agents:
                # TIME
                a_start = time.time()
                # TIME

                if agent.re_cluster_next:
                    agent.re_cluster_next = False
                else:
                    agent.re_cluster_next = True

                # TIME
                whole_time = time.time() - a_start
                agent.running_time += whole_time
                # TIME

            for i, agent in enumerate(agents):
                # TIME
                a_start = time.time()
                # TIME


                sparse_mod = sparse_models[i]
                # if p['counter_'] % 45 == 0 and p['counter_'] >= p['num_inducing_points']:  # only optimize every 15 timesteps
                if sparse_mod.re_cluster_list[-1] < p['re_cluster_threshold'] or p['counter_'] == p['num_inducing_points']:

                    cluster_time = time.time()
                    num_cluster, centers, clusters = cluster_past_positions(agent.all_r, p, show_plots=False)
                    cl_time = time.time() - cluster_time
                    # print(f"Sparse Cluster time for agent {agent.id}: {cl_time} seconds")
                    # sparse_mod.optimize_params_and_inducing()
                    sparse_mod.optimize_params_and_inducing(seeds=centers)

                # TIME
                whole_time = time.time() - a_start
                agent.running_time += whole_time
                agent.all_sgpr_times.append(agent.running_time)
                # TIME

        # ---- SGPR RE-CLUSTERING CHECK ----

        # if p['counter_'] > 2:
        #     for agent in agents:
        #         agent.show()
        #         break

        # VIDEO PLOT
        p['save_plots'] = False
        if p['save_plots'] and p['counter_'] > 1:
            if p['run_dec_sgpr']:
                video_plot(agents, theta[-1].real, r, sparse_models[0].dec_mean_r, sparse_models[0].dec_mean_i, sparse_models[0].dec_cov, p)
                # inducing_vid(agents, theta[-1].real, r, sparse_models[0].X_ur, sparse_models[0].X_ui, clusters, p)  # IMPORTANT only works for one agent
                # for agent in agents:
                #     agent.all_positions.append(agent.r)
        p['save_plots'] = True
        for agent in agents:
            agent.all_positions.append(agent.r)
        # VIDEO PLOT


        # ------------------------------ OSVGPR -----------------------------------------------
        # non_param_err_total, semi_param_err_total, param_err_total, non_cov = main_osvgpr( r, z, p )
        # ------------------------------ OSVGPR -----------------------------------------------

        # print("Elapse Time for ALL Estimations: %s" % str(time.time() - start))
        if p['after_first_time_step']:
            p['after_second_time_step'] = True
        p['after_first_time_step'] = True
        p['counter_'] += 1

        # TENSORBOARD WRITING
        if p['save_to_t_board']:
            times_tag_name = p['run_name'] + ' Running Centralized Model Times'
            mse_tag_name = p['run_name'] + ' Running Centralized MSE'

            p_time = cent_results_p['cent_p_time'][-1] if p['run_cent_param'] else 0
            gp_time = cent_results_p['cent_gp_time'][-1] if p['run_cent_gpr'] else 0
            sgp_time = cent_results_p['cent_sgp_time'][-1] if p['run_cent_sgpr'] else 0
            semi_sgp_time = cent_results_p['cent_semi_sgp_time'][-1] if p['run_cent_semi_sgpr'] and p['run_cent_param'] else 0

            writer.add_scalars(times_tag_name, {'Parametric': np.asarray(p_time), 'GPR': np.asarray(gp_time),
                                                'Semi SGPR': np.asarray(semi_sgp_time), 'SGPR': np.asarray(sgp_time)},
                                                (p['counter_']-1))#(len(cent_results_p['cent_p_time']) - 1))

            cpe = cent_results_p['cent_param_err'][-1] if p['run_cent_param'] else 0
            csemipe = cent_results_p['cent_semi_param_err'][-1] if p['run_cent_semi_exact'] and p['run_cent_param'] else 0
            cnpe = cent_results_p['cent_non_param_err'][-1] if p['run_cent_gpr'] else 0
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
                                              'C Semi SGPR': np.asarray(csemisgpre), 'A1 SGPR': np.asarray(a1_sgpr),
                                              'A2 SGPR': np.asarray(a2_sgpr), 'A3 SGPR': np.asarray(a3_sgpr)},
                                              (p['counter_']-1))#(len(cpe) - 1))

        if p['counter_'] % 50 == 0:
            writer.flush()
        # TENSORBOARD WRITING

        # error_comparison_conditional(cent_non_param_err, cent_param_err, agents)
        # time.sleep(.3)
    # ~~ Time step For Loop End ~~

            # TIME
            print("\n--- ALL TIMES ---")
            print(f"Cent Exact GPR Times: {cent_results_p['cent_gp_time']}")
            print(f"Cent SGPR Times: {cent_results_p['cent_sgp_time']}")
            if p['num_part'] == 2:
                # avg_list = [(x + y) / 2 for x, y in zip(agents[0].all_sgpr_times, agents[1].all_sgpr_times)]
                avg_list = agents[0].all_sgpr_times
                # print(f"Average Agent Dec SGPR Times: {avg_list}")
            else:
                for i, agent in enumerate(agents):
                    print(f"Agent {i} Dec SGPR Times: {agent.all_sgpr_times}")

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


    if p['save_tune_data_from_main']:  # saves this run's data to tune data file for use in tuning
        save_tune_data_from_main(alls_r, alls_z, r_s, z_s, r_s_1, z_s_1, all_data, p)


    a_pos = get_all_agent_positions(all_r, p)  # Gets all agent positions in list of lists


    # # # this section checks to see if the points we measured matches our estimation of those points, draw from dist
    # for i, app in enumerate(a_pos):  # loop over each agent's measurements
    #     agent = agents[i]
    #
    #     post_want = np.asarray( [ [aa.real, aa.imag] for aa in app ] )  # new want points
    #     p['want'] = post_want
    #
    #     reals = p['want'][:, 0]
    #     imags = p['want'][:, 1]
    #     r_diff = reals[np.newaxis, :] - reals[:, np.newaxis]
    #     i_diff = imags[np.newaxis, :] - imags[:, np.newaxis]
    #     p['k_ss'] = vec_laplace_kernel(r_diff, i_diff, p)
    #
    #     estX_res, estY_res, wind_var_res, agent = murphy_semi_method(agent, p)
    #
    #     beta = get_beta(np.asarray(app), p['boundary'], p)
    #
    #     wind_est = estX_res + 1j * estY_res
    #     wind_est_2 = wind_est.reshape(beta.shape)
    #     diff = (beta - wind_est_2)
    #     print("\nDIFF: \n%s" % str(diff))
    #     summed = np.sum(np.sqrt(diff.real ** 2 + diff.imag ** 2))
    #     semi_param_err = summed / (beta.shape[0] * beta.shape[1])
    #     #
    #     # temp_semi_err = semi_parametric_error(estX_res, estY_res, agent.global_x_hat2_r,
    #     #                       agent.global_x_hat2_i, p, murphy_check=p['murphy_semi'])
    #
    #     # truth_values_at_my_position = get_beta(np.asarray(app), p['boundary'], p)
    #     # truth_diff = truth_values_at_my_position - np.asarray(azz)
    #     # print("Wind-field truth value differences at my actually measured positions for agent %s: \n%s" % (str(i), str(truth_diff)))
    #     print("^^ mse of this: %s" % str(semi_param_err))


    # error_decrease_values(param_err_total, semi_err_total, non_err_total, agents) # IMPORTANT: COMMENTED OUT FOR RUNNING DIFFERENT MODELS

    print("Total Possible Messages: %s" % str(total_messages + drop_counter))
    print("Total Messages Sent: %s" % str(total_messages))
    print("Total Messages Dropped: %s" % str(drop_counter))

    if p['use_multiplexing']:
        file_title = p['runs_dir'] + p['run_name'] + "/" + str(agents[0].uuid) + "_file_sizes.txt"
        with open(file_title, 'w') as f:
            for item in my_file_size:
                f.write("%s\n" % item)

    total_dist = calculate_total_combined_distance(all_r, p['cov_threshold_counter_'], p)
    print("\nTotal_Distance Traveled by all agents combined: %s\tbefore total "
          "Uncertainty Threshold was reached at time step: %s" % (str(total_dist), str(p['cov_threshold_counter_'])))

    # ------------------------------------------------ ANEES -----------------------------------------------------------
    norm_avg, semi_avg, dhif_avg = ANEES_calculation(agents, p)
    # ------------------------------------------------ ANEES -----------------------------------------------------------

    # writes all of agent 0's position to a file
    # with open("./pos_meas_05.py", 'wb') as f:
    #     pos = agents[0].all_r
    #     meas = agents[0].all_z
    #     all_them = np.stack( (np.asarray(pos), np.asarray(meas)), axis=1)
    #     pickle.dump(all_them, f)

    if p['nees_samples'] == p['num_samples']:  # save off the nees results so can be averaged across many MC runs
        pickle_nees(cent_results_p, norm_avg, semi_avg, dhif_avg, p)

    # ----------------------------------- Non-credible Indices Calculations --------------------------------------------
    # NCI_results(agents, cent_results_p, p)
    if p['nci_samples'] == p['num_samples']:
        pickle_nci(cent_results_p, agents, p)
    # ----------------------------------- Non-credible Indices Calculations --------------------------------------------

    # --------------------------------------------- ANIMATION ----------------------------------------------------------
    if p['save_animations']:
        animation_saving(agents, cent_results_p['cent_param_err'], cent_results_p['cent_non_param_err'], cent_results_p['cent_semi_param_err'], p)
    # --------------------------------------------- ANIMATION ----------------------------------------------------------

    # --------------------------------------------- VISUALIZE ----------------------------------------------------------
    # semi_mean_variance_plots(cent_results_p, agents, p)
    # gpr_mean_variance_plots(cent_results_p, agents, p)
    if p['nb'] == p['tb']:
        sigma_3_a1(cent_results_p['coeff_abs_err'], cent_results_p['coeff_diag_P'], 'central', p)
        # modded_sigma_3_a1(cent_results_p['coeff_abs_err'], cent_results_p['coeff_diag_P'], 'central', p)
        sigma_3_a1(agents[0].p_abs_err, agents[0].p_a, agents[0].id, p)
        # modded_sigma_3_a1(agents[0].p_abs_err, agents[0].p_a, agents[0].id, p)
        # sigma_3_a1(agents, p)
        # modded_sigma_3_a1(agents, p)


    p['show_plots'] = False
    if p['show_plots']:
        all_methods_error_comparison(cent_results_p['cent_param_err'], cent_results_p['cent_semi_param_err'], cent_results_p['cent_non_param_err'], agents, p)
        param_error_plot_comparisons(cent_results_p['cent_param_err'], agents, p)
        semi_param_error_plot_comparisons(cent_results_p['cent_semi_param_err'], agents, p)
        non_param_error_plot_comparisons(cent_results_p['cent_non_param_err'], agents, p)
        uncertainty_comparisons(cent_results_p['cent_total_cov_sums'], agents, p)
        plot_NEES(cent_results_p, norm_avg, semi_avg)
        mean_summed_comparisons(agents, p)
        plot_matlab_errors()
        if p['run_dec_param'] and p['run_dec_semi_exact']:
            overall_run_plot(agents[0].semi_gp_x, agents[0].semi_gp_y, a_pos, p)
    p['show_plots'] = True
    overall_run_plot(agents[0].dec_sgpr_r, agents[0].dec_sgpr_i, a_pos, p)
    all_methods_error_comparison(cent_results_p['cent_param_err'], cent_results_p['cent_semi_param_err'],
                                 cent_results_p['cent_non_param_err'], cent_results_p['cent_sparse_gpr_err'],
                                 cent_results_p['cent_semi_sgpr_err'], agents, p)
    # all_times_comparison(cent_results_p, p)
    # avg_times_comparison(cent_results_p, p)
    # all_traces_comparison(cent_results_p, p)
    # bhatta_comparison(cent_results_p, p)
    print(p['file_times'])

    # --------------------------------------------- VISUALIZE ----------------------------------------------------------
    print(f"!!!!!!!!!!!!!!!!!!!!! cent_results_p['central_time_step_cluster']: {cent_results_p['central_time_step_cluster']}")
    print(f"Total times clustered: {len(cent_results_p['central_time_step_cluster'])}")
    if p['num_spatial_dims'] == 3:
        current_state_fs_agents_non_tuple(r, theta, "test", p, pathsx=agents[0].path_coordsx, pathsy=agents[0].path_coordsy,
                                          pathsz=agents[0].path_coordsz)
        current_state_fs_agents_non_tuple(r, theta, "test", p, pathsx=agents[1].path_coordsx, pathsy=agents[1].path_coordsy,
                                          pathsz=agents[1].path_coordsz)
    return

# def super_simple_quiver(X, Y, U, V):
#     import matplotlib.pyplot as plt
#     fig, ax = plt.subplots()
#     plt.scatter(X, Y, color='blue', s=10, alpha=0.5)
#     ax.set_aspect('equal')
#     t = "2D Random Exponential Vector-Field"
#     plt.title(t)
#     plt.quiver(X, Y, U, V, color='grey', pivot='tail')
#     plt.show()
#     print("fone")
#
# def explore_wind():
#     import numpy as np
#     import gstools as gs
#
#     x = np.arange(10)
#     y = np.arange(10)
#
#     dims = 2
#
#     model = gs.Exponential(dim=dims, var=5, len_scale=5)  # gs.Gaussian(dim=2, var=1, len_scale=10)
#     srf = gs.SRF(model, generator="VectorField", seed=532)
#
#     tmp_2 = x
#     tmp_size = tmp_2.shape[0]
#     meshee = np.zeros((tmp_size ** dims, dims))
#     for i in range(tmp_size):
#         for j in range(tmp_size):
#             meshee[(j + (tmp_size * i))][0] = tmp_2[j]
#             meshee[(j + (tmp_size * i))][1] = tmp_2[i]
#     # srf(meshee, mesh_type='unstructured')


    srf((x, y), mesh_type="structured")
    srf.plot()
    field = srf.field
    fields = [field[i,...] for i in range(field.shape[0])]
    # meshed = np.meshgrid(x, y)

    super_simple_quiver(meshee[:, 0], meshee[:, 1], fields[0], fields[1])
    #super_simple_quiver(meshed[0], meshed[1], fields[0], fields[1])
    # srf.unstructured([np.asarray([0, 1, 2, 3, 4]), np.asarray([0, 0, 0, 0, 0])])
    print("done") # TODO: create 3d wind-field next and plot it and play with smoothness, this should work though

if __name__ == '__main__':
    # np.warnings.filterwarnings('error', category=np.VisibleDeprecationWarning)
    # seed_ = 6787
    # random.seed(seed_)
    # np.random.seed(seed_)

    p = get_params()
    p = adjust_params(p)

    if p['stdout_to_file']:
        file_ = p['runs_dir'] + p['run_name'] + "/out.txt"
        sys.stdout = open(file_, 'w')
    start = time.time()

    #explore_wind()

    # -------------- MULTI-THREADING --------------
    if p['use_multiplexing']:
        # 1st attempt
        # plex = multiplexing(p['port'], p['my_local_ip'], p['ips_out'])
        # # listener = Listen(port=p['port'], host='')
        # # plex.get_thread_for_multi_plex(listener.multi_plex, (plex.lock,))
        # plex.get_thread_for_multi_plex(start_stuff, (plex.lock,))
        # plex.start_thread()
        # 1st attempt

        # 2nd attempt
        # address = ('', 44444)#65424)#p['port'])
        # server = ForkingEchoServer(address, ForkingEchoRequestHandler)
        # # ip, port = server.server_address  # find out what port we were given
        #
        # t = Thread(target=server.serve_forever)
        # t.setDaemon(True)  # don't hang on exit
        # t.start()
        # print('Server loop running in process:', os.getpid())
        # while True:
        #     time.sleep(1)
        # server.socket.close()

        # CREATE LOCK
        lock = Lock()
        # 2nd attempt

        # 3rd attempt
        
        command = "./multiplex/server_of_socketserver.py"
        the_other_process = subprocess.Popen(['python3.9', command], shell=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        print(f"socket server pid: {the_other_process.pid}")
        
        # result = the_other_process.poll()
        # if result is not None:
        #     print('the other process has finished and retuned %s' % result)

        # 3rd attempt

        main(p, lock=lock)  # must pass in the Lock so we can lock our variables while multiple threads have access
        # time.sleep(15)

        # plex.join_thread()
        # server.socket.close()
        
        # out, err = the_other_process.communicate()
        # print(f"\nSTART OF SERVER OUT: \n{out}")
        print(f"KILLING socket server pid: {the_other_process.pid}")
        os.kill(the_other_process.pid, signal.SIGTERM)
        print("both processes finished...exiting")

    else:
    # -------------- MULTI-THREADING --------------
        main(p)

    print("The main method took: %s seconds" % str(time.time()-start))