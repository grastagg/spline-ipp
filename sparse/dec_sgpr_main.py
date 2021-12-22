import time
import numpy as np
from calc_error import non_parametric_error
from plot_code.visualize import wind_var_plot
from clustering.cluster_positions import cluster_past_positions

def decent_sparse_gpr_main(agents, sparse_models, p):
    if p['run_dec_sgpr']:
        for i, agent in enumerate(agents):
            agent.running_time = 0
            a_start = time.time()

            agent.all_r.append(agent.r)
            agent.all_z.append(agent.z)
            sparse_mod = sparse_models[i]
            sparse_mod.update_data(agent.all_r, agent.all_z)

            sparse_mod.prediction()
            agent.sparse_err = sparse_mod.non_param_MSE_error(sparse_mod.estimates)  # computes MSE for each estimate with ground truth
            # agent.all_sparse_err.append(agent.sparse_err)

            agent.running_time += (time.time() - a_start)
    return agents

def send_information_between_agents(agents, sparse_models, p):
    for i, agent in enumerate(agents):
        a_start = time.time()

        sparse_mod = sparse_models[i]
        for ii, oa in enumerate(agents):
            if i == ii:  # skip current agent
                continue
            else:
                oa.other_Z[agent.id] = sparse_mod.inducing_points # inducing points in point x dim np array format
                # oa.other_Z[agent.id] = (sparse_mod.X_ur + 1j * sparse_mod.X_ui).flatten().tolist()
                oa.other_m[agent.id] = sparse_mod.all_m  # all_m is list of each dim (column)'s m values
                # oa.other_m[agent.id] = (sparse_mod.m_r + 1j * sparse_mod.m_i).flatten().tolist()
                oa.other_Lambda[agent.id] = sparse_mod.Lambda  # Sends computed local Lambda

        agent.running_time += (time.time() - a_start)
    return agents, sparse_models

def decentralized_predictions(agents, sparse_models, p):
    # Decentralized predictions
    for i, agent in enumerate(agents):
        a_start = time.time()

        sparse_mod = sparse_models[i]

        # calculate the decentralized posterior here using received messages
        sparse_mod.dec_prediction(agent.other_Z, agent.other_m, agent.other_Lambda)

        # r_est, i_est = sparse_mod.dec_mean_r, sparse_mod.dec_mean_i  # we grab the decentralized mean not the normal one
        # agent.dec_sgpr_r, agent.dec_sgpr_i = r_est, i_est

        agent.sparse_err = sparse_mod.non_param_MSE_error(sparse_mod.dec_means)  #non_parametric_error(r_est, i_est, p)  # calculate the decentralized sgpr error
        agent.all_sparse_err.append(agent.sparse_err)
        # if agent.id > 0 and p['counter_'] > 85 and False:
        #     p['show_plots'] = True
        #     p['save_plots'] = False
        #     wind_var_plot(sparse_mod.dec_cov, p, "Decentralized Sparse Cov",
        #                     inducing_points=[sparse_mod.X_ur, sparse_mod.X_ui])  # , sampled_points=[sparse_mod.X_r, sparse_mod.X_i])
        #     p['save_plots'], p['show_plots'] = False, False

        agent.running_time += (time.time() - a_start)
    return agents, sparse_models



def SGPR_re_clustering_check(agents, sparse_models, p):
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
    return agents, sparse_models