import time
from calc_error import semi_parametric_error
from clustering.cluster_positions import cluster_past_positions

def semi_sparse_main_method(agents, semi_SGPRs, p):
    if p['run_dec_param'] and p['run_dec_semi_sgpr']:
        for i, agent in enumerate(agents):
            semi_sparse = semi_SGPRs[i]
            semi_sparse.update_data(agent.all_r, agent.all_z)
            # semi_sparse.add_temp_inducing([agent.r.real], [agent.r.imag])
            if p['counter_'] % 45 == 0 and p['counter_'] >= p[
                'num_inducing_points']:  # only optimize every 15 timesteps
                # if agent.re_cluster_next:
                cluster_time = time.time()
                num_cluster, centers = cluster_past_positions(agent.all_r, p)
                cl_time = time.time() - cluster_time
                print(f"Sparse Cluster time for agent {agent.id}: {cl_time} seconds")
                semi_sparse.optimize_params_and_inducing(seeds=centers)
                # semi_sparse.optimize_params_and_inducing()

            semi_sparse.semi_prediction(agent.global_x_hat2_r, agent.global_x_hat2_i, agent.global_Y_i,
                                        agent.global_Y_r, X_test=p['want'])
            r_est, i_est = semi_sparse.mean_r, semi_sparse.mean_i
            agent.semi_SGPR_err = semi_parametric_error(r_est, i_est, agent.global_x_hat2_r, agent.global_x_hat2_i, p,
                                                        murphy_check=p['murphy_semi'])
            agent.all_semi_SGPR_err.append(agent.semi_SGPR_err)
            print("------------AGENT %s Semi SGPR ERROR: %s --------------" % (str(agent.id), str(agent.semi_SGPR_err)))
    return agents