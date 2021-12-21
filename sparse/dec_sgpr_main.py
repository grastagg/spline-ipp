import time
from calc_error import non_parametric_error, non_param_err_3D

def decent_sparse_gpr_main(agents, sparse_models, p):
    if p['run_dec_sgpr']:
        for i, agent in enumerate(agents):
            # TIME
            agent.running_time = 0
            a_start = time.time()
            # TIME

            agent.all_r.append(agent.r)
            agent.all_z.append(agent.z)
            sparse_mod = sparse_models[i]
            sparse_mod.update_data(agent.all_r, agent.all_z)

            sparse_mod.prediction()
            agent.sparse_err = sparse_mod.non_param_MSE_error()  # computes MSE for each estimate with ground truth
            agent.all_sparse_err.append(agent.sparse_err)

            # TIME
            agent.running_time += (time.time() - a_start)
            # TIME
    return agents