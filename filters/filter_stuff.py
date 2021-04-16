import numpy as np
from main import position_calculations
from efficient_agent import create_agents
from utils import get_params, adjust_params, add_agent_dirs
from filters.consensus_filter import consensus_initialization, consensus_main

def filter_main(p):
    agents = create_agents(p)
    p, agents = add_agent_dirs(p, agents)
    t_span = np.asarray([i * p['time_step'] for i in range(1 + p['num_samples'])])
    fixed_step_size = t_span[:2]

    cfp = None
    if p['decentralized_filter'] == 'consensus':
        cfp = consensus_initialization(p)  # returns dictionary of parameters for the consensus filter

    print("Loop %s Times" % str(t_span.shape[0]))
    for i in range(t_span.shape[0]):
        print("Iteration value: %s" % str(i))
        p, r, z, theta = position_calculations(p, t_span, fixed_step_size, p['theta_d'])
        all_i, all_r, all_Yi, all_Yr, cfp = consensus_main(r, z, p, cfp)


if __name__ == '__main__':
    p = get_params()
    p = adjust_params(p)
    filter_main(p)