import numpy as np
from ode import calc_ode45, get_beta
from efficient_agent import create_agents
from utils import get_params, adjust_params, add_agent_dirs
from filters.consensus_filter import consensus_initialization, consensus_main


def position_calculations(p, t_span, fixed_step_size, theta_in):
    raise Exception("We shouldn't be here because we changed calc_ode45 in main_support!")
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
        print("\nIteration value: %s" % str(i))
        p, r, z, theta = position_calculations(p, t_span, fixed_step_size, p['theta_d'])
        all_i, all_r, all_Yi, all_Yr, cfp = consensus_main(r, z, p, cfp)



if __name__ == '__main__':
    p = get_params()
    p = adjust_params(p)
    filter_main(p)