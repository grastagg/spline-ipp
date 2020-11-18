import sys
import math
import cmath
import numpy as np
from message import Message
from random import randrange
from termcolor import colored
from ode import calc_ode45, get_beta
from agent import Agent, create_agents
from centralized import centralized_main
from decentralized import decentralized_main
from visualize import param_error_plot_comparisons
from filters import cent_info_filter, dec_info_filter
from utils import get_params, pretty_print_params, adjust_params
from gp import central_update_wind_field, decentral_update_wind_field

def main(p):
    print(colored("---Top of the Main Method For Wind Estimation---\n", 'green'))
    np.warnings.filterwarnings('ignore', category=np.VisibleDeprecationWarning)
    pretty_print_params(p)

    agents = create_agents(p)

    cent_param_err, agent_0_param_err_pre, agent_1_param_err_pre, agent_0_param_err, agent_1_param_err = [],[],[],[],[]
    drop_counter, total_messages = 0,0

    t_span = np.asarray( [ i * p['time_step'] for i in range(1 + p['num_samples']) ] )

    print("Loop %s Times" % str(t_span.shape[0]))
    non_param_err_total, semi_param_err_total, param_err_total = 0, 0, 0
    for i in range( t_span.shape[0] ):
        print("Iteration value: %s" % str(i))

        fixed_step_size = t_span[:2]
        t, y = calc_ode45( fixed_step_size, p )

        # get r out of y
        r = y[:,:p['num_part']]
        # get theta out of y
        theta = y[:,p['num_part']:2*p['num_part']]

        # get initial starting conditions for next iteration
        p['y_0'] = y[-1]

        r = r[-1]
        z = get_beta(r, p['boundary'], p)
        if p['add_noise']:
            noise = np.random.randn( p['num_part'], 1 ) * np.sqrt( p['R_i'].real ) + np.random.randn( p['num_part'], 1 ) * np.sqrt( p['R_i'].imag * 1j )
            z = (z.transpose() + noise).flatten()

        # save off the position and wind measurement in a vector
        p['measurements'] = np.asarray( [ r.real.transpose(), r.imag.transpose(), z.real, z.imag ], dtype=object )

        # ------------------------------ CENTRALIZED ------------------------------------------
        non_param_err_total, semi_param_err_total, param_err_total = centralized_main( r, z, p )
        # ------------------------------ CENTRALIZED ------------------------------------------

        cent_param_err.append(param_err_total)

        # Decentralized Comparison
        z = z.flatten()

        # ------------------------------ DECENTRALIZED ----------------------------------------
        agents, total_messages, drop_counter, agent_0_param_err_pre, agent_1_param_err_pre = decentralized_main( agents,
                                    r, z, p, total_messages, drop_counter, agent_0_param_err_pre, agent_1_param_err_pre)
        # ------------------------------ DECENTRALIZED ----------------------------------------

        agent_0_param_err.append(agents[0].get_param_error())
        agent_1_param_err.append(agents[1].get_param_error())

    # Since we are working with error, we want to find the percentage decrease of the two error values
    parametric_decrease = (param_err_total - semi_param_err_total) / param_err_total
    non_parametric_decrease = (non_param_err_total - semi_param_err_total)/non_param_err_total

    print("Error Decreased Compared to Parametric by %f%%" % (100 * parametric_decrease))
    print("Error Decreased Compared to Non-Parametric by %f%%" % (100 * non_parametric_decrease))

    print("Total Possible Messages: %s" % str(total_messages + drop_counter))
    print("Total Messages Sent: %s" % str(total_messages))
    print("Total Messages Dropped: %s" % str(drop_counter))

    if p['show_plots']:
        param_error_plot_comparisons( cent_param_err, agent_0_param_err_pre, agent_1_param_err_pre, agent_0_param_err, agent_1_param_err, p )

    return




if __name__ == '__main__':
    # np.warnings.filterwarnings('error', category=np.VisibleDeprecationWarning)
    p = get_params()
    p = adjust_params(p)
    main(p)
    sys.exit(0)