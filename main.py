import sys
import math
import cmath
import numpy as np
from agent import Agent
from message import Message
from termcolor import colored
from ode import calc_ode45, get_beta
from filters import cent_info_filter, dec_info_filter
from utils import get_params, pretty_print_params, adjust_params
from gp import central_update_wind_field, decentral_update_wind_field

def main(p):
    print(colored("---Top of the Main Method For Wind Estimation---\n", 'green'))
    np.warnings.filterwarnings('ignore', category=np.VisibleDeprecationWarning)
    pretty_print_params(p)

    # Create Agent Objects
    agents = [ Agent(p, i) for i in range(p['num_part']) ]
    for agent in agents:
        agent.set_y_i(p['Y_i_dec'])
        agent.set_y_r(p['Y_r_dec'])
        agent.set_t_hat_i(p['t_hat_i_dec'])
        agent.set_t_hat_r(p['t_hat_r_dec'])

    t_span = np.asarray( [ i * p['time_step'] for i in range(1 + p['num_samples']) ] )

    print("Loop %s Times" % str(t_span.shape[0]))
    non_param_err_total, semi_param_err_total, param_err_total = 0, 0, 0
    for i in range( t_span.shape[0] ):
        print("Iteration value: %s" % str(i))
        print(colored("Calculating ode45...", 'green'))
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

        # centralized information filter method
        cen_x_hat2_i, cen_x_hat2_r = cent_info_filter( r, z, p )

        non_param_err_total, semi_param_err_total, param_err_total = central_update_wind_field( r, cen_x_hat2_r, cen_x_hat2_i, p )
        print('{:<23} {:<25} {:<25} {:<25}'.format("Centralized Total Error", "Non-Parametric", "Semi-Parametric", "Parametric"))
        print('{:<23} {:<25} {:<25} {:<25}'.format('', non_param_err_total, semi_param_err_total, param_err_total))
        # print("Centralized Non-Parametric Total Error: %f" % non_param_err_total)
        # print("Centralized Semi-Parametric Total Error: %f" % semi_param_err_total)
        # print("Centralized Parametric Total Error: %f" % param_err_total)

        # Decentralized Comparison
        z = z.flatten()

        print("\nDecentralized Total Errors")
        print('{:<23} {:<25} {:<25} {:<25}'.format("Agent", "Non-Parametric", "Semi-Parametric", "Parametric"))
        for jk in range(len(agents)):
            agent = agents[jk]
            agent.set_position( r[jk] )
            agent.set_z( z[jk] )

            # decentralized information filter method
            agent = dec_info_filter( agent, p )
            agent = decentral_update_wind_field( agent, p )

            print('{:<23} {:<25} {:<25} {:<25}'.format(str(jk), agent.get_non_param_error(), agent.get_semi_error(), agent.get_param_error()))

        messages = [ Message(agents[iter], ((iter + 1) % len(agents)), p ) for iter in range(len(agents)) ]
        for message in messages:
            agents[message.dst_id] = message.send_message( agents[message.dst_id] )

        print("\nAFTER MESSAGES Decentralized Total Errors")
        print('{:<23} {:<25} {:<25} {:<25}'.format("Agent", "Non-Parametric", "Semi-Parametric", "Parametric"))
        for jk in range(len(agents)):
            agent = agents[jk]
            print('{:<23} {:<25} {:<25} {:<25}'.format(str(jk), agent.get_non_param_error(), agent.get_semi_error(),agent.get_param_error()))

        print(colored("Wind Field has been Updated!", 'green'))



    # Since we are working with error, we want to find the percentage decrease of the two error values
    parametric_decrease = (param_err_total - semi_param_err_total) / param_err_total
    non_parametric_decrease = (non_param_err_total - semi_param_err_total)/non_param_err_total

    print("Error Decreased Compared to Parametric by %f%%" % (100 * parametric_decrease))
    print("Error Decreased Compared to Non-Parametric by %f%%" % (100 * non_parametric_decrease))

    return




if __name__ == '__main__':
    # np.warnings.filterwarnings('error', category=np.VisibleDeprecationWarning)
    p = get_params()
    p = adjust_params(p)
    main(p)
    sys.exit(0)