import sys
import time
import numpy as np
from termcolor import colored
from agent import create_agents
from ode import calc_ode45, get_beta
from centralized import centralized_main
from decentralized import decentralized_main
from utils import get_params, pretty_print_params, adjust_params
from visualize import param_error_plot_comparisons, non_param_error_plot_comparisons, \
    uncertainty_comparisons, mean_summed_comparisons

def main(p):
    start = time.time()
    print(colored("---Top of the Main Method For Wind Estimation---\n", 'green'))
    np.warnings.filterwarnings('ignore', category=np.VisibleDeprecationWarning)
    pretty_print_params(p)

    agents = create_agents(p)
    # stream_agents = create_agents(p)

    cent_param_err, cent_non_param_err, cent_total_cov_sums, all_r, all_z = [], [], [], [], []
    drop_counter, total_messages = 0,0

    t_span = np.asarray( [ i * p['time_step'] for i in range(1 + p['num_samples']) ] )

    print("Loop %s Times" % str(t_span.shape[0]))
    non_param_err_total, semi_param_err_total, param_err_total = 0, 0, 0
    for i in range( t_span.shape[0] ):
        print("Iteration value: %s" % str(i))

        fixed_step_size = t_span[:2]
        t, y = calc_ode45( fixed_step_size, p )
        # write_y(i, y)

        # get r out of y
        r = y[:,:p['num_part']]
        # get theta out of y
        theta = y[:,p['num_part']:2*p['num_part']]

        # get initial starting conditions for next iteration
        p['y_0'] = y[-1]

        r = r[-1]
        z = get_beta(r, p['boundary'], p)
        all_r.append(r)
        all_z.append(z)
        if p['add_noise']:
            noise = np.random.randn( p['num_part'], 1 ) * np.sqrt( p['R_i'].real ) + np.random.randn( p['num_part'], 1 ) * np.sqrt( p['R_i'].imag * 1j )
            z = (z.transpose() + noise).flatten()

        # save off the position and wind measurement in a vector
        p['measurements'] = np.asarray( [ r.real.transpose(), r.imag.transpose(), z.real, z.imag ], dtype=object )

        # ------------------------------ CENTRALIZED ------------------------------------------
        non_param_err_total, semi_param_err_total, param_err_total, non_cov = centralized_main( r, z, p )
        assert np.all(non_cov) > 0
        cent_total_cov_sums.append( np.sum(non_cov) )
        # ------------------------------ CENTRALIZED ------------------------------------------

        cent_param_err.append(param_err_total)
        cent_non_param_err.append(non_param_err_total)

        # Decentralized Comparison
        z = z.flatten()

        # ------------------------------ DECENTRALIZED ----------------------------------------
        agents, total_messages, drop_counter = decentralized_main(agents, r, z, p, total_messages, drop_counter)
        # ------------------------------ DECENTRALIZED ----------------------------------------

        # # ------------------------------ STREAM DECENTRALIZED ---------------------------------
        # agents, total_messages, drop_counter = decentralized_main(agents, r, z, p, total_messages, drop_counter)
        # # ------------------------------ STREAM DECENTRALIZED ---------------------------------
        if p['after_first_time_step']:
            p['after_second_time_step'] = True
        p['after_first_time_step'] = True
        p['counter_'] += 1
        # if i == 100:
        #     print("we at 30 bruh")
        #     sys.exit(0)
        if cent_non_param_err[-1] > agents[0].non_param_err_post[-1] or cent_non_param_err[-1] > agents[1].non_param_err_post[-1]:
            # raise Warning("The Centralized Version's error as been passed by the Decentralized Agents")
            print("Post is better than Central!")
        if cent_non_param_err[-1] > agents[0].non_param_err_pre[-1] or cent_non_param_err[-1] > agents[1].non_param_err_pre[-1]:
            # raise Warning("The Centralized Version's error as been passed by the Decentralized Agents")
            print("Pre was better than Central!")
    # Since we are working with error, we want to find the percentage decrease of the two error values
    parametric_decrease = (param_err_total - semi_param_err_total) / param_err_total
    non_parametric_decrease = (non_param_err_total - semi_param_err_total)/non_param_err_total

    print("Error Decreased Compared to Parametric by %f%%" % (100 * parametric_decrease))
    print("Error Decreased Compared to Non-Parametric by %f%%" % (100 * non_parametric_decrease))

    print("Total Possible Messages: %s" % str(total_messages + drop_counter))
    print("Total Messages Sent: %s" % str(total_messages))
    print("Total Messages Dropped: %s" % str(drop_counter))

    param_error_plot_comparisons(cent_param_err, agents, p)
    non_param_error_plot_comparisons(cent_non_param_err, agents, p)
    uncertainty_comparisons(cent_total_cov_sums, agents, p)
    mean_summed_comparisons(agents, p)

    if p['show_plots']:
        param_error_plot_comparisons( cent_param_err, agents, p )
        non_param_error_plot_comparisons(cent_non_param_err, agents, p)

    print("Elapse Time: %s" % str(time.time() - start))
    # print("All R: %s" % str(np.concatenate(all_r, axis=0)))
    # print("All Z: %s" % str(np.concatenate(all_z, axis=0)))
    return

def write_y(i, y):
    name = '/Users/tannernorton/Documents/byu/masters/thesis/repos/wind_estimation/images/text_files/two/' + str(i) + '.txt'
    with open(name, "w") as file1:
        file1.write(str(y))


if __name__ == '__main__':
    # np.warnings.filterwarnings('error', category=np.VisibleDeprecationWarning)
    p = get_params()
    p = adjust_params(p)
    main(p)
    sys.exit(0)