import sys
import math
import cmath
import numpy as np
from termcolor import colored
from gp import update_wind_field
from ode import calc_ode45, get_beta
from filters import cent_info_filter, dist_info_filter
from utils import get_params, pretty_print_params, adjust_params


def main(p):
    print(colored("---Top of the Main Method For Wind Estimation---\n", 'green'))
    pretty_print_params(p)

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
            # hard coded to match matlab random
            noise = np.random.randn( p['num_part'], 1 ) * np.sqrt( p['R_i'].real ) + np.random.randn( p['num_part'], 1 ) * np.sqrt( p['R_i'].imag * 1j )
            z = (z.transpose() + noise).flatten()

        # save off the position and wind measurement in a vector
        p['measurements'] = np.asarray( [ r.real.transpose(), r.imag.transpose(), z.real, z.imag ], dtype=object )

        if p['distributed']:
            x_hat2_i, x_hat2_r = dist_info_filter(r, z, p)
        else:
            # centralized information filter method
            x_hat2_i, x_hat2_r = cent_info_filter( r, z, p )

        non_param_err_total, semi_param_err_total, param_err_total = update_wind_field( r, x_hat2_r, x_hat2_i, p )
        print("Non-Parametric Total Error: %f" % non_param_err_total)
        print("Semi-Parametric Total Error: %f" % semi_param_err_total)
        print("Parametric Total Error: %f" % param_err_total)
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