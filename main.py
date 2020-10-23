import sys
import math
import cmath
import numpy as np
from ode import calc_ode45
from termcolor import colored
from utils import get_params, pretty_print_params, adjust_params


def main(p):
    print(colored("---Top of the Main Method For Wind Estimation---\n", 'green'))
    pretty_print_params(p)

    t_span = np.asarray( [ i * p['time_step'] for i in range(1 + p['num_samples']) ] )

    print("Loop %s Times" % str(t_span.shape[0]))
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


        break








if __name__ == '__main__':
    p = get_params()
    p = adjust_params(p)
    main(p)