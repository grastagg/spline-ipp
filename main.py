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
        # t, y = np.zeros((1,2)), np.zeros((1,2))
        # print("Shape of y: %s" % str(y.shape))
        # print("Shape of t: %s" % str(t.shape))
        break








if __name__ == '__main__':
    p = get_params()
    p = adjust_params(p)
    main(p)