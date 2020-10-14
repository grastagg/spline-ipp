import sys
import math
import cmath
import numpy as np
from termcolor import colored
from utils import get_params, pretty_print_params, adjust_params


def main(p):
    print(colored("---Top of the Main Method For Wind Estimation---\n", 'green'))
    pretty_print_params(p)

    t_span = np.asarray( [ i * p['time_step'] for i in range(1 + p['num_samples']) ] )
    print()








if __name__ == '__main__':
    p = get_params()
    p = adjust_params(p)
    main(p)