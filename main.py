import sys
import math
import cmath
from termcolor import colored
from utils import get_params, pretty_print_params, adjust_params


def main(p):
    print(colored("---Top of the Main Method For Wind Estimation---\n", 'green'))
    pretty_print_params(p)








if __name__ == '__main__':
    p = get_params()
    p = adjust_params(p)
    main(p)