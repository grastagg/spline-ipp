import sys
import math
import numpy as np
from ode import get_beta
from termcolor import colored
import matplotlib.pyplot as plt


def update_wind_field( r, x_hat2_r, x_hat2_i, p ):
    '''
        Description
        :param r: descr
        :param a_r_close: descr
        :param a_i_close: Global Parameters for this run
        :param p: Global Parameters for this run
        :return :
    '''
    print(colored("Updating Wind Field...", 'blue'))

    num_vehicles = r.shape[0]
    '''get the true wind field at the particle locations.  Note: particle is synonomous with UAV or vehicle since we 
    are using a "particle" model for the behavior of the system (i.e. control the turn-rate, but not the speed)'''
    f = get_beta( r, p['boundary'], p )

    p['wind_field_measures'].append( np.asarray( [ r.real, r.imag, f.real, f.imag ] ) )
    # ^^^ HERE and DOESN'T WORK ^^^
    print()

    return 0, 0