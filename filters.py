import sys
import math
import numpy as np
from scipy import integrate
from termcolor import colored
import matplotlib.pyplot as plt
from ode import get_flow_field_basis, real_imag_conditional


def cent_info_filter( r, z, p ):
    '''
        Calculation of the Centralization Information Filter
        :param r: descr
        :param z: descr
        :param p: Global Parameters for this run
        :return :
    '''
    print(colored("Centralized Information Filter...", 'green'))

    '''combine information from the two vehicles to update the estimate of the flowfield coefficients. 
       Remember that nb is the number of basis vectors'''
    C_imag = np.zeros((p['nb'], p['nb']))   # creates a 5 x 5 of zeros
    C_real = np.zeros((p['nb'], p['nb']))   # creates a 5 x 5 of zeros
    y_real = np.zeros((p['nb'],))           # creates a 5 x 1 of zeros
    y_imag = np.zeros((p['nb'],))           # creates a 5 x 1 of zeros
    z = z.flatten()                         # flatten z

    '''N is the number of particles traveling in the flow field and that Ri is the variance of the sensors'''
    for iter in range(p['num_part']):
        psi = get_psi_vector( p['nb'], r[iter], p['boundary'] )
        y_imag = y_imag + psi.transpose() * z[iter].imag / p['R_i'].imag
        C_imag = C_imag + (psi.reshape((psi.shape[0], 1)) * psi) / p['R_i'].imag

        # psi_r = get_psi_vector( p['nb'], r[iter], p['boundary'] )
        y_real = y_real + psi.transpose() * z[iter].real / p['R_i'].real
        C_real = C_real + (psi.reshape((psi.shape[0], 1)) * psi) / p['R_i'].real

    # Info filter update for y axis

    #####################--- ERROR HERE ---########################################
    # Y_tilda_i = np.linalg.inv( p['F_i'] * np.linalg.inv(p['Y_i']) * p['F_i'].transpose() + p['Q_i'])
    Y_tilda_i = np.linalg.inv(np.matmul(np.matmul(p['F_i'], np.linalg.inv(p['Y_i'])), p['F_i'].transpose()) + p['Q_i'])
    # t_tilda_hat_i = np.matmul( Y_tilda_i, ( np.matmul( p['F_i'] * np.linalg.inv(p['Y_i']), p['t_hat_i'] ) ) )
    t_tilda_hat_i = np.matmul(Y_tilda_i, (np.matmul( np.matmul( p['F_i'], np.linalg.inv(p['Y_i']) ), p['t_hat_i'])))
    p['Y_i'] = Y_tilda_i + C_imag
    p['t_hat_i'] = t_tilda_hat_i + y_imag
    P_i = np.linalg.inv( p['Y_i'])

    x_hat2_i = np.matmul( P_i, p['t_hat_i'] )       # estimated imag (y) coefficients of the flowfield estimate

    # Info filter update for the x axis
    # Y_tilda_r = np.linalg.inv(p['F_r'] * np.linalg.inv(p['Y_r']) * p['F_r'].transpose() + p['Q_r'])
    Y_tilda_r = np.linalg.inv(np.matmul(np.matmul(p['F_r'], np.linalg.inv(p['Y_r'])), p['F_r'].transpose()) + p['Q_r'])
    t_tilda_hat_r = np.matmul(Y_tilda_r, (np.matmul(np.matmul(p['F_r'], np.linalg.inv(p['Y_r'])), p['t_hat_r'])))
    # t_tilda_hat_r = np.matmul(Y_tilda_r, (np.matmul(p['F_r'] * np.linalg.inv(p['Y_r']), p['t_hat_r'])))
    p['Y_r'] = Y_tilda_r + C_real
    p['t_hat_r'] = t_tilda_hat_r + y_real
    P_r = np.linalg.inv(p['Y_r'])

    x_hat2_r = np.matmul(P_r, p['t_hat_r'])  # estimated imag (y) coefficients of the flowfield estimate

    # coefficients x_hat2_r and x_hat2_i give us the parameteric model
    return x_hat2_i, x_hat2_r




def get_psi_vector( j, r, boundary ):
    '''
        Get Basis Vector used in estimating the flowfield
        :param j: descr
        :param r: descr
        :param boundary: descr
        :return H: np array
    '''
    max_, r_count, i_count, total = 0, 0, 0, 0
    counting_i = False
    H = []

    while total < j:
        basis = get_flow_field_basis( r, boundary, r_count, i_count )
        H.append(basis)

        total += 1

        max_, i_count, r_count, counting_i = real_imag_conditional( max_, i_count, r_count, counting_i )

    return np.asarray( H )