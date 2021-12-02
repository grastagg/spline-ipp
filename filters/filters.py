import numpy as np
from termcolor import colored
from ode import get_flow_field_basis, real_imag_conditional


def update_dec_filter( message, agent, p ):
    r = agent.get_position()
    z = agent.get_z()

    psi = get_psi_vector(p['nb'], r, p['boundary'])
    y_imag = message.y_i_vec + psi.transpose() * z.imag / p['R_i'].imag  # y_imag shape is 5 x 1
    C_imag = message.C_i + (psi.reshape((psi.shape[0], 1)) * psi) / p['R_i'].imag  # C_imag shape is 5 x 5
    y_real = message.y_r_vec + psi.transpose() * z.real / p['R_i'].real  # y_real shape is 5 x 1
    C_real = message.C_r + (psi.reshape((psi.shape[0], 1)) * psi) / p['R_i'].real  # C_real shape is 5 x 5

    x_hat2_i, Y_i, t_hat_i = update_y(p, C_imag, y_imag, agent.get_y_i(), agent.get_t_hat_i())
    x_hat2_r, Y_r, t_hat_r = update_x(p, C_real, y_real, agent.get_y_r(), agent.get_t_hat_r())

    agent.set_C_i(C_imag)
    agent.set_C_r(C_real)
    agent.set_y_i_vec(y_imag)
    agent.set_y_r_vec(y_real)
    agent.set_y_i(Y_i)
    agent.set_y_r(Y_r)
    agent.set_t_hat_i(t_hat_i)
    agent.set_t_hat_r(t_hat_r)
    agent.set_x_hat2_r(x_hat2_r)
    agent.set_x_hat2_i(x_hat2_i)
    return agent

def dec_info_filter( agent, p ):
    '''
        Calculation of the Distributed Information Filter
        :param agent: Current agent to calculate the info filter for
        :param p: Global Parameters for this run
        :return :
    '''
    # print(colored("Centralized Information Filter...", 'green'))

    r = agent.get_position()
    z = agent.get_z()

    '''Remember that nb is the number of basis vectors'''
    '''Ri is the variance of the sensors'''

    psi = get_psi_vector( p['nb'], r, p['boundary'] )
    y_imag = psi.transpose() * z.imag / p['R_i'].imag                   # y_imag shape is 5 x 1
    C_imag = (psi.reshape((psi.shape[0], 1)) * psi) / p['R_i'].imag     # C_imag shape is 5 x 5

    # psi_r = get_psi_vector( p['nb'], r[iter], p['boundary'] )
    y_real = psi.transpose() * z.real / p['R_i'].real                   # y_real shape is 5 x 1
    C_real = (psi.reshape((psi.shape[0], 1)) * psi) / p['R_i'].real     # C_real shape is 5 x 5

    # Info filter update for y axis
    x_hat2_i, Y_i, t_hat_i = update_y( p, C_imag, y_imag, agent.get_y_i(), agent.get_t_hat_i()) #p['Y_i_dec'], p['t_hat_i_dec'] )

    # Info filter update for the x axis
    x_hat2_r, Y_r, t_hat_r = update_x( p, C_real, y_real, agent.get_y_r(), agent.get_t_hat_r()) #p['Y_r_dec'], p['t_hat_r_dec'] )

    agent.set_C_i( C_imag )
    agent.set_C_r( C_real )
    agent.set_y_i_vec( y_imag )
    agent.set_y_r_vec( y_real )
    # agent.set_y_i( Y_i )
    # agent.set_y_r( Y_r )
    # agent.set_t_hat_i( t_hat_i )
    # agent.set_t_hat_r( t_hat_r )
    agent.set_x_hat2_r( x_hat2_r )
    agent.set_x_hat2_i( x_hat2_i )

    # coefficients x_hat2_r and x_hat2_i give us the coefficients of the parameteric model
    return agent

def cent_info_filter( r, z, p ):
    '''
        Calculation of the Centralized Information Filter
        :param r: position in complex number form for all agents
        :param z: corresponding measurements with the r positions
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
    # z = z.flatten()                         # flatten z

    '''N is the number of particles traveling in the flow field and that Ri is the variance of the sensors'''
    for iter in range(p['num_part']):
        psi = get_psi_vector( p['nb'], r[iter], p['boundary'] ) # returns the basis vectors of the flowfield and we will estimate the coefficients
        y_imag = y_imag + psi.transpose() * z[iter].imag / p['R_i'].imag
        C_imag = C_imag + (psi.reshape((psi.shape[0], 1)) * psi) / p['R_i'].imag

        # psi_r = get_psi_vector( p['nb'], r[iter], p['boundary'] )
        y_real = y_real + psi.transpose() * z[iter].real / p['R_i'].real
        C_real = C_real + (psi.reshape((psi.shape[0], 1)) * psi) / p['R_i'].real

    # Info filter update for y axis
    x_hat2_i, p['Y_i_cen'], p['t_hat_i_cen'] = update_y( p, C_imag, y_imag, p['Y_i_cen'], p['t_hat_i_cen'] ) # shape (1,nb)

    # Info filter update for the x axis
    x_hat2_r, p['Y_r_cen'], p['t_hat_r_cen'] = update_x( p, C_real, y_real, p['Y_r_cen'], p['t_hat_r_cen'] ) # shape (1,nb)

    # coefficients x_hat2_r and x_hat2_i give us the parameteric model
    return x_hat2_i, x_hat2_r

def update_y( p, C_imag, y_imag, Y_i, t_hat_i ):
    Y_tilda_i = np.linalg.inv(np.matmul(np.matmul(p['F_i'], np.linalg.inv(Y_i)), p['F_i'].transpose()) + p['Q_i'])
    t_tilda_hat_i = np.matmul(Y_tilda_i, (np.matmul(np.matmul(p['F_i'], np.linalg.inv(Y_i)), t_hat_i)))
    Y_i = Y_tilda_i + C_imag
    t_hat_i = t_tilda_hat_i + y_imag
    P_i = np.linalg.inv(Y_i)

    x_hat2_i = np.matmul(P_i, t_hat_i)  # estimated imag (y) coefficients of the flowfield estimate
    return x_hat2_i, Y_i, t_hat_i

def update_x( p, C_real, y_real, Y_r, t_hat_r ):
    Y_tilda_r = np.linalg.inv(np.matmul(np.matmul(p['F_r'], np.linalg.inv(Y_r)), p['F_r'].transpose()) + p['Q_r'])
    t_tilda_hat_r = np.matmul(Y_tilda_r, (np.matmul(np.matmul(p['F_r'], np.linalg.inv(Y_r)), t_hat_r)))
    Y_r = Y_tilda_r + C_real
    t_hat_r = t_tilda_hat_r + y_real
    P_r = np.linalg.inv(Y_r)

    x_hat2_r = np.matmul(P_r, t_hat_r)  # estimated imag (y) coefficients of the flowfield estimate
    return x_hat2_r, Y_r, t_hat_r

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






