import numpy as np
from termcolor import colored
from ode import get_flow_field_basis, real_imag_conditional


def consensus_main( agents, r, z, p ):
    '''
        Calculation of the Kalman Information Filter and Consensus Filter
        :param agents: list of agent objects
        :param r: position in complex number form for all agents
        :param z: corresponding measurements with the r positions
        :param p: Global Parameters for this run
        :return agents: updated version of the agents with the Kalman filtering accomplished
    '''
    print(colored("\nConsensus Filter...", 'green'))

    '''combine information from the two vehicles to update the estimate of the flowfield coefficients. 
       Remember that nb is the number of basis vectors'''

    cfp = initialization( agents, r, z, p ) # returns dictionary of parameters for the consensus filter

    C_imag = np.zeros((p['nb'], p['nb']))   # creates a 5 x 5 of zeros
    C_real = np.zeros((p['nb'], p['nb']))   # creates a 5 x 5 of zeros
    y_real = np.zeros((p['nb'],))           # creates a 5 x 1 of zeros
    y_imag = np.zeros((p['nb'],))           # creates a 5 x 1 of zeros
    z = z.flatten()                         # flatten z

    '''N is the number of particles traveling in the flow field and that Ri is the variance of the sensors'''
    for iter in range(p['num_part']):
        psi = get_psi_vector( p['nb'], r[iter], p['boundary'] ) # returns the basis vectors of the flowfield and we will estimate the coefficients
        cfp['ym1_i'][:, iter] = psi.transpose() * z[iter].imag / cfp['Ri'].imag
        temp_i = (psi.reshape((psi.shape[0], 1)) * psi) / cfp['Ri'].imag
        # y_imag = y_imag + psi.transpose() * z[iter].imag / p['R_i'].imag
        # C_imag = C_imag + (psi.reshape((psi.shape[0], 1)) * psi) / p['R_i'].imag

        cfp['ym1_r'][:, iter] = psi.transpose() * z[iter].real / cfp['Ri'].real
        temp_r = (psi.reshape((psi.shape[0], 1)) * psi) / cfp['Ri'].real
        # y_real = y_real + psi.transpose() * z[iter].real / p['R_i'].real
        # C_real = C_real + (psi.reshape((psi.shape[0], 1)) * psi) / p['R_i'].real

        # ------------------------------------------- new phi portion --------------------------------------------------
        cfp['phi2_i'][:, iter][cfp['nb']**2:] = cfp['ym1_i'][:, iter]   # add the y portion to the bottom of the corresponding column
        cfp['phi2_r'][:, iter][cfp['nb']**2:] = cfp['ym1_r'][:, iter]

        cfp['phi2_i'][:, iter][0:cfp['nb']**2] = temp_i.flatten()       # add flattened temp_ to top of corresponding column
        cfp['phi2_r'][:, iter][0:cfp['nb']**2] = temp_r.flatten()
        # ------------------------------------------- new phi portion --------------------------------------------------

    if cfp['first']:
        cfp['phi_i'] = cfp['phi2_i'].copy()
        cfp['phi_r'] = cfp['phi2_r'].copy()
        cfp['first'] = False

    # --------------------------------------- compute upper triangle of matrix -----------------------------------------
    uu = 0
    for rr in range(cfp['nb']):
        for ss in range(uu,cfp['nb']):
            jj = (rr) * cfp['nb'] + ss
            inv_jj = (ss) * cfp['nb'] + rr
            y0_i = np.concatenate( (cfp['phi_i'][jj,:], cfp['eta_i'][jj,:]), axis=0 )
            y_dot = my_ode_fun( y0_i, cfp['phi2_i'][jj,:], cfp )


    # --------------------------------------- compute upper triangle of matrix -----------------------------------------

    # Info filter update for y axis
    x_hat2_i, p['Y_i_cen'], p['t_hat_i_cen'] = update_y( p, C_imag, y_imag, p['Y_i_cen'], p['t_hat_i_cen'] ) # shape (1,nb)

    # Info filter update for the x axis
    x_hat2_r, p['Y_r_cen'], p['t_hat_r_cen'] = update_x( p, C_real, y_real, p['Y_r_cen'], p['t_hat_r_cen'] ) # shape (1,nb)

    # coefficients x_hat2_r and x_hat2_i give us the parameteric model
    return x_hat2_i, x_hat2_r

def my_ode_fun( y, phi, cfp ):      # eq 9 from Dr. Peterson Paper
    nu = y[:cfp['N']]      # grabs the first N elements of y
    eta = y[cfp['N']:]     # grabs all elements of y after N

    nu = nu.reshape( (nu.shape[0], 1) )
    eta = eta.reshape((eta.shape[0], 1))
    phi = phi.reshape((phi.shape[0], 1))

    nu_dot = cfp['g'] * (phi - nu) - (cfp['Kp'] * np.matmul(cfp['L'], nu)) + (cfp['Ki'] * np.matmul(cfp['L'], eta))
    eta_dot = -cfp['Ki'] * np.matmul( cfp['L'], nu )

    return np.concatenate( ( nu_dot, eta_dot), axis=0 )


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

def initialization(agents, r, z, p):
    print("Initializing the consensus filter variables...")
    cfp = {}
    cfp['N'] = p['num_part']                           # 2
    cfp['nb'] = p['nb']                                 # 5
    cfp['n'] = cfp['nb']**2 + cfp['nb']                 # 30
    cfp['timestep'] = 0.1
    cfp['controlstep'] = 0.1
    cfp['tspan'] = np.asarray([i * p['time_step'] for i in range(1 + p['num_samples'])])
    cfp['time'] = np.asarray( [0, 0.1] )
    cfp['ctime'] = [i for i in range(101)]
    cfp['ptime'] = np.asarray( [0, 0.1] )
    cfp['Ri'] = 0.01 + 0.01j
    cfp['Kp'] = 0.5
    cfp['Ki'] = 0.05
    cfp['g'] = 0.01
    cfp['omega0'] = 0.1
    cfp['K0'] = 0.25
    cfp['x'] =  np.asarray( [.25, .25, .25, .25] )
    cfp['theta_final'] = []
    cfp['x_hat2_final'] = []
    cfp['r_noise'] = []
    cfp['eta_r'] = np.ones( (cfp['n'], cfp['N']) )
    cfp['eta_i'] = np.ones( (cfp['n'], cfp['N']) )
    cfp['L'] = np.asarray( [ [4, -1], [-1, 4] ] )
    cfp['first'] = True
    cfp['R'] = cfp['Ri'] * np.ones((cfp['N'], 1))
    cfp['Rm'] = cfp['Ri'] * np.eye(cfp['N'])
    cfp['Y_r'] = np.eye(cfp['nb']) * 0.01
    cfp['Y_i'] = np.eye(cfp['nb']) * 0.01
    cfp['F_r'] = np.eye(cfp['nb'])
    cfp['F_i'] = np.eye(cfp['nb'])
    cfp['Q_r'] = np.eye(cfp['nb']) * 0.00
    cfp['Q_i'] = np.eye(cfp['nb']) * 0.00
    cfp['t_hat_r'] = np.zeros((cfp['nb'], 1))
    cfp['t_hat_i'] = np.zeros((cfp['nb'], 1))
    cfp['ym1_r'] = np.zeros((cfp['nb'], cfp['N']))
    cfp['ym1_i'] = np.zeros((cfp['nb'], cfp['N']))
    cfp['phi_r'] = np.zeros((cfp['n'], cfp['N']))
    cfp['phi_i'] = np.zeros((cfp['n'], cfp['N']))
    cfp['phi2_r'] = np.zeros((cfp['n'], cfp['N']))
    cfp['phi2_i'] = np.zeros((cfp['n'], cfp['N']))

    return cfp
