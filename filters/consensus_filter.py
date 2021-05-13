import numpy as np
from termcolor import colored
from ode import get_flow_field_basis, real_imag_conditional, actual_ode, myfuncs


def consensus_main( r, z, p, cfp ):
    '''
        Calculation of the Kalman Information Filter and Consensus Filter
        :param agents: list of agent objects
        :param r: position in complex number form for all agents
        :param z: corresponding measurements with the r positions
        :param p: Global Parameters for this run
        :return agents: updated version of the agents with the Kalman filtering accomplished
    '''
    print(colored("\nConsensus Filter...", 'green'))
    eps = np.finfo(float).eps
    all_i, all_r, all_Yi, all_Yr = [], [], [], []
    z = z.flatten()                         # flatten z

    for iter in range(p['num_part']):
        psi = get_psi_vector( p['nb'], r[iter], p['boundary'] ) # returns the basis vectors of the flowfield and we will estimate the coefficients
        cfp['ym1_i'][:, iter] = psi.transpose() * z[iter].imag / cfp['Ri'].imag
        temp_i = (psi.reshape((psi.shape[0], 1)) * psi) / cfp['Ri'].imag

        cfp['ym1_r'][:, iter] = psi.transpose() * z[iter].real / cfp['Ri'].real
        temp_r = (psi.reshape((psi.shape[0], 1)) * psi) / cfp['Ri'].real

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
            t, y = get_consensus_ode(y0_i, p, cfp, jj, cfp['phi2_i'][jj, :])

            cfp['phi_i'][jj,:] = y[-1][:cfp['N']]
            cfp['eta_i'][jj, :] = y[-1][cfp['N']:]
            cfp['phi_i'][inv_jj, :] = y[-1][:cfp['N']]
            cfp['eta_i'][inv_jj, :] = y[-1][cfp['N']:]

            y0_r = np.concatenate((cfp['phi_r'][jj, :], cfp['eta_r'][jj, :]), axis=0)
            t, y = get_consensus_ode(y0_r, p, cfp, jj, cfp['phi2_r'][jj, :])

            cfp['phi_r'][jj, :] = y[-1][:cfp['N']]
            cfp['eta_r'][jj, :] = y[-1][cfp['N']:]
            cfp['phi_r'][inv_jj, :] = y[-1][:cfp['N']]
            cfp['eta_r'][inv_jj, :] = y[-1][cfp['N']:]
        uu = uu + 1
    # --------------------------------------- compute upper triangle of matrix -----------------------------------------

    # --------------------------------------- compute the ym measurements ----------------------------------------------
    for jj in range(cfp['nb']**2, cfp['n']):
        y0_i = np.concatenate((cfp['phi_i'][jj, :], cfp['eta_i'][jj, :]), axis=0)
        t, y = get_consensus_ode(y0_i, p, cfp, jj, cfp['phi2_i'][jj, :])

        cfp['phi_i'][jj, :] = y[-1][:cfp['N']]
        cfp['eta_i'][jj, :] = y[-1][cfp['N']:]

        y0_r = np.concatenate((cfp['phi_r'][jj, :], cfp['eta_r'][jj, :]), axis=0)
        t, y = get_consensus_ode(y0_r, p, cfp, jj, cfp['phi2_r'][jj, :])

        cfp['phi_r'][jj, :] = y[-1][:cfp['N']]
        cfp['eta_r'][jj, :] = y[-1][cfp['N']:]
    # --------------------------------------- compute the ym measurements ----------------------------------------------

    # --------------------------------------- averages loop and Kalman updates -----------------------------------------
    for nn in range(cfp['N']):
        ym2_i = cfp['phi_i'][:, nn][cfp['nb']**2:] * cfp['N'] # retrieves the y information vector for corresponding agent multiplies by N
        ym2_r = cfp['phi_r'][:, nn][cfp['nb']**2:] * cfp['N']

        Cm_i = (cfp['phi_i'][:, nn][0:cfp['nb']**2] * cfp['N']).reshape(cfp['nb'], cfp['nb']) # retrieves the info matrix for corresponding agent multiplies by N
        Cm_r = (cfp['phi_r'][:, nn][0:cfp['nb']**2] * cfp['N']).reshape(cfp['nb'], cfp['nb'])
        # if nn == 0:
        #     path = p['runs_dir'] + p['run_name'] + '/c_rounded.txt'
        #     var = "\nCM_I: \n" + str(np.round(Cm_i, 2))
        #     with open(path, 'a') as file:
        #         file.write(var)
        # Kalman Filter Update Steps
        x_hat2_i, cfp['Y_i'], cfp['t_hat_i'] = update_y(cfp, Cm_i, ym2_i.reshape(cfp['nb'], 1), cfp['Y_i'], cfp['t_hat_i'])
        x_hat2_r, cfp['Y_r'], cfp['t_hat_r'] = update_x(cfp, Cm_r, ym2_r.reshape(cfp['nb'] ,1), cfp['Y_r'], cfp['t_hat_r'])
        all_i.append(x_hat2_i.squeeze())
        all_r.append(x_hat2_r.squeeze())
        cfp['Y_r'] = cfp['Y_r'] + np.eye(cfp['Y_r'].shape[0], cfp['Y_r'].shape[1])# * eps
        cfp['Y_i'] = cfp['Y_i'] + np.eye(cfp['Y_i'].shape[0], cfp['Y_i'].shape[1])# * eps
        all_Yi.append(cfp['Y_i'])
        all_Yr.append(cfp['Y_r'])

    # --------------------------------------- averages loop and Kalman updates -----------------------------------------
    # eps = np.finfo(float).eps
    # path = p['runs_dir'] + p['run_name'] + '/rounded.txt'
    # var = "\nY_I: \n" + str(np.round(all_Yi[0], 2))
    # with open(path, 'a') as file:
    #     file.write(var)
    # print("Y_I: \n%s" % str(np.round(all_Yi[0], 2)))
    for y_r, y_i in zip(all_Yr, all_Yi):
        # y_r = y_r + np.eye(y_r.shape[0], y_r.shape[1]) * eps
        # y_i = y_i + np.eye(y_i.shape[0], y_i.shape[1]) * eps
        if is_pos_def(y_r) and is_pos_def(y_i):
            pass
        else:
            print("One of the resulting consensus covariance matrices does NOT have all eigen values positive*************") # (P^T * P) / 2
            if not(check_symmetric(y_r)) and not(check_symmetric(y_i)):
                print("The matrices are not symmetric")
    return all_i, all_r, all_Yi, all_Yr, cfp

def is_pos_def(x):
    return np.all(np.linalg.eigvals(x) > 0)
def check_symmetric(a, rtol=1e-05, atol=1e-08):
    return np.allclose(a, a.T, rtol=rtol, atol=atol)

def get_consensus_ode(y0_, p, cfp, jj, phi2_):
    t_span = np.asarray([i * p['time_step'] for i in range(1 + p['num_samples'])])
    fixed_step_size = t_span[:2]
    t0, t1 = fixed_step_size[0], fixed_step_size[1]  # start and end
    t = np.linspace(t0, t1, len(cfp['ctime']))  # the points of evaluation of solution

    case = myfuncs(my_ode_fun, fargs=[phi2_, cfp])
    t, y = actual_ode(case, y0_, t0, t)
    y = y.real  # get rid imags
    return t, y

def my_ode_fun( t, y, phi, cfp ):      # eq 9 from Dr. Peterson Paper
    nu = y[:cfp['N']]      # grabs the first N elements of y
    eta = y[cfp['N']:]     # grabs all elements of y after N

    nu = nu.reshape( (nu.shape[0], 1) )
    eta = eta.reshape((eta.shape[0], 1))
    phi = phi.reshape((phi.shape[0], 1))
    # print("g: %s" % str(cfp['g']))
    # print("phi: %s" % str(phi))
    # print("nu: %s" % str(nu))
    # print("Kp: %s" % str(cfp['Kp']))
    # print("L: %s" % str(cfp['L']))
    # print("Ki: %s" % str(cfp['Ki']))
    # print("eta: %s" % str(eta))
    nu_dot = cfp['g'] * (phi - nu) - (cfp['Kp'] * np.matmul(cfp['L'], nu)) + (cfp['Ki'] * np.matmul(cfp['L'], eta))
    eta_dot = -cfp['Ki'] * np.matmul( cfp['L'], nu )

    return np.concatenate( ( nu_dot, eta_dot), axis=0 ).squeeze()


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

def consensus_initialization(p):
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
    if p['num_part'] == 2:
        cfp['L'] = np.asarray( [ [4, -1], [-1, 4] ] )
    elif p['num_part'] == 3:
        cfp['L'] = np.asarray([[4, -1, -1], [-1, 4, -1], [-1, -1, 4]])
    elif p['num_part'] == 4:
        cfp['L'] = np.asarray([[4, -1, -1, -1], [-1, 4, -1, -1], [-1, -1, 4, -1], [-1, -1, -1, 4]])
    elif p['num_part'] == 5:
        cfp['L'] = np.asarray([[4, -1, -1, -1, -1], [-1, 4, -1, -1, -1], [-1, -1, 4, -1, -1], [-1, -1, -1, 4, -1],
                                [-1, -1, -1, -1, 4]])
    elif p['num_part'] == 6:
        cfp['L'] = np.asarray([[4, -1, -1, 0, -1, -1], [-1, 4, -1, -1, 0, -1], [-1, -1, 4, -1, -1, 0],
                               [0, -1, -1, 4, -1, -1], [-1, 0, -1, -1, 4, -1], [-1, -1, 0, -1, -1, 4]])
    elif p['num_part'] == 7:
        cfp['L'] = np.asarray([[4, -1, -1, 0, 0, -1, -1], [-1, 4, -1, -1, 0, 0, -1], [-1, -1, 4, -1, -1, 0, 0],
                               [0, -1, -1, 4, -1, -1, 0],
                               [0, 0, -1, -1, 4, -1, -1], [-1, 0, 0, -1, -1, 4, -1], [-1, -1, 0, 0, -1, -1, 4]])
    cfp['first'] = True
    cfp['R'] = cfp['Ri'] * np.ones((cfp['N'], 1))
    cfp['Rm'] = cfp['Ri'] * np.eye(cfp['N'])
    cfp['Y_r'] = np.eye(cfp['nb']) * 0.01
    cfp['Y_i'] = np.eye(cfp['nb']) * 0.01
    cfp['F_r'] = np.eye(cfp['nb'])
    cfp['F_i'] = np.eye(cfp['nb'])
    cfp['Q_r'] = np.eye(cfp['nb']) * 0
    cfp['Q_i'] = np.eye(cfp['nb']) * 0
    cfp['t_hat_r'] = np.zeros((cfp['nb'], 1))
    cfp['t_hat_i'] = np.zeros((cfp['nb'], 1))
    cfp['ym1_r'] = np.zeros((cfp['nb'], cfp['N']))
    cfp['ym1_i'] = np.zeros((cfp['nb'], cfp['N']))
    cfp['phi_r'] = np.zeros((cfp['n'], cfp['N']))
    cfp['phi_i'] = np.zeros((cfp['n'], cfp['N']))
    cfp['phi2_r'] = np.zeros((cfp['n'], cfp['N']))
    cfp['phi2_i'] = np.zeros((cfp['n'], cfp['N']))

    return cfp
