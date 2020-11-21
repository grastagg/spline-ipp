import numpy as np
from termcolor import colored
from visualize import plot_flow_field_info
from ode import get_beta, get_estimated_beta

def decentral_update_wind_field( agent, p ):
    '''
        Description
        :param r: descr
        :param a_r_close: descr
        :param a_i_close: Global Parameters for this run
        :param p: Global Parameters for this run
        :return :
    '''
    # print(colored("Updating Wind Field...", 'green'))
    r = agent.get_position()
    x_hat2_r = agent.get_x_hat2_r()
    x_hat2_i = agent.get_x_hat2_i()
    '''get the true wind field at the particle locations.  Note: particle is synonomous with UAV or vehicle since we 
    are using a "particle" model for the behavior of the system (i.e. control the turn-rate, but not the speed)'''

    #-------------NON-PARAMETRIC MODEL-------------
    estimate_X, estimate_Y, wind_variance = dec_non_parametric(agent, p)

    agent.set_gp_x( estimate_X )
    agent.set_gp_y( estimate_Y )
    agent.set_gp_covariance( wind_variance )

    #-------------SEMI-PARAMETRIC MODEL-------------
    # estimate_X_res, estimate_Y_res, wind_variance_res = dec_semi_parametric( r, x_hat2_r, x_hat2_i, p)
    #
    # agent.set_semi_gp_x( estimate_X_res )
    # agent.set_semi_gp_y( estimate_Y_res )
    # agent.set_semi_gp_covariance( wind_variance_res )

    estimate_X_res, estimate_Y_res, wind_variance_res = 0+0j,0+0j,0+0j

    non_param_err, semi_param_err, param_err = plot_flow_field_info( r, estimate_X, estimate_Y, wind_variance, estimate_X_res,
                                                        estimate_Y_res, wind_variance_res, p, x_hat2_r, x_hat2_i )

    agent.set_non_param_error( non_param_err )
    agent.set_semi_error( semi_param_err )
    agent.set_param_error( param_err )

    return agent

def central_update_wind_field( r, x_hat2_r, x_hat2_i, p ):
    '''
        Description
        :param r: descr
        :param a_r_close: descr
        :param a_i_close: Global Parameters for this run
        :param p: Global Parameters for this run
        :return :
    '''
    print(colored("Updating Wind Field...", 'green'))
    num_vehicles = r.shape[0]
    '''get the true wind field at the particle locations.  Note: particle is synonomous with UAV or vehicle since we 
    are using a "particle" model for the behavior of the system (i.e. control the turn-rate, but not the speed)'''

    #-------------NON-PARAMETRIC MODEL-------------
    estimate_X, estimate_Y, wind_variance = cen_non_parametric(r, p)

    #-------------SEMI-PARAMETRIC MODEL-------------
    estimate_X_res, estimate_Y_res, wind_variance_res = cen_semi_parametric( r, x_hat2_r, x_hat2_i, p)

    non_param_err, semi_param_err, param_err = plot_flow_field_info( r, estimate_X, estimate_Y, wind_variance, estimate_X_res,
                                                        estimate_Y_res, wind_variance_res, p, x_hat2_r, x_hat2_i )

    return non_param_err, semi_param_err, param_err


def dec_semi_parametric( r, x_hat2_r, x_hat2_i, p):
    return 0,0,0
    temp_res = np.concatenate((p['dec_wind_field_measures_res'],
                        np.asarray([r.real, r.imag, np.zeros(r.shape[0]), np.zeros(r.shape[0])]).transpose())) \
        if p['dec_wind_field_measures_res'].size else np.asarray(
        [r.real, r.imag, np.zeros(r.shape[0]), np.zeros(r.shape[0])]).transpose()
    p['dec_wind_field_measures_res'] = temp_res

    f_res = get_beta(p['dec_wind_field_measures_res'][:, 0] + p['dec_wind_field_measures_res'][:, 1] * 1j, p['boundary'], p)
    parametric_f_all = (get_estimated_beta(p['dec_wind_field_measures_res'][:, 0] + p['dec_wind_field_measures_res'][:, 1] * 1j,
                                           x_hat2_r, p['boundary']) +
                        get_estimated_beta(p['dec_wind_field_measures_res'][:, 0] + p['dec_wind_field_measures_res'][:, 1] * 1j,
                                           x_hat2_i, p['boundary']) * 1j)
    z_hat = f_res - parametric_f_all  # this will look at the error rather than the straight measurement
    p['dec_wind_field_measures_res'][:, 2] = z_hat.real
    p['dec_wind_field_measures_res'][:, 3] = z_hat.imag
    estimate_X_res, estimate_Y_res, wind_variance_res = GPR_calc(p, p['dec_wind_field_measures_res'])
    return estimate_X_res, estimate_Y_res, wind_variance_res

def cen_semi_parametric( r, x_hat2_r, x_hat2_i, p):
    temp_res = np.concatenate((p['wind_field_measures_res'],
                        np.asarray([r.real, r.imag, np.zeros(r.shape[0]), np.zeros(r.shape[0])]).transpose())) \
        if p['wind_field_measures_res'].size else np.asarray(
        [r.real, r.imag, np.zeros(r.shape[0]), np.zeros(r.shape[0])]).transpose()
    p['wind_field_measures_res'] = temp_res

    f_res = get_beta(p['wind_field_measures_res'][:, 0] + p['wind_field_measures_res'][:, 1] * 1j, p['boundary'], p)
    parametric_f_all = (get_estimated_beta(p['wind_field_measures_res'][:, 0] + p['wind_field_measures_res'][:, 1] * 1j,
                                           x_hat2_r, p['boundary']) +
                        get_estimated_beta(p['wind_field_measures_res'][:, 0] + p['wind_field_measures_res'][:, 1] * 1j,
                                           x_hat2_i, p['boundary']) * 1j)
    z_hat = f_res - parametric_f_all  # this will look at the error rather than the straight measurement
    p['wind_field_measures_res'][:, 2] = z_hat.real
    p['wind_field_measures_res'][:, 3] = z_hat.imag
    estimate_X_res, estimate_Y_res, wind_variance_res = GPR_calc(p, p['wind_field_measures_res'])
    return estimate_X_res, estimate_Y_res, wind_variance_res

def dec_non_parametric( agent, p ):
    # return 0,0,0
    r = agent.get_position()
    wind_f_m = agent.get_wind_field_meas()
    f = get_beta(r, p['boundary'], p)

    temp_wind = np.concatenate( (wind_f_m,
                         np.asarray([r.real, r.imag, (f.real).flatten(), (f.imag).flatten()]).transpose() )) \
        if wind_f_m.size else np.asarray(
        [r.real, r.imag, (f.real).flatten()[0], (f.imag).flatten()[0]]).transpose()
    wind_f_m = temp_wind

    # wind_f_m = prune_measurements(p)

    agent.set_wind_field_meas(wind_f_m)

    estimate_X, estimate_Y, wind_variance = GPR_calc(p, agent.get_wind_field_meas())

    return estimate_X, estimate_Y, wind_variance

def cen_non_parametric( r, p ):
    f = get_beta(r, p['boundary'], p)

    temp_wind = np.concatenate( (p['wind_field_measures'],
                         np.asarray([r.real, r.imag, (f.real).flatten(), (f.imag).flatten()]).transpose() )) \
        if p['wind_field_measures'].size else np.asarray(
        [r.real, r.imag, (f.real).flatten(), (f.imag).flatten()]).transpose()
    p['wind_field_measures'] = temp_wind

    # p['wind_field_measures'] = prune_measurements(p)

    estimate_X, estimate_Y, wind_variance = GPR_calc(p, p['wind_field_measures'])
    return estimate_X, estimate_Y, wind_variance

def GPR_calc( p, wind ):
    '''
        Description
        :param p: Global Parameters for this run
        :param wind: either the wind field measures with or without info filter
        :return X estimate, Y estimate, wind variance:
    '''
    if len(wind.shape) > 1:
        K_GPR = np.zeros((wind.shape[0], wind.shape[0]))

        for i in range( K_GPR.shape[0] ):                               # Why are we grabbing the position here in this for loop? Why not get the other f? **********************************************
            for j in range( K_GPR.shape[0] ):
                K_GPR[i, j] = np.exp( -p['lambda'] * np.abs( np.sqrt( ( wind[i][0] - wind[j][0] )**2 + ( wind[i][1] - wind[j][1] )**2 ) ) )

    else:   # Decentralized version...............WHAT SHOULD WE DO HERE FOR SINGLE MEASUREMENT????????????
        K_GPR = np.zeros((2, 2))
        for i in range( K_GPR.shape[0] ):
            for j in range( K_GPR.shape[0] ):
                if i == 0 and j == 0:
                    K_GPR[i, j] = np.exp( -p['lambda'] * np.abs( np.sqrt( (wind[0] - wind[0] )**2 + ( wind[1] - wind[1] )**2 ) ) )
                else:
                    K_GPR[i, j] = 0#np.exp(-p['lambda'] * np.abs(np.sqrt((wind[0] - wind[0]) ** 2 + (wind[1] - wind[1]) ** 2)))

    # if np.linalg.det(K_GPR) == 0:
    #     raise Warning("K_GPR is NOT invertible because determinant is 0")

    # Update Ks (which is the relationship between measurement points and the grid points)
    Ks = np.zeros( (wind.shape[0], p['want'].shape[0]) )
    for i in range( wind.shape[0] ):
        Ks[i,:] = np.exp( -p['lambda'] * np.abs( np.sqrt( (p['want'][:,0] - wind[i][0])**2 +
                                                          ( p['want'][:,1] - wind[i][1])**2 ) ) )   # kernel function for the GP

    # Estimate Wind Velocities in X direction
    estimate_X = np.matmul( np.matmul( Ks.transpose(), np.linalg.inv(K_GPR + p['wind_sensor_error']) ), wind[:,2] ) # k_star.transpose() * K_GPR^(-1) * target.....* in this case meaning matmul

    # Estimate Wind Velocities in Y direction
    estimate_Y = np.matmul( np.matmul( Ks.transpose(), np.linalg.inv(K_GPR + p['wind_sensor_error']) ), wind[:, 3] )

    # Variance of estimate Uncertainty
    wind_variance = np.matmul(
            (np.matmul( -Ks.transpose(), np.linalg.inv( ( K_GPR + p['wind_sensor_error'] * np.eye(K_GPR.shape[0]) ) ) )),
            Ks) + p['k_ss']

    # k_ss is the covariance matrix between the points in the test set is k**
    # K_GPR is the covariance matrix for the training data is K
    # Ks is the covariance matrix between the training data and the test set is k*
    # estimate_X is the mean in the x direction
    # estimate_Y is the mean in the y direction
    # wind_variance is the resulting covariance matrix for the GP

    # Question: Why are we not adding error/noise to the two mean calculations? Eq. 18.6 page 398 in Marsland's Book Machine Learning An Algorithmic Perspective
    

    # ONLY FOR RBF and we aren't using RBF so ignore
    # Question: Is lambda equal to the -(1/2*(l^2)) from Eq. 18.2 page 397? Why is it defaulted to 0.1?
        # l is the lgngth scale, it changes the degree of smoothing, trading it off against how well the curve matches the training data
        # length scale says something about how quickly the function changes as the inputs vary
    # Question: Where is the sigma_f^2 aka signal variance term from Eq. 18.2? Is it enveloped in lambda?
        # Signal Variance changes the overall variance of the function...I think

    return estimate_X, estimate_Y, wind_variance


def prune_measurements( p ):
    '''
        Delete the measurement with least spread, this would be used if we have a storage limit, essentially this
        method looks at all the measurements and will delete measurement points that are most similar to another
        measurement point (ie almost deleting duplicate measurements due to memory constraints)
        :param p: Global Parameters for this run
        :return pruned: Which is a list of np arrays that contain the pruned version of our measurements
    '''
    return p['wind_field_measures']