import numpy as np
from termcolor import colored
from visualize import plot_flow_field_info
from ode import get_beta, get_estimated_beta



def update_wind_field( r, x_hat2_r, x_hat2_i, p ):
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
    estimate_X, estimate_Y, wind_variance = non_parametric(r, p)

    #-------------SEMI-PARAMETRIC MODEL-------------
    estimate_X_res, estimate_Y_res, wind_variance_res = semi_parametric( r, x_hat2_r, x_hat2_i, p)

    non_param_err, semi_param_err, param_err = plot_flow_field_info( r, estimate_X, estimate_Y, wind_variance, estimate_X_res,
                                                        estimate_Y_res, wind_variance_res, p, x_hat2_r, x_hat2_i )

    return non_param_err, semi_param_err, param_err


def semi_parametric( r, x_hat2_r, x_hat2_i, p):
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

def non_parametric( r, p ):
    f = get_beta(r, p['boundary'], p)

    temp_wind = np.concatenate( (p['wind_field_measures'],
                         np.asarray([r.real, r.imag, (f.real).flatten(), (f.imag).flatten()]).transpose() )) \
        if p['wind_field_measures'].size else np.asarray(
        [r.real, r.imag, (f.real).flatten(), (f.imag).flatten()]).transpose()
    p['wind_field_measures'] = temp_wind

    p['wind_field_measures'] = prune_measurements(p)

    estimate_X, estimate_Y, wind_variance = GPR_calc(p, p['wind_field_measures'])
    return estimate_X, estimate_Y, wind_variance

def GPR_calc( p, wind ):
    '''
        Description
        :param p: Global Parameters for this run
        :param wind: either the wind field measures with or without info filter
        :return X estimate, Y estimate, wind variance:
    '''
    K_GPR = np.zeros((wind.shape[0], wind.shape[0]))

    for i in range( K_GPR.shape[0] ):
        for j in range( K_GPR.shape[0] ):
            K_GPR[i, j] = np.exp( -p['lambda'] * np.abs( np.sqrt( (
                                            wind[i][0] - wind[j][0] )**2 +
                                            ( wind[i][1] - wind[j][1] )**2 ) ) )

    # if np.linalg.det(K_GPR) == 0:
    #     raise Warning("K_GPR is NOT invertible because determinant is 0")

    # Update Ks (which is the relationship between measurement points and the grid points)
    Ks = np.zeros( (wind.shape[0], p['want'].shape[0]) )
    for i in range( wind.shape[0] ):
        Ks[i,:] = np.exp( -p['lambda'] * np.abs( np.sqrt( (p['want'][:,0] - wind[i][0])**2 +
                                                          ( p['want'][:,1] - wind[i][1])**2 ) ) )   # kernel function for the GP

    # Estimate Wind Velocities in X direction
    estimate_X = np.matmul( np.matmul( Ks.transpose(), np.linalg.inv(K_GPR) ), wind[:,2] )

    # Estimate Wind Velocities in Y direction
    estimate_Y = np.matmul( np.matmul( Ks.transpose(), np.linalg.inv(K_GPR) ), wind[:, 3] )

    # Variance of estimate Uncertainty
    wind_variance = np.matmul(
            (np.matmul( -Ks.transpose(), np.linalg.inv( ( K_GPR + p['wind_sensor_error'] * np.eye(K_GPR.shape[0]) ) ) )),
            Ks) + p['k_ss']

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