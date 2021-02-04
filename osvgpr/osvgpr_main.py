from filters.filters import cent_info_filter
from gpr.gp import central_update_wind_field



def main_osvgpr( r, z, p ):
    # centralized information filter method
    cen_x_hat2_i, cen_x_hat2_r = cent_info_filter(r, z, p)

    non_param_err_total, semi_param_err_total, param_err_total, non_cov = central_update_wind_field(r, cen_x_hat2_r, cen_x_hat2_i, p)

    print('{:<23} {:<25} {:<25} {:<25}'.format("Centralized Total Error", "Non-Parametric", "Semi-Parametric", "Parametric"))
    print('{:<23} {:<25} {:<25} {:<25}'.format('', non_param_err_total, semi_param_err_total, param_err_total))

    return non_param_err_total, semi_param_err_total, param_err_total, non_cov



class OSVGPR(object):
    def __init__(self, p):
        nb = p['nb']
        F_i = p['F_i']
        F_r = p['F_r']
        Q_i = p['Q_i']
        Q_r = p['Q_r']
        R_i = p['R_i']
        Y_i_cen = p['Y_i_cen']
        Y_r_cen = p['Y_r_cen']
        num_part = p['num_part']
        boundary = p['boundary']
        t_hat_r_cen = p['t_hat_r_cen']
        t_hat_i_cen = p['t_hat_i_cen']

