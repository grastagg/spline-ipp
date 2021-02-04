from filters.filters import cent_info_filter
from gpr.gp import central_update_wind_field



def centralized_main( r, z, p):
    # centralized information filter method
    cen_x_hat2_i, cen_x_hat2_r = cent_info_filter(r, z, p)

    non_param_err_total, semi_param_err_total, param_err_total, non_cov = central_update_wind_field(r, cen_x_hat2_r, cen_x_hat2_i, p)

    print('{:<23} {:<25} {:<25} {:<25}'.format("Centralized Total Error", "Non-Parametric", "Semi-Parametric", "Parametric"))
    print('{:<23} {:<25} {:<25} {:<25}'.format('', non_param_err_total, semi_param_err_total, param_err_total))

    return non_param_err_total, semi_param_err_total, param_err_total, non_cov