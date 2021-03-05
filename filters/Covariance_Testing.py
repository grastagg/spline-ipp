import sys
import numpy as np

def find_linear_comb_solution(coefficients, constants):
    return np.matmul( coefficients, constants )
def find_normal_solution(co, const):
    return (co[0]*const[0] + co[1]*const[1] + co[2]*const[2])

def find_lin_comb_cov(orig, constants):
    return np.matmul( np.matmul(constants.reshape(1, constants.shape[0]), orig), constants.reshape(constants.shape[0], 1) )
def find_normal_covariance(orig_cov, constants):
    cov_00 = constants[0] * constants[0] * orig_cov[0][0]
    cov_01 = constants[0] * constants[1] * orig_cov[0][1]
    cov_02 = constants[0] * constants[2] * orig_cov[0][2]
    cov_10 = constants[1] * constants[0] * orig_cov[1][0]
    cov_11 = constants[1] * constants[1] * orig_cov[1][1]
    cov_12 = constants[1] * constants[2] * orig_cov[1][2]
    cov_20 = constants[2] * constants[0] * orig_cov[2][0]
    cov_21 = constants[2] * constants[1] * orig_cov[2][1]
    cov_22 = constants[2] * constants[2] * orig_cov[2][2]

    return cov_01 + cov_02 + cov_12 + cov_00 + cov_11 + cov_22 + cov_10 + cov_20 + cov_21

def main():
    constants = np.asarray([ 2, 3, 4 ])
    coefficients = np.asarray([ .9, .8, .7 ])
    orig_cov = np.asarray([
        [.2, .3, .5],
        [.4, .6, .7],
        [.1, .8, .9]
    ])
    print("Constants: %s" % str(constants))
    print("Coefficients: %s" % str(coefficients))
    print("Original Covariance: \n%s" % str(orig_cov))

    # -------------------- transforming coefficients ---------------------------
    lin_comb_solution = find_linear_comb_solution(coefficients, constants)
    normal_solution = find_normal_solution(coefficients, constants)
    print("Coefficient conversions:: Normal Version: %s\tLinear Combination Version: %s" % (str(normal_solution), str(lin_comb_solution)))
    assert lin_comb_solution == normal_solution
    # -------------------- transforming coefficients ---------------------------

    # -------------------- transforming covariances  ---------------------------
    lin_comb_cov = find_lin_comb_cov(orig_cov, constants)[0][0]
    normal_cov = find_normal_covariance(orig_cov, constants)
    print("Converted Covariance:: Normal Version: %s\tLinear Combination Version: %s" % (str(normal_cov), str(lin_comb_cov)))
    assert lin_comb_cov == normal_cov
    # -------------------- transforming covariances  ---------------------------

if __name__ == '__main__':
    main()