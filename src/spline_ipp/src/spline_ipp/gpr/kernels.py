import numpy as np

'''
Kernel Information / Assumptions
    - Assuming that the 1 / length_scale is just being adjusted for in the tuning of length scale
    - The L2 norm is denoted by the equation sqrt( a1^2 + a2^2 + a3^2 )
    - The L1 norm is denoted by the equation |a1| + |a2| + |a3|
    - Length Scale Info: The length_scale determines the length of the 'wiggles' in your function. 
        In general, you won't be able to extrapolate more than length_scale units away from your data.
    - Sigma F Info: The output variance σ2 determines the average distance of your function away from its mean.
        Every kernel has this parameter out in front; it's just a scale factor.
    - Inputs: Corresponding Data Points to run through the kernel
    - Output: Covariance Matrix
'''
# TODO: Remember Isotropic vs Anistropic, the correlation in the x/y being equal

def laplace_kernel(real_left, real_right, imag_left, imag_right, p):
    '''
    Implementation of the Laplacian Kernel Function (very similar to SE kernel except uses L1 Norm and no 1/2)
    '''
    # k = 1 * (np.exp(-0.01 * np.abs(np.sqrt((real_left - real_right) ** 2 + (imag_left - imag_right) ** 2))))
    k = p['sigma_f'] * ( np.exp(-p['length_scale'] * np.abs(np.sqrt((real_left - real_right)**2 + (imag_left - imag_right)**2))) )          # Original good with length scale at 0.01         d
    # k = p['sigma_f'] * ( np.exp(-(p['length_scale']) * (np.abs(real_left - real_right) + np.abs(imag_left - imag_right))) )                   # Real Laplacian length scale at 10...            60.7207         8.0737         10.4873
    # k = p['sigma_f'] * (np.exp(-((p['length_scale'] ** (1 / 2))) * (np.abs(real_left - real_right) + np.abs(imag_left - imag_right))))      # Real Laplacian length scale at 10...            95.6822         9.0395         10.4873
    return k

def vec_laplace_kernel(reals, imags, p):
    '''
    Vectorized implementation of the Laplacian Kernel Function (very similar to SE kernel except uses L1 Norm and no 1/2)
    '''
    # k = 1 * (np.exp(-0.01 * np.abs(np.sqrt((real_left - real_right) ** 2 + (imag_left - imag_right) ** 2))))
    k = p['sigma_f'] * ( np.exp(-p['length_scale'] * np.abs(np.sqrt((reals)**2 + (imags)**2))) )          # Original good with length scale at 0.01         d
    # k = p['sigma_f'] * ( np.exp(-(p['length_scale']) * (np.abs(real_left - real_right) + np.abs(imag_left - imag_right))) )                   # Real Laplacian length scale at 10...            60.7207         8.0737         10.4873
    # k = p['sigma_f'] * (np.exp(-((p['length_scale'] ** (1 / 2))) * (np.abs(real_left - real_right) + np.abs(imag_left - imag_right))))      # Real Laplacian length scale at 10...            95.6822         9.0395         10.4873
    return k

def unbound_vec_laplace_kernel(diffs, p):
    k = p['sigma_f'] * ( np.exp(-p['length_scale'] * np.abs(np.sqrt( np.sum(np.asarray([diff**2 for diff in diffs]), axis=0) ))) )
    return k

def shorter_unbound_vec_laplace_kernel(diffs, sf, ls):
    k = sf * ( np.exp(-ls * np.sqrt( np.sum(np.array(diffs)**2, axis=0) )))
    return k



def SE_kernel(real_left, real_right, imag_left, imag_right, p):
    '''
    Implementation of the Squared Exponential Kernel Function (it uses an L2 Norm)
    '''
    k = p['sigma_f'] * ( np.exp((-1/2) * (p['length_scale']) * (np.sqrt((real_left - real_right)**2 + (imag_left - imag_right)**2))**2) )     # performs well with length scale at 10...        93.7378         8.9118         10.4873
    return k

def E_kernel(real_left, real_right, imag_left, imag_right, p):
    '''
    Implementation of the Exponential Kernel Function (it uses an L2 Norm but leaves out the square from SE ^)
    '''
    k = p['sigma_f'] * (np.exp((-1 / 2) * (p['length_scale']) * np.sqrt((real_left - real_right)**2 + (imag_left - imag_right)**2)))        # length scale at 10...                           53.4860         7.5785         10.4873
                                                                                                                                            # length scale at 10...                           62.6927         9.0909         10.4873
    return k