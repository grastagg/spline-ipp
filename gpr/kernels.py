import numpy as np



def laplace_kernel(real_left, real_right, imag_left, imag_right, p):
    '''
        Implementation of the Laplacian Kernel Function (very similar to SE kernel except uses L1 Norm and no 1/2)
        Inputs: Corresponding Data Points to run through the kernel
        Output: Covariance Matrix
    '''
    # k = p['sigma_f'] * ( np.exp(-p['length_scale'] * np.abs(np.sqrt((real_left - real_right)**2 + (imag_left - imag_right)**2))) )            # Original good with length scale at 0.01         d
    k = p['sigma_f'] * ( np.exp(-(1/p['length_scale']) * (np.abs(real_left - real_right) + np.abs(imag_left - imag_right))) )                   # Real Laplacian length scale at 10...            60.7207         8.0737         10.4873
    # k = p['sigma_f'] * (np.exp(-(1 / (p['length_scale'] ** (1 / 2))) * (np.abs(real_left - real_right) + np.abs(imag_left - imag_right))))    # Real Laplacian length scale at 10...            95.6822         9.0395         10.4873
    return k

'''
The L2 norm is denoted by the equation sqrt( a1^2 + a2^2 + a3^2 )
The L1 norm is denoted by the equation |a1| + |a2| + |a3|
'''

def SE_kernel(real_left, real_right, imag_left, imag_right, p):
    '''
    Implementation of the Squared Exponential Kernel Function (it uses an L2 Norm)
    Inputs: Corresponding Data Points to run through the kernel
    Output: Covariance Matrix
    Length Scale Info: The length_scale determines the length of the 'wiggles' in your function. In general, you won't be able
        to extrapolate more than length_scale units away from your data.
    Sigma F Info: The output variance σ2 determines the average distance of your function away from its mean.
        Every kernel has this parameter out in front; it's just a scale factor.
    '''
    k = p['sigma_f'] * ( np.exp((-1/2) * (p['length_scale']) * (np.sqrt((real_left - real_right)**2 + (imag_left - imag_right)**2))**2) )     # performs well with length scale at 10...        93.7378         8.9118         10.4873
    return k

def E_kernel(real_left, real_right, imag_left, imag_right, p):
    '''
    Implementation of the Exponential Kernel Function (it uses an L2 Norm but leaves out the square from SE ^)
    Inputs: Corresponding Data Points to run through the kernel
    Output: Covariance Matrix
    Length Scale Info: The length_scale determines the length of the 'wiggles' in your function. In general, you won't be able
        to extrapolate more than length_scale units away from your data.
    Sigma F Info: The output variance σ2 determines the average distance of your function away from its mean.
        Every kernel has this parameter out in front; it's just a scale factor.
    '''
    k = p['sigma_f'] * (np.exp((-1 / 2) * (1 / p['length_scale']) * np.sqrt((real_left - real_right)**2 + (imag_left - imag_right)**2)))        # length scale at 10...                           53.4860         7.5785         10.4873
                                                                                                                                                # length scale at 10...                           62.6927         9.0909         10.4873
    return k