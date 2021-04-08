import numpy as np



def laplace_kernel(real_left, real_right, imag_left, imag_right, p):
    '''
        Implementation of the Laplacian Kernel Function (very similar to SE kernel)
        Inputs: Corresponding Data Points to run through the kernel
        Output: Covariance Matrix
    '''
    return p['sigma_f'] * ( np.exp(-p['length_scale'] * np.abs(np.sqrt((real_left - real_right)**2 + (imag_left - imag_right)**2))) )

def SE_kernel(real_left, real_right, imag_left, imag_right, p):
    '''
    Implementation of the Squared Exponential Kernel Function
    Inputs: Corresponding Data Points to run through the kernel
    Output: Covariance Matrix
    Length Scale Info: The length_scale determines the length of the 'wiggles' in your function. In general, you won't be able
        to extrapolate more than length_scale units away from your data.
    Sigma F Info: The output variance σ2 determines the average distance of your function away from its mean.
        Every kernel has this parameter out in front; it's just a scale factor.
    '''
    return p['sigma_f'] * ( np.exp(-p['length_scale'] * np.abs(np.sqrt((real_left - real_right)**2 + (imag_left - imag_right)**2))) )
    # TODO: Implement SE