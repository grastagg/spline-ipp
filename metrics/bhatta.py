import numpy as np

def bhattacharyya_gaussian_distance(mean1, mean2, cov1, cov2) -> int:   # IMPORTANT: LOOK into SLOGDET with neg sign *************************************************************
    """
    Taken from https://www.kaggle.com/debanga/statistical-distances July 2021
    Estimate Bhattacharyya Distance (between Gaussian Distributions)

    Args:
        mean1 and cov1: a sample gaussian distribution 1
        mean2 and cov2: a sample gaussian distribution 2

    Returns:
        Bhattacharyya distance, lower means the distributions are very similar
    """
    cov = (1 / 2) * (cov1 + cov2)

    T1 = (1 / 8) * ( np.sqrt((mean1 - mean2) @ np.linalg.inv(cov) @ (mean1 - mean2).T) ) #[0][0] )
    T2 = (1 / 2) * np.log( np.linalg.slogdet(cov)[1] / np.sqrt(np.linalg.slogdet(cov1)[1] * np.linalg.slogdet(cov2)[1]) )

    return T1 + T2