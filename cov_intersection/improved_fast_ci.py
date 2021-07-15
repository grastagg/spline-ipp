import time
import torch
import numpy as np
from enum import Enum
from numpy.linalg import slogdet
from numpy.linalg import inv, det
from scipy.optimize import fminbound


class PerformanceCriterion(Enum):
    TRACE = 1,
    DETERMINANT = 2


class ImprovedCovarianceIntersection(object):
    def __init__(self):
        self.performance_version = PerformanceCriterion.DETERMINANT
        self.performance_criterion = det
        self.algorithm_name = "Improved Fast Covariance Intersection"
        self.algorithm_abbreviation = "IFCI"


    def fuse( self, means, covs ):
        if len(covs) == 1:
            return means[0], covs[0]

        # start = time.time()
        # inv_covs = [ inv(c) for c in covs ] # invert all so we can use them for IFCI
        inv_covs = [ torch.linalg.inv(torch.FloatTensor(c)).numpy() for c in covs ]
        # print("torch invs: %s seconds" % str(time.time()-start))

        # start = time.time()
        omegas = []
        if len(covs) == 2: # only fusing two covariant matrices
            omegas = self.get_two_omega( inv_covs )
        else: # fusing more than 2 covariance matrices
            omegas = self.get_all_omegas( inv_covs )
        # print("omegas: %s seconds" % str(time.time() - start))

        # print("Omegas: %s" % str(omegas))
        # start = time.time()
        cov = inv( np.asarray( [ np.multiply(omegas[i], inv_covs[i]) for i in range(len(omegas)) ] ).sum(axis=0) )
        # print("big cov time: %s seconds" % str(time.time()-start))

        # start = time.time()
        mean = np.dot(cov, np.asarray( [ np.dot(np.multiply(omegas[i], inv_covs[i]), means[i]) for i in range(len(omegas)) ] ).sum(axis=0) )
        # print("big mean time: %s seconds" % str(time.time() - start))

        # print("Old Cov shape: %s" % str(covs[0].shape))
        # print("New Cov shape: %s" % str(cov.shape))
        # print("Old Mean shape: %s" % str(means[0].shape))
        # print("New Mean Shape: %s" % str(mean.shape))

        return mean, cov

    def get_two_omega( self, inv_covs ):
        # TORCH has been WAY faster than np in these cases
        t_covs = [ torch.FloatTensor(ii) for ii in inv_covs ]
        double_det = torch.linalg.slogdet( t_covs[0] + t_covs[1] )[1]
        det_1 = torch.linalg.slogdet( t_covs[0] )[1]
        det_2 = torch.linalg.slogdet( t_covs[1] )[1]

        # double_det = slogdet(inv_covs[0] + inv_covs[1])
        # double_det = double_det[0] * double_det[1]
        # det_1 = slogdet(inv_covs[0])
        # det_1 = det_1[0] * det_1[1]
        # det_2 = slogdet(inv_covs[1])
        # det_2 = det_2[0] * det_2[1]

        omega_1 = ( ( double_det - det_2 + det_1 ) / ( 2 * double_det ) )
        omega_2 = ( ( double_det - det_1 + det_2 ) / ( 2 * double_det ) )
        return [omega_1, omega_2]


    def get_all_omegas( self, inv_covs ):
        n = len(inv_covs)
        big_i = np.asarray(inv_covs).sum(axis=0)
        det_big_i = self.slogdet_f(big_i)
        denom_i = np.asarray([self.slogdet_f(inv_covs[i]) - self.slogdet_f(big_i - inv_covs[i]) for i in range(n)]).sum(axis=0)
        omegas = [(det_big_i - self.slogdet_f(big_i - inv_covs[i]) + self.slogdet_f(inv_covs[i])) / (n * det_big_i + denom_i) for i in range(n)]
        return omegas

    def slogdet_f(self, mat):
        (sign, det_out) = slogdet(mat)
        return sign * det_out


    # def fuse(self, mean_a, cov_a, mean_b, cov_b):
    #     omega = self.optimize_omega(cov_a, cov_b)
    #     cov = inv(np.multiply(omega, inv(cov_a)) + np.multiply(1 - omega, inv(cov_b)))
    #     mean = np.dot(cov, (np.dot(np.multiply(omega, inv(cov_a)), mean_a) + np.dot(np.multiply(1 - omega, inv(cov_b)), mean_b)))
    #     return mean, cov
    #
    # def optimize_omega(self, cov_a, cov_b):
    #     def optimize_fn(omega):
    #         return self.performance_criterion(inv(np.multiply(omega, inv(cov_a)) + np.multiply(1 - omega, inv(cov_b))))
    #     return fminbound(optimize_fn, 0, 1)
    #     #return 0.5
    #

        # for i in range(len(omegas)):
        #     (np.dot(np.multiply(omega, inv(cov_a)), mean_a) + np.dot(np.multiply(1 - omega, inv(cov_b)), mean_b))
