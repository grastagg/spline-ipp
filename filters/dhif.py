import sys
import cvxpy as cy
import numpy as np
from filters.filters import get_psi_vector


def dhif_main( agents, r, z, p ):
    print("\nTop of DHIF Main")




    # get the C matrix which is the information version of the covariance matrix for the measurement...I hope
    C_imag = np.zeros((p['nb'], p['nb']))  # creates a 5 x 5 of zeros
    C_real = np.zeros((p['nb'], p['nb']))  # creates a 5 x 5 of zeros
    y_real = np.zeros((p['nb'],))  # creates a 5 x 1 of zeros
    y_imag = np.zeros((p['nb'],))  # creates a 5 x 1 of zeros
    z = z.flatten()  # flatten z

    '''N is the number of particles traveling in the flow field and that Ri is the variance of the sensors'''
    for iter in range(p['num_part']):
        psi = get_psi_vector(p['nb'], r[iter], p[
            'boundary'])  # returns the basis vectors of the flowfield and we will estimate the coefficients
        y_imag = y_imag + psi.transpose() * z[iter].imag / p['R_i'].imag
        C_imag = C_imag + (psi.reshape((psi.shape[0], 1)) * psi) / p['R_i'].imag

        # psi_r = get_psi_vector( p['nb'], r[iter], p['boundary'] )
        y_real = y_real + psi.transpose() * z[iter].real / p['R_i'].real
        C_real = C_real + (psi.reshape((psi.shape[0], 1)) * psi) / p['R_i'].real


    print("Shape of C_real: %s" % str(C_real.shape))
    print("Value of C_real: %s" % str(C_real))
    w = minimize_trace( C_real )
    print("Optimal values of w: %s" % str(w))


    return agents



def minimize_trace( info_matrix_xi_lower ):
    # print("Top of Minimize Trace")
    # print("info_matrix_sigma_type: %s" % str(type(info_matrix_xi_lower)))
    # print("info_matrix_xi_lower: %s" % str(info_matrix_xi_lower))

    # Creates a 100 by 100 positive semidefinite variable.
    w = cy.Variable( info_matrix_xi_lower.shape, PSD=True )

    objective = cy.Minimize( cy.trace( w @ info_matrix_xi_lower ) ) # the @ symbol means matrix-matrix or vector-matrix multiplication
    # ^^ will need to add in the summing effect of each neighbor's results before the trace and after the w @ info_matrix_xi_lower
    constraints = [cy.sum(w) == 1]
    for i in range(w.shape[0]):
        for j in range(w.shape[1]):
            constraints.append( w[i][j] >= 0 )
    prob = cy.Problem(objective, constraints)

    # The optimal objective value is returned by `prob.solve()`.
    result = prob.solve()
    # The optimal values for w is stored in `w.value`.
    # print("Optimal values for w: %s" % str(w.value))
    # The optimal Lagrange multiplier for a constraint is stored in
    # `constraint.dual_value`.
    # print("Optimal Lagrange Multiplier for a constraint: %s" % str(constraints[0].dual_value))

    # print("Results: %s" % str(result))
    return w.value