import sys
import time
# import cvxpy as cy
import numpy as np
from filters.filters import get_psi_vector

def agent_dhif(agent, p):
    # if k == 1 then initialize state vector x and covariance matrix P
    nb = p['nb']
    R_i = p['R_i']
    if p['counter_'] == 0:
        agent.local_x_hat2_r = np.zeros((nb,))
        agent.local_x_hat2_i = np.zeros((nb,))
    # computes Xi and xi from prior state cov matrix and prior state vector
    Xi_r = agent.local_Y_r          # algorithm line 3 says to compute inverse prior P
    Xi_i = agent.local_Y_i
    xi_r = np.matmul(Xi_r, agent.local_x_hat2_r)
    xi_i = np.matmul(Xi_i, agent.local_x_hat2_i)
    # takes local measurement z (already done at this point)
    # compute S and y # I think this is the equivalent to the S and y
    psi = get_psi_vector(nb, agent.r, p['boundary'])
    y_imag = psi.transpose() * agent.z.imag / R_i.imag  # y_imag shape is 5 x 1
    S_imag = (psi.reshape((psi.shape[0], 1)) * psi) / R_i.imag  # C_imag shape is 5 x 5
    y_real = psi.transpose() * agent.z.real / R_i.real  # y_real shape is 5 x 1
    S_real = (psi.reshape((psi.shape[0], 1)) * psi) / R_i.real  # C_real shape is 5 x 5
    # H_j = np.eye(p['nb'])
    # y_imag = np.matmul( np.matmul( H_j.transpose(), Xi_i ), (psi.transpose() * agent.get_z().imag) )
    # y_real = np.matmul( np.matmul( H_j.transpose(), Xi_r ), (psi.transpose() * agent.get_z().real) )
    # S_imag = np.matmul( np.matmul( H_j.transpose(), Xi_i ), H_j )
    # S_real = np.matmul( np.matmul( H_j.transpose(), Xi_r ), H_j )

    added_P_r = S_real + Xi_r
    added_P_i = S_imag + Xi_i
    if np.linalg.det(added_P_r) == 0.0 or np.linalg.det(added_P_r) == 0.0:
        added_P_r = 1e-9 + added_P_r
        added_P_i = 1e-9 + added_P_i

    P_r = np.linalg.inv(added_P_r) # covariance matrix
    P_i = np.linalg.inv(added_P_i) # covariance matrix

    agent.set_my_local_dhif(Xi_r, Xi_i, xi_r, xi_i, S_real, S_imag, y_real, y_imag)
    agent.local_Y_r = S_real + Xi_r # information matrix
    agent.local_Y_i = S_imag + Xi_i # information matrix
    agent.local_x_hat2_r = np.matmul(P_r, (y_real + xi_r))
    agent.local_x_hat2_i = np.matmul(P_i, (y_imag + xi_i))
    return agent

def dhif_compute_received_messages(agent):
    if len(agent.rec_Xi_r) == 0:
        agent.global_x_hat2_r = agent.local_x_hat2_r
        agent.global_x_hat2_i = agent.local_x_hat2_i
        agent.global_Y_r = agent.local_Y_r
        agent.global_Y_i = agent.local_Y_i
        return agent
    verb = False
    maxiters = 7000
    r_weights = sdp_weights(agent.rec_Xi_r, verb=verb, maxiters=maxiters)
    i_weights = sdp_weights(agent.rec_Xi_i, verb=verb, maxiters=maxiters)
    # if the weights are None, it seems to be a problem with the solver
    # hitting max iters when trying to get solution, so bump that up
    if r_weights is None or i_weights is None:
        verb = False
        maxiters = 20000
        r_weights = sdp_weights(agent.rec_Xi_r, verb=verb, maxiters=maxiters)
        i_weights = sdp_weights(agent.rec_Xi_i, verb=verb, maxiters=maxiters)


    sum_Xi_r, sum_Xi_i, sum_xi_r, sum_xi_i = [], [], [], []
    for j in range(len(agent.rec_Xi_r)):
        sum_Xi_r.append(r_weights[j] * agent.rec_Xi_r[j])
        sum_Xi_i.append(i_weights[j] * agent.rec_Xi_i[j])
        sum_xi_r.append(r_weights[j] * agent.rec_xi_r[j])
        sum_xi_i.append(i_weights[j] * agent.rec_xi_i[j])

    summed_Xi_r = np.sum(np.asarray(sum_Xi_r), axis=0)
    summed_Xi_i = np.sum(np.asarray(sum_Xi_i), axis=0)
    summed_xi_r = np.sum(np.asarray(sum_xi_r), axis=0)
    summed_xi_i = np.sum(np.asarray(sum_xi_i), axis=0)
    summed_S_r = np.sum(np.asarray(agent.rec_S_r), axis=0)
    summed_S_i = np.sum(np.asarray(agent.rec_S_i), axis=0)
    summed_y_r = np.sum(np.asarray(agent.rec_y_r), axis=0)
    summed_y_i = np.sum(np.asarray(agent.rec_y_i), axis=0)
    # update agent parametric model

    added_P_r = summed_S_r + summed_Xi_r
    added_P_i = summed_S_i + summed_Xi_i
    if np.linalg.det(added_P_r) == 0.0 or np.linalg.det(added_P_r) == 0.0:
        added_P_r = 1e-9 + added_P_r
        added_P_i = 1e-9 + added_P_i

    P_r = np.linalg.inv(added_P_r)
    P_i = np.linalg.inv(added_P_i)

    agent.global_Y_r = summed_S_r + summed_Xi_r
    agent.global_Y_i = summed_S_i + summed_Xi_i
    agent.global_x_hat2_r = np.matmul(P_r, (summed_y_r + summed_xi_r))
    agent.global_x_hat2_i = np.matmul(P_i, (summed_y_i + summed_xi_i))
    return agent

def dhif_main( agents, r, z, p ):
    if p['pass_dhif_later']:
        for jk, agent in enumerate(agents):
            # agent.set_position(r[jk])
            # agent.set_z(z[jk])
            agent.r = r[jk]
            agent.z = z[jk]
            if p['run_dec_param']:
                agents[jk] = agent_dhif(agent, p)
        return agents
    else:
        for agent in agents:
            agent.reset_dhif()
        lst_Xi_r, lst_Xi_i, lst_xi_r, lst_xi_i = [], [], [], []
        lst_S_r, lst_S_i, lst_y_r, lst_y_i = [], [], [], []
        # DHIF Algorithm from Wang Ren Paper
        # Performed by each agent individually at time k
        nb = p['nb']
        R_i = p['R_i']
        for jk, agent in enumerate(agents):
            agent.r = r[jk]
            agent.z = z[jk]
            # if k == 1 then initialize state vector x and covariance matrix P
            if p['counter_'] == 0:
                agent.global_x_hat2_r = np.zeros((nb,))
                agent.global_x_hat2_i = np.zeros((nb,))
            # computes Xi and xi from prior state cov matrix and prior state vector
            # Xi_r = agent.get_y_r()    # algorithm line 3 says to compute inverse prior P
            # Xi_i = agent.get_y_i()
            Xi_r = agent.global_Y_r  # algorithm line 3 says to compute inverse prior P
            Xi_i = agent.global_Y_i
            xi_r = np.matmul(Xi_r, agent.global_x_hat2_r)
            xi_i = np.matmul(Xi_i, agent.global_x_hat2_i)
            # takes local measurement z (already done at this point)
            # compute S and y # I think this is the equivalent to the S and y
            psi = get_psi_vector(nb, agent.r, p['boundary'])
            y_imag = psi.transpose() * agent.z.imag / R_i.imag                            # y_imag shape is 5 x 1
            S_imag = (psi.reshape((psi.shape[0], 1)) * psi) / R_i.imag                          # C_imag shape is 5 x 5
            y_real = psi.transpose() * agent.z.real / R_i.real                            # y_real shape is 5 x 1
            S_real = (psi.reshape((psi.shape[0], 1)) * psi) / R_i.real                          # C_real shape is 5 x 5
            # H_j = np.eye(p['nb'])
            # y_imag = np.matmul( np.matmul( H_j.transpose(), Xi_i ), (psi.transpose() * agent.get_z().imag) )
            # y_real = np.matmul( np.matmul( H_j.transpose(), Xi_r ), (psi.transpose() * agent.get_z().real) )
            # S_imag = np.matmul( np.matmul( H_j.transpose(), Xi_i ), H_j )
            # S_real = np.matmul( np.matmul( H_j.transpose(), Xi_r ), H_j )

            lst_Xi_r.append(Xi_r)
            lst_Xi_i.append(Xi_i)
            lst_xi_r.append(xi_r)
            lst_xi_i.append(xi_i)
            lst_S_r.append(S_real)
            lst_S_i.append(S_imag)
            lst_y_r.append(y_real)
            lst_y_i.append(y_imag)

            # send to all other agents
            for lm in range(len(agents)):
                agents[lm].rec_S_r.append(S_real)
                agents[lm].rec_S_i.append(S_imag)
                agents[lm].rec_y_i.append(y_imag)
                agents[lm].rec_y_r.append(y_real)
                agents[lm].rec_Xi_r.append(Xi_r)
                agents[lm].rec_Xi_i.append(Xi_i)
                agents[lm].rec_xi_r.append(xi_r)
                agents[lm].rec_xi_i.append(xi_i)

        # Send and Receive messages
        for i in range(len(agents)):
            agents[i] = dhif_compute_received_messages(agents[i])

        return agents


def sdp_weights( info_matrix_lst, verb=False, maxiters=7000 ): # FIXME: Fix the problem where the weights get returned as None...idk why
    rows = info_matrix_lst[0].shape[0]
    eye_x = np.eye(rows)
    ones = np.ones(rows)
    u_vec = cy.Variable(rows)
    w_vec = cy.Variable(len(info_matrix_lst))
    small_w = np.asarray( [ 0.001 for _ in range(len(info_matrix_lst)) ] )

    expression_lst = [ cy.multiply(w_vec[i], info_matrix_lst[i]) for i in range(len(info_matrix_lst)) ]
    summed_expressions = sum(expression_lst)

    built_matrices = []
    for i in range(rows):
        e = eye_x[i].reshape((1,rows))
        e_t = e.transpose()
        u = cy.reshape(u_vec[i], (1,1))
        add_row = cy.vstack([summed_expressions, e])
        create_col = cy.vstack([e_t, u])
        built = cy.hstack([add_row, create_col])
        built_matrices.append(built)

    objective = cy.Minimize( u_vec.T @ ones )

    constraints = [cy.sum(w_vec) == 1]                 # all distinct weights must sum to 1
    for ii in range(len(info_matrix_lst)):
        constraints.append(small_w[ii] <= w_vec[ii])  # each weight must be greater than 0
        constraints.append(w_vec[ii] <= 1)

    constraints += [ (mat) >> 0 for mat in built_matrices ]


    prob = cy.Problem(objective, constraints)
    result = prob.solve(verbose=verb, max_iters=maxiters)
    w_value = w_vec.value
    # print("W values: %s" % str(w_value))
    if w_value is None:
        print("W VALUE IS NONE (*)(*)(*)(*)(*)(*)(*)(*)(*)(*)(*)(*)(*)(*)(*)(*)(*)")
    return w_value


def determine_weights( info_matrix_lst ):
    # w = cy.Variable( info_matrix_xi_lower.shape, PSD=True )
    rows = info_matrix_lst[0].shape[0]
    cols = info_matrix_lst[0].shape[1]
    eye_x = np.eye(rows)
    # info_matrix = np.concatenate(info_matrix_lst, axis=0) # Turns this into a matrix of shape (len(info_matrix_list)*5, 5) (10,5) for two agents
    # objective = cy.Minimize(cy.trace(cy.cumsum(cy.reshape(cy.multiply(w_matrix, info_matrix), (int(info_matrix.shape[0] / rows), rows, cols)), axis=0)))
    # info_matrix.reshape( ( int(info_matrix.shape[0]/rows), rows, cols) ) # cumsum(X, axis=0) # reshape(X, (m,n,o))
    # w_matrix = cy.Variable(info_matrix.shape) # creates vector variable with shape ( len(info_matrix_lst), )
    # constraints = [cy.sum(w_matrix[0::rows][:, 0]) == 1]
    w_vec = cy.Variable( len(info_matrix_lst) )
    expression_lst = [ cy.multiply(w_vec[i], info_matrix_lst[i]) for i in range(len(info_matrix_lst)) ]
    summed_expressions = sum(expression_lst)
    # inverted = cy.matrix_frac(eye_x, summed_expressions)

    # objective = cy.Minimize(cy.matrix_frac(eye_x, summed_expressions))
    objective = cy.Minimize( cy.trace( summed_expressions ) )
    # objective = cy.Minimize(cy.trace( cy.multiply(w_matrix, info_matrix) ))
    constraints = [cy.sum(w_vec) == 1]                 # all distinct weights must sum to 1
    for w in w_vec:
        constraints.append(w >= 0)  # each weight must be greater than 0
    # for row in w_matrix:
    #     for w in row:
    #         constraints.append(w > 0)                                   # each weight must be greater than 0

    prob = cy.Problem(objective, constraints)
    result = prob.solve(solver=cy.SCS, verbose=True) #, verbose=True) # SCS with bottom does exact same as central, ECOS with top does exact same as central
    w_value = w_vec.value
    print("W value: %s" % str(w_value))
    return w_vec.value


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


# def cvxpy_example():
#     # Generate a random SDP.
#     n = 3
#     p = 3
#     np.random.seed(1)
#     C = np.random.randn(n, n)
#     A = []
#     b = []
#     for i in range(p):
#         A.append(np.random.randn(n, n))
#         b.append(np.random.randn())
#
#     # Define and solve the CVXPY problem.
#     # Create a symmetric matrix variable.
#     X = cy.Variable((n, n), symmetric=True)
#     # The operator >> denotes matrix inequality.
#     constraints = [X >> 0]
#     constraints += [
#         cy.trace(A[i] @ X) == b[i] for i in range(p)
#     ]
#     prob = cy.Problem(cy.Minimize(cy.trace(C @ X)),
#                       constraints)
#     prob.solve()
#
#     # Print result.
#     print("The optimal value is", prob.value)
#     print("A solution X is")
#     print(X.value)

    # def dhif_main(agents, r, z, p):
    #     print("\nTop of DHIF Main")
    #     for agent in agents:
    #         agent.reset_dhif()
    #
    #     lst_Xi_r, lst_Xi_i, lst_xi_r, lst_xi_i = [], [], [], []
    #     lst_S_r, lst_S_i, lst_y_r, lst_y_i = [], [], [], []
    #
    #     # DHIF Algorithm from Wang Ren Paper
    #     # Performed by each agent individually at time k
    #     for jk, agent in enumerate(agents):
    #         agent.set_position(r[jk])
    #         agent.set_z(z[jk])
    #         # if k == 1 then initialize state vector x and covariance matrix P
    #         if p['counter_'] == 0:
    #             agent.set_x_hat2_r(np.zeros((p['nb'],)))
    #             agent.set_x_hat2_i(np.zeros((p['nb'],)))
    #         # computes Xi and xi from prior state cov matrix and prior state vector
    #         Xi_r = agent.get_y_r()  # algorithm line 3 says to compute inverse prior P
    #         Xi_i = agent.get_y_i()
    #         xi_r = np.matmul(Xi_r, agent.get_x_hat2_r())
    #         xi_i = np.matmul(Xi_i, agent.get_x_hat2_i())
    #         # takes local measurement z (already done at this point)
    #         # compute S and y # I think this is the equivalent to the S and y
    #         psi = get_psi_vector(p['nb'], agent.get_position(), p['boundary'])
    #         y_imag = psi.transpose() * agent.get_z().imag / p['R_i'].imag  # y_imag shape is 5 x 1
    #         S_imag = (psi.reshape((psi.shape[0], 1)) * psi) / p['R_i'].imag  # C_imag shape is 5 x 5
    #         y_real = psi.transpose() * agent.get_z().real / p['R_i'].real  # y_real shape is 5 x 1
    #         S_real = (psi.reshape((psi.shape[0], 1)) * psi) / p['R_i'].real  # C_real shape is 5 x 5
    #         # H_j = np.eye(p['nb'])
    #         # y_imag = np.matmul( np.matmul( H_j.transpose(), Xi_i ), (psi.transpose() * agent.get_z().imag) )
    #         # y_real = np.matmul( np.matmul( H_j.transpose(), Xi_r ), (psi.transpose() * agent.get_z().real) )
    #         # S_imag = np.matmul( np.matmul( H_j.transpose(), Xi_i ), H_j )
    #         # S_real = np.matmul( np.matmul( H_j.transpose(), Xi_r ), H_j )
    #
    #         lst_Xi_r.append(Xi_r)
    #         lst_Xi_i.append(Xi_i)
    #         lst_xi_r.append(xi_r)
    #         lst_xi_i.append(xi_i)
    #         lst_S_r.append(S_real)
    #         lst_S_i.append(S_imag)
    #         lst_y_r.append(y_real)
    #         lst_y_i.append(y_imag)
    #
    #         # send to all other agents
    #         for lm in range(len(agents)):
    #             agents[lm].rec_S_r.append(S_real)
    #             agents[lm].rec_S_i.append(S_imag)
    #             agents[lm].rec_y_i.append(y_imag)
    #             agents[lm].rec_y_r.append(y_real)
    #             agents[lm].rec_Xi_r.append(Xi_r)
    #             agents[lm].rec_Xi_i.append(Xi_i)
    #             agents[lm].rec_xi_r.append(xi_r)
    #             agents[lm].rec_xi_i.append(xi_i)
    #
    #     # Send and Receive messages
    #     for i in range(len(agents)):
    #         agent = agents[i]
    #         r_weights = sdp_weights(agent.rec_Xi_r)
    #         i_weights = sdp_weights(agent.rec_Xi_i)
    #
    #         sum_Xi_r, sum_Xi_i, sum_xi_r, sum_xi_i = [], [], [], []
    #         for j in range(len(agent.rec_Xi_r)):
    #             sum_Xi_r.append(r_weights[j] * agent.rec_Xi_r[j])
    #             sum_Xi_i.append(i_weights[j] * agent.rec_Xi_i[j])
    #             sum_xi_r.append(r_weights[j] * agent.rec_xi_r[j])
    #             sum_xi_i.append(i_weights[j] * agent.rec_xi_i[j])
    #         summed_Xi_r = np.sum(np.asarray(sum_Xi_r), axis=0)
    #         summed_Xi_i = np.sum(np.asarray(sum_Xi_i), axis=0)
    #         summed_xi_r = np.sum(np.asarray(sum_xi_r), axis=0)
    #         summed_xi_i = np.sum(np.asarray(sum_xi_i), axis=0)
    #         summed_S_r = np.sum(np.asarray(agent.rec_S_r), axis=0)
    #         summed_S_i = np.sum(np.asarray(agent.rec_S_i), axis=0)
    #         summed_y_r = np.sum(np.asarray(agent.rec_y_r), axis=0)
    #         summed_y_i = np.sum(np.asarray(agent.rec_y_i), axis=0)
    #         # update agent parametric model
    #
    #         added_P_r = summed_S_r + summed_Xi_r
    #         added_P_i = summed_S_i + summed_Xi_i
    #         if np.linalg.det(added_P_r) == 0.0 or np.linalg.det(added_P_r) == 0.0:
    #             added_P_r = 1e-9 + added_P_r
    #             added_P_i = 1e-9 + added_P_i
    #
    #         P_r = np.linalg.inv(added_P_r)
    #         P_i = np.linalg.inv(added_P_i)
    #
    #         agent.set_y_r(summed_S_r + summed_Xi_r)
    #         agent.set_y_i(summed_S_i + summed_Xi_i)
    #         agent.set_x_hat2_r(np.matmul(P_r, (summed_y_r + summed_xi_r)))
    #         agent.set_x_hat2_i(np.matmul(P_i, (summed_y_i + summed_xi_i)))
    #
    #     return agents
