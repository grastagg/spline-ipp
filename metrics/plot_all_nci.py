import os
import pickle
import statistics
import numpy as np
from ode import get_beta
import matplotlib.pyplot as plt
from utils import get_spaced_X_Y
from metrics.NCI import calc_non_cred_index

def plot_me( a, b, a_title, b_title, color_ ):
    fig, (ax1, ax2) = plt.subplots(2)  # (1,2)
    # plot upper and lower bounds
    mc_runs = len(b)
    r_1 = 3 / np.sqrt(mc_runs)
    r_2 = -3 / np.sqrt(mc_runs)

    ax1.axhline(r_1, color='orange', linestyle='dashed')
    ax2.axhline(r_1, color='orange', linestyle='dashed')
    ax1.axhline(r_2, color='orange', linestyle='dashed')
    ax2.axhline(r_2, color='orange', linestyle='dashed')
    ax1.plot(a, color=color_)
    ax2.plot(b, color=color_)
    ax1.set_title(a_title)
    ax2.set_title(b_title)
    ax1.set_ylabel('NCI')
    ax2.set_ylabel('NCI')
    ax2.set_xlabel('Time Steps')

    plt.show()

def get_true_beta(p):
    bound = p['boundary']
    [X, Y] = get_spaced_X_Y(p)
    beta = get_beta(X + Y * 1j, bound, p).reshape(X.shape)  # get true wind-field values for Test Set X_*
    return beta

def nees_main():
    dir = '/Users/tannernorton/Documents/byu/masters/thesis/repos/wind_estimation/NCI/'
    p = {}
    p['boundary'] = (50 + 1j*50)
    p['n_2'] = 20


    c_g_r, c_g_i, c_g_c, c_s_r, c_s_i, c_s_c, c_p_r, c_p_i, c_p_c = [], [], [], [], [], [], [], [], []
    a_g_r, a_g_i, a_g_c, a_s_r, a_s_i, a_s_c, a_p_r, a_p_i, a_p_c = [], [], [], [], [], [], [], [], []
    b_g_r, b_g_i, b_g_c, b_s_r, b_s_i, b_s_c, b_p_r, b_p_i, b_p_c = [], [], [], [], [], [], [], [], []


    for file in os.listdir(dir):
        if file.endswith('.py'):
            print(file)
            full_path = dir + file
            pick_dict = pickle.load(open(full_path, 'rb'))
            p['a_r'] = pick_dict["a_r"].reshape(pick_dict['a_r'].shape[0],1)
            p['a_i'] = pick_dict["a_i"].reshape(pick_dict['a_i'].shape[0],1)
            c_g_r.append(pick_dict['central_gpr_r'])
            c_g_i.append(pick_dict['central_gpr_i'])
            c_g_c.append(pick_dict['central_gpr_cov'])
            c_s_r.append(pick_dict['central_semi_r'])
            c_s_i.append(pick_dict['central_semi_i'])
            c_s_c.append(pick_dict['central_semi_cov'])
            c_p_r.append(pick_dict['central_coeff_r'])
            c_p_i.append(pick_dict['central_coeff_i'])
            c_p_c.append(pick_dict['central_coeff_P'])

            a_g_r.append(pick_dict['agent_0_gpr_r'])
            a_g_i.append(pick_dict['agent_0_gpr_i'])
            a_g_c.append(pick_dict['agent_0_gpr_cov'])
            a_s_r.append(pick_dict['agent_0_semi_r'])
            a_s_i.append(pick_dict['agent_0_semi_i'])
            a_s_c.append(pick_dict['agent_0_semi_cov'])
            a_p_r.append(pick_dict['agent_0_coeff_r'])
            a_p_i.append(pick_dict['agent_0_coeff_i'])
            a_p_c.append(pick_dict['agent_0_coeff_cov'])

            b_g_r.append(pick_dict['agent_1_gpr_r'])
            b_g_i.append(pick_dict['agent_1_gpr_i'])
            b_g_c.append(pick_dict['agent_1_gpr_cov'])
            b_s_r.append(pick_dict['agent_1_semi_r'])
            b_s_i.append(pick_dict['agent_1_semi_i'])
            b_s_c.append(pick_dict['agent_1_semi_cov'])
            b_p_r.append(pick_dict['agent_1_coeff_r'])
            b_p_i.append(pick_dict['agent_1_coeff_i'])
            b_p_c.append(pick_dict['agent_1_coeff_cov'])

    beta = get_true_beta(p).reshape(c_g_r[0].shape[-1], 1) #  should be num_vars x 1

    trios = [ (c_g_r, c_g_i, c_g_c, beta.real, beta.imag), (c_s_r, c_s_i, c_s_c, beta.real, beta.imag),
              (c_p_r, c_p_i, c_p_c, p['a_r'], p['a_i']), (a_g_r, a_g_i, a_g_c, beta.real, beta.imag),
              (a_s_r, a_s_i, a_s_c, beta.real, beta.imag), (a_p_r, a_p_i, a_p_c, p['a_r'], p['a_i']),
              (b_g_r, b_g_i, b_g_c, beta.real, beta.imag), (b_s_r, b_s_i, b_s_c, beta.real, beta.imag),
              (b_p_r, b_p_i, b_p_c, p['a_r'], p['a_i'])]

    for jk, trio in enumerate(trios):
        real_est = trio[0]
        imag_est = trio[1]
        cov = trio[2]
        real_true = trio[3]
        imag_true = trio[4]

        nci_cgr_2, nci_cgi_2 = [], []
        nci_cgr_3, nci_cgi_3 = [], []

        for i in range(real_est[0].shape[0]):  # loops the number of samples we took for each of our MC runs
            r_s, i_s, covs = [], [], []
            for j in range(len(real_est)):  # loops over the number of MC runs we did
                r_s.append(real_est[j][i])
                i_s.append(imag_est[j][i])
                covs.append(cov[j][i])
            r_stack = np.stack(r_s).transpose()  # should have final shape of 400xMC_runs
            i_stack = np.stack(i_s).transpose()
            c_stack = np.stack(covs).transpose()  # 400x400xMC_runs
            nci_cgr_2.append( calc_non_cred_index(real_true, r_stack, c_stack, 2) )
            nci_cgi_2.append( calc_non_cred_index(imag_true, i_stack, c_stack, 2) )
            nci_cgr_3.append( calc_non_cred_index(real_true, r_stack, c_stack, 3) )
            nci_cgi_3.append( calc_non_cred_index(imag_true, i_stack, c_stack, 3) )

        if jk == 0:
            first = "Central GPR Reals, NCI 2"
            second = "Central GPR Imags, NCI 2"
        elif jk == 1:
            first = "Central Semi Reals, NCI 2"
            second = "Central Semi Imags, NCI 2"
        elif jk == 2:
            first = "Central Param Reals, NCI 2"
            second = "Central Param Imags, NCI 2"
        elif jk == 3:
            first = "Agent 0 GPR Reals, NCI 2"
            second = "Agent 0 GPR Imags, NCI 2"
        elif jk == 4:
            first = "Agent 0 Semi Reals, NCI 2"
            second = "Agent 0 Semi Imags, NCI 2"
        elif jk == 5:
            first = "Agent 0 Param Reals, NCI 2"
            second = "Agent 0 Param Imags, NCI 2"
        elif jk == 6:
            first = "Agent 1 GPR Reals, NCI 2"
            second = "Agent 1 GPR Imags, NCI 2"
        elif jk == 7:
            first = "Agent 1 Semi Reals, NCI 2"
            second = "Agent 1 Semi Imags, NCI 2"
        elif jk == 8:
            first = "Agent 1 Param Reals, NCI 2"
            second = "Agent 1 Param Imags, NCI 2"
        else:
            first = "error"
            second = "error"

        plot_me(nci_cgr_2, nci_cgi_2, first, second, 'blue')



if __name__ == '__main__':
    nees_main()