import os
import pickle
import statistics
import numpy as np
import matplotlib.pyplot as plt

def plot_me( a, b, num_states, a_stdev, b_stdev, a_title, b_title, color_ ):
    if a is not None:
        fig, (ax1, ax2) = plt.subplots(2)  # (1,2)
    else:
        fig, ax1 = plt.subplots(1)
    # plot upper and lower bounds
    mc_runs = len(b)
    r_1 = 1 / 2 / mc_runs / num_states * (1.96 + np.sqrt(2 * num_states * mc_runs - 1))**2
    r_2 = 1 / 2 / mc_runs / num_states * (-1.96 + np.sqrt(2 * num_states * mc_runs - 1))**2
    if a is not None:
        ax1.axhline(r_1, color='orange', linestyle='dashed')
        ax2.axhline(r_1, color='orange', linestyle='dashed')
        ax1.axhline(r_2, color='orange', linestyle='dashed')
        ax2.axhline(r_2, color='orange', linestyle='dashed')
        ax1.plot(a, color=color_)
        ax2.plot(b, color=color_)
        ax1.set_title(a_title)
        ax2.set_title(b_title)
        ax1.set_ylabel('$\epsilon$')
        ax2.set_ylabel('$\epsilon$')
        ax2.set_xlabel('Time Steps')
    else:
        ax1.axhline(r_1, color='orange', linestyle='dashed')
        ax1.axhline(r_2, color='orange', linestyle='dashed')
        ax1.plot(b, color=color_)
        ax1.set_title(b_title)
        ax1.set_ylabel('$\epsilon$')
        ax1.set_xlabel('Time Steps')
    plt.show()

def nees_main():
    dir = '/Users/tannernorton/Documents/byu/masters/thesis/repos/wind_estimation/NEES/'

    degrees_of_freedom = 400
    dhif_freedom = 7
    dhif = True

    c_g, c_s, a_g, a_s, a_d = [], [], [], [], []

    for file in os.listdir(dir):
        if file.endswith('.py'):
            print(file)
            full_path = dir + file
            pick_dict = pickle.load(open(full_path, 'rb'))
            c_g.append( pick_dict['central_gpr_nees'] )
            c_s.append( pick_dict['central_semi_gpr_nees'] )
            a_g.append(pick_dict['agent_gpr_nees'])
            a_s.append(pick_dict['agent_semi_gpr_nees'])
            if dhif:
                a_d.append(pick_dict['agent_dhif_nees'])
    cg_stack = np.stack(c_g)
    cs_stack = np.stack(c_s)
    ag_stack = np.stack(a_g)
    as_stack = np.stack(a_s)
    if dhif:
        ad_stack = np.stack(a_d)

    cg_stdev = np.std(cg_stack)
    ag_stdev = np.std(ag_stack)

    cg_mean = np.mean(cg_stack, axis=0) / degrees_of_freedom
    cs_mean = np.mean(cs_stack, axis=0) / degrees_of_freedom
    ag_mean = np.mean(ag_stack, axis=0) / degrees_of_freedom
    as_mean = np.mean(as_stack, axis=0) / dhif_freedom
    if dhif:
        ad_mean = np.mean(ad_stack, axis=0) / degrees_of_freedom

    plot_me( cg_mean, ag_mean, degrees_of_freedom, cg_stdev, ag_stdev, "Average Central GPR NEES", "Average Agent GPR NEES", 'blue' )
    plot_me( cs_mean, as_mean, degrees_of_freedom, None, None, "Average Central Semi-GPR NEES", "Average Agent Semi-GPR NEES", 'green' )
    if dhif:
        plot_me( None, ad_mean, dhif_freedom, None, None, None, "Average Agent DHIF NEES", 'red' )



if __name__ == '__main__':
    nees_main()