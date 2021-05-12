import os
import pickle
import numpy as np
import matplotlib.pyplot as plt

def plot_me( a, b, a_title, b_title ):
    fig, (ax1, ax2) = plt.subplots(2)  # (1,2)
    ax1.plot(a, color='orange')
    ax2.plot(b, color='orange')
    ax1.set_title(a_title)
    ax2.set_title(b_title)
    plt.show()

def nees_main():
    dir = '/Users/tannernorton/Documents/byu/masters/thesis/repos/wind_estimation/NEES/'

    c_g, c_s, a_g, a_s = [], [], [], []

    for file in os.listdir(dir):
        if file.endswith('.py'):
            print(file)
            full_path = dir + file
            pick_dict = pickle.load(open(full_path, 'rb'))
            c_g.append( pick_dict['central_gpr_nees'] )
            c_s.append( pick_dict['central_semi_gpr_nees'] )
            a_g.append(pick_dict['agent_gpr_nees'])
            a_s.append(pick_dict['agent_semi_gpr_nees'])
    cg_stack = np.stack(c_g)
    cs_stack = np.stack(c_s)
    ag_stack = np.stack(a_g)
    as_stack = np.stack(a_s)

    cg_mean = np.mean(cg_stack, axis=0)
    cs_mean = np.mean(cs_stack, axis=0)
    ag_mean = np.mean(ag_stack, axis=0)
    as_mean = np.mean(as_stack, axis=0)

    plot_me( cg_mean, ag_mean, "Average Central GPR NEES", "Average Agent GPR NEES" )
    plot_me( cs_mean, as_mean, "Average Central Semi-GPR NEES", "Average Agent Semi-GPR NEES" )



if __name__ == '__main__':
    nees_main()