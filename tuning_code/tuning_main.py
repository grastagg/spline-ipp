import sys
from termcolor import colored
from main import print_details
import matplotlib.pyplot as plt
from tuning_code.tune_hypers import tune
from utils import get_params, adjust_params
from tuning_code.create_data_runs import collect_data

def visualize_positions(data, p):
    bound = p['boundary']
    t = "Data Simulation Positions"
    for i, d in enumerate(data):  # Loop through each data simulation
        pos = d[0]  # grabs the positions for this run
        x_s = pos.real
        y_s = pos.imag
        plt.xlim(0, bound.real)
        plt.ylim(0, bound.imag)
        label_ = "Run " + str(i)
        plt.plot(x_s, y_s, label=label_, linewidth=1.5)
        plt.plot(x_s[0], y_s[0], color='white', marker='o', markeredgecolor='green', markeredgewidth=1.5,markersize=6)
        plt.plot(x_s[-1], y_s[-1], color='white', marker='o', markeredgecolor='red', markeredgewidth=1.5, markersize=6)

    plt.title(t)
    plt.xlabel('East (m)')
    plt.ylabel('North (m)')
    # plt.legend()
    plt.show()

def tuning_main(p):
    plot_plots = True
    print_details(p)
    print(colored("--- Tuning Process ---\n", 'blue'))

    data = collect_data(p)
    if plot_plots:
        for d in data:
            visualize_positions(d[1], p)
    print(colored("--- Data Successfully Collected ---\n", 'green'))

    print(colored("--- Begin Tuning Hyper-Parameters ---\n", 'green'))
    hypers = tune(data, p)

    # TODO: Add hold out validation training set that we don't tune on to see how well we do for generalization




if __name__ == '__main__':
    p = get_params()            # pulls in parameters used in the actual GPR simulation...used for consistency
    p = adjust_params(p)        # adjust params like in actual GPR simulation
    if p['stdout_to_file']:     # this takes stdout and puts it to a file...note not stderr though
        file_ = p['runs_dir'] + p['run_name'] + "/out.txt"
        sys.stdout = open(file_, 'w')
    tuning_main(p)              # let's get to tuning!