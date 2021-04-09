import sys
from termcolor import colored
from main import print_details
from utils import get_params, adjust_params
from tuning_code.create_data_runs import create_data, load_data

def tuning_main(p):
    print_details(p)
    print(colored("--- Tuning Process ---\n", 'blue'))
    p['create_data_now'] = False
    if p['create_data_now']:    # creates the data in live time right here
        data = create_data(p)
    else:                       # loads data from past runs if they exist, if not then live data is used
        data = load_data(p)




if __name__ == '__main__':
    p = get_params()            # pulls in parameters used in the actual GPR simulation...used for consistency
    p = adjust_params(p)        # adjust params like in actual GPR simulation
    if p['stdout_to_file']:     # this takes stdout and puts it to a file...note not stderr though
        file_ = p['runs_dir'] + p['run_name'] + "/out.txt"
        sys.stdout = open(file_, 'w')
    tuning_main(p)              # let's get to tuning!