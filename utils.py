import sys
import argparse



def get_params():
    '''
    Takes in user input regarding what parameters need to be set for this specific run
    :return: Returns a dictionary of the current params
    '''
    # PARSE ARGUMENTS
    parser = argparse.ArgumentParser()

    # INTS
    parser.add_argument('--batch_size', type=int, help='batch size', default=512)

    # FLOATS
    parser.add_argument('--starting_lr', type=float, help='set starting learning rate', default=0.001)

    # LISTS
    parser.add_argument('--imbalance_list', nargs='*', help='List', required=False, default=[1, .001])

    # STRINGS
    parser.add_argument('--dset', '-d', type=str, help='dataset', default='CIFAR10')

    # BOOLS
    parser.add_argument("--mask_one_negative", help="Help",
                        default=False, type=lambda x: (str(x).lower() in ['true', '1', 'yes']))

    args = parser.parse_args()

    # Create Dictionary
    p = {}
    for arg in vars(args):
        p[arg] = getattr(args, arg)

    return p


def pretty_print_params(params):
    print("\nPARAMS:")
    print("{:<50} {:<25}".format('Key:', 'Value:'))
    for k, v in params.items():
        print("{:<50} {:<25}".format(k, str(v)))
    print()






