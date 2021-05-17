import numpy as np
from ode import get_beta

def get_spaced_X_Y(p):
    bound = p['boundary']
    alen = bound.real
    alen_linspace = np.linspace(0, alen, p['n_2'])
    [X, Y] = np.meshgrid(alen_linspace, alen_linspace)
    return X, Y

def coefficient_comparison():
    p = {}
    p['a_r'] = np.asarray( [0.1122, 0.2409, 0.0000, 0.1708, 0.0090, 0.2575, 0.0000] )
    p['a_i'] = np.asarray( [0.0000, 0.0847, 0.1289, 0.2638, 0.0000, 0.1265, 0.2109] )


    p['boundary'] = (50 + 1j*50)
    p['n_2'] = 20
    [X, Y] = get_spaced_X_Y(p)

    beta_0 = get_beta(X + Y * 1j, p['boundary'], p).reshape(X.shape)

    # p['a_r'] = np.asarray( [0.1122, 0.2409, 0.0000, 0.1708, 0.0090, 0.2575, 0.0000] )
    # p['a_i'] = np.asarray( [0.0000, 0.0847, 0.1289, 0.2638, 0.0000, 0.1265, 0.2109] )

    # [0.112  0.2413 0.     0.1711 0.     0.     0.0847 0.129  0.2638 0.]

    p['a_r'] = np.asarray( [0.112,  0.2413, 0.,     0.1711, 0.] )
    p['a_i'] = np.asarray( [0.,     0.0847, 0.129,  0.2638, 0.] )

    beta_rec = get_beta(X + Y * 1j, p['boundary'], p).reshape(X.shape)

    diff = beta_0 - beta_rec

    print(np.sum(np.abs(beta_0 - beta_rec)))

    summed = np.sum(np.sqrt(diff.real ** 2 + diff.imag ** 2))
    err = summed / (beta_0.shape[0] * beta_0.shape[1])

    print(err)


if __name__ == '__main__':
    coefficient_comparison()