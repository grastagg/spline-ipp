import torch
import random
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from itertools import combinations
from matplotlib.lines import Line2D

def find_random_length_scales():
    sig_f = 1
    start, stop, train_num, test_num = 0, 25, 100, 100
    train_X, train_Y = get_data(start, stop, train_num)

    for i in range(train_X.shape[0]):
        train_X[i][0] = train_X[i][0] + np.random.normal(scale=0.05)  # (scale=0.05)
    train_Y = np.sin(train_X)

    test_X, test_Y = get_data(start, stop, test_num)
    # Out of 100000 iteration(s), we found 51754 valid covariance matrices for 2D space
    psd_counter = 0
    iters = 10000
    for i in range(iters):
        if i % 1000 == 0:
            print(f"Iteration: {i}")
        # low, high = 0.00001, 1# 0.0001, 20
        low, high = 0.5, 1.5  # 0.0001, 20
        first_rand = random.uniform(low, high)
        second_rand = random.uniform(low, high)
        third_rand = random.uniform(low, high)
        len_scale_K_ff = first_rand
        len_scale_K_sf = first_rand
        len_scale_K_ss = second_rand

        # len_scale_K_ff, len_scale_K_sf, len_scale_K_ss = 2.338620173077578, 2.338620173077578, 3.3949857315049945
        # len_scale_K_ff, len_scale_K_sf, len_scale_K_ss = 9.33360412193066, 4.253823809787025, 4.253823809787025
        # len_scale_K_ff, len_scale_K_sf, len_scale_K_ss = 9.3, 4.3, 4.3
        # len_scale_K_ff, len_scale_K_sf, len_scale_K_ss = 0.023168023029236665, 0.023168023029236665, 0.004485726285813377 # SE
        # len_scale_K_ff, len_scale_K_sf, len_scale_K_ss = 1.082441531227683, 1.082441531227683, 1.0830626998989277  # SE
        # the larger the length scale here the smaller the significance radius

        K_ff = create_K_matrix(train_X, train_X, sig_f, len_scale_K_ff)
        K_sf = create_K_matrix(train_X, test_X, sig_f, len_scale_K_sf)
        K_fs = K_sf.T
        K_ss = create_K_matrix(test_X, test_X, sig_f, len_scale_K_ss)

        mean = K_sf @ np.linalg.inv(K_ff) @ train_Y
        Ksf_Kff_Kfs = K_sf @ np.linalg.inv(K_ff) @ K_fs
        cov = K_ss - Ksf_Kff_Kfs

        if False:
            plotting_all_data(train_X, train_Y, test_X, test_Y, "Sampled Data", "Ground Truth Data", "Data")
            plot_prediction_comparison(test_X, test_Y, mean)
            visualize_cov(Ksf_Kff_Kfs, "Ksf_Kff_Kfs")
            visualize_cov(K_ss, "K_ss")
            visualize_cov(cov, "Prediction Covariance")

        Ksf_is_psd = check_if_mat_psd(Ksf_Kff_Kfs, 13)
        Kss_is_psd = check_if_mat_psd(K_ss, 13)
        cov_is_psd = check_if_mat_psd(cov, 13)

        Ksf_Kff_Kfs_sym = check_symmetric(Ksf_Kff_Kfs)
        K_ss_sym = check_symmetric(K_ss)
        cov_sym = check_symmetric(cov)
        if Ksf_Kff_Kfs_sym and K_ss_sym and cov_sym:
            pass
        else:
            raise Exception("Major problem, one of the three was not symmetric")

        if cov_is_psd:
            if len_scale_K_ss == len_scale_K_sf and len_scale_K_sf == len_scale_K_ff:  # meaning they are all the same
                pass
            else:
                psd_counter += 1
                print(
                    f"Cov was PSD at iteration: {i} with length scales (in order) {len_scale_K_ff, len_scale_K_sf, len_scale_K_ss}")

    print(f"Out of {iters} iteration(s), we found {psd_counter} valid covariance matrices")

def visualize_cov(cov, title):
    sns.set_style(style='darkgrid', rc={'axes.facecolor': '.9', 'grid.color': '.8'})
    sns.set_palette(palette='deep')
    fig, ax = plt.subplots()
    sns.heatmap(data=cov, cmap='Blues')
    plt.title(title)
    plt.show()

def plot_data(X, Y, label, ax):
    ax.plot(X, Y, label=label)
    return ax
def scatter_data(X, Y, label, color, ax):
    ax.scatter(X, Y, label=label, color=color)
    return ax

def plotting_all_data(train_X, train_Y, test_X, test_Y, lab1, lab2, title):
    fig, ax = plt.subplots()
    ax = plot_data(test_X, test_Y, lab2, ax)
    ax = scatter_data(train_X, train_Y, lab1, 'darkorange', ax)
    plt.title(title)
    plt.legend()
    plt.show()

def plot_prediction_comparison(test_X, test_Y, mean):
    fig, ax = plt.subplots()
    plt.plot(test_X, test_Y, label="Ground Truth", color='darkorange', alpha=0.6)
    ax = plot_data(test_X, mean, "Predicted Values", ax)
    plt.title("Prediction Comparison")
    plt.legend()
    plt.show()

def get_data(start, stop, num):
    X = np.linspace(start, stop, num)
    Y = np.sin(X)
    return X.reshape(-1,1), Y.reshape(-1,1)

def get_2d_data(start, stop, num, train=True):
    X = np.linspace(start, stop, num).reshape(-1, 1)
    Y = np.linspace(start, stop, num).reshape(-1, 1)
    both = np.meshgrid(X, Y)
    X = both[0].flatten().reshape(-1, 1)
    Y = both[1].flatten().reshape(-1, 1)
    if train:
        for i in range(X.shape[0]):
            rando = np.random.normal(scale=0.05)
            X[i][0] = X[i][0] + rando
            Y[i][0] = Y[i][0] + rando
    Zs = []
    for i in range(X.shape[0]):
        Zs.append( np.sin(X[i][0]) + np.sin(Y[i][0])**2 )
    Z = np.array(Zs).reshape(-1, 1)
    return X, Y, Z

def plot_2d_data(X, Y, Z, title):
    fig, ax = plt.subplots()
    plt.scatter(X, Y, c=Z)
    plt.title(title)
    plt.axis('equal')
    plt.show()

def laplace_kernel(diffs, sig_f, len_scale):
    k = sig_f * (np.exp(-len_scale * np.abs(np.sqrt( np.sum(np.asarray([diff**2 for diff in diffs]), axis=0) ))))
    return k
def SE_kernel(diffs, sig_f, len_scale):
    k = sig_f * (np.exp( -(np.abs(np.sqrt( np.sum(np.asarray([diff**2 for diff in diffs]), axis=0) )))/ (2 * len_scale**2)) )
    return k

def create_K_matrix(pos_1, pos_2, sig_f, len_scale):
    pos_1_cols = [ pos_1[:, i] for i in range(pos_1.shape[1])]
    pos_2_cols = [pos_2[:, i] for i in range(pos_2.shape[1])]
    diff_lst = [ pos_1_cols[i][np.newaxis, :] - pos_2_cols[i][:, np.newaxis] for i in range(len(pos_1_cols)) ]
    # vec_K_GPR = laplace_kernel(diff_lst, sig_f, len_scale)
    vec_K_GPR = SE_kernel(diff_lst, sig_f, len_scale)
    return vec_K_GPR

def check_symmetric(a, rtol=1e-05, atol=1e-08):
    return np.allclose(a, a.T, rtol=rtol, atol=atol)

def check_if_mat_psd(mat, places):
    eigs = np.linalg.eigvals(mat).round(places)  # rounding for those eigs that are negatively small
    is_psd = np.all(eigs >= 0)
    # if is_psd:
    #     print(f"Input matrix IS PSD")
    # else:
    #     print(f"Input matrix IS NOT PSD")
    return is_psd

def compare_eigs(Ksf_Kff_Kfs, K_ss):
    ksf_eigs = np.linalg.eigvals(Ksf_Kff_Kfs).round(5)
    kss_eigs = np.linalg.eigvals(K_ss).round(5)
    print(f"Ksf_Kff_Kfs eigvals:")
    for ksf in ksf_eigs:
        print(ksf)
    print(f"K_ss eigvals:")
    for kss in kss_eigs:
        print(kss)

class Model(torch.nn.Module):
    def __init__(self, positions, measurements, test_points, theta, sigma_y, sigma_f):
        super().__init__()
        ''' 
            Positions, measurements all come in as stacked numpy arrays 
            like [ [x1,y1,z1,...], [x2,y2,z2,...] ]
            Theta is np.array with 3 values, to make up the M matrix, [a, c, b] -> [ [a, b], [b, c] ]
        '''
        theta_weights = torch.FloatTensor(theta).reshape(len(theta), 1)

        self.pos = torch.FloatTensor(positions).squeeze()
        self.meas = torch.FloatTensor(measurements)
        self.test_points = torch.FloatTensor(test_points).squeeze()
        self.sigma_y = sigma_y
        self.sigma_f = sigma_f
        self.theta_weights = torch.nn.Parameter(theta_weights, requires_grad=True)
        self.relu = torch.nn.ReLU()

    def nlb(self, theta):
        """
            Compute negative lower bound on log marginal likelihood, equations taken from Titsias 2009
            Input: U is a PyTorch FloatTensor that is stacked as [ [x1,y1,z1,...], [x2,y2,z2,...] ]
        """
        M = torch.zeros((2,2))
        M[0][0] = theta[0]
        # M[0][1] = theta[2]
        # M[1][0] = theta[2]
        M[1][1] = theta[1]

        K_ff = build_kernel(self.pos, self.pos, M, self.sigma_f)
        K_fs = build_kernel(self.pos, self.test_points, M, self.sigma_f)
        K_sf = K_fs.T
        K_ss = build_kernel(self.test_points, self.test_points, M, self.sigma_f)
        Ksf_Kff_Kfs = K_sf @ torch.linalg.inv(K_ff) @ K_fs
        Ksf_Kff_Kfs_trace = torch.trace(Ksf_Kff_Kfs)
        Kss_trace = torch.trace(K_ss)
        psd_trace_loss = self.relu(Ksf_Kff_Kfs_trace - Kss_trace)

        # Ksf_Kff_Kfs_det = torch.linalg.det(Ksf_Kff_Kfs)
        # Kss_det = torch.linalg.det(Ksf_Kff_Kfs)
        # psd_det_loss = self.relu(Ksf_Kff_Kfs_det - Kss_det)

        total_psd_loss = psd_trace_loss # + psd_det_loss

        # print(f"PSD Det Loss: {psd_det_loss}\tKss det: {Kss_det}\tKsf_Kff_kfs_det: {Ksf_Kff_Kfs_det}")
        # print(f"PSD Trace Loss: {psd_trace_loss}\tTrace Diff: {Ksf_Kff_Kfs_trace - Kss_trace}")
        # print(f"Total PSD Loss: {total_psd_loss}")

        pen_wrong_pred = -(0.5) * self.meas.T @ torch.linalg.inv(K_ff) @ self.meas
        pen_mod_comp = -(0.5) * torch.log(torch.trace(K_ff))
        normalization = -0.5 * self.pos.shape[0] * np.log(2 * np.pi)
        nlml = pen_wrong_pred + pen_mod_comp + normalization - total_psd_loss
        # nlml = -total_psd_loss

        return -nlml.squeeze()

    def forward(self):
        theta = self.theta_weights
        output = self.nlb(theta)
        return output

def build_kernel(vec_1, vec_2, M, sig_f):
    ''' Vecs must come in as [[x1, y1], [x2, y2]...] '''
    diffs = (vec_1[None, ...] - vec_2[:, None, :]).reshape((vec_1.shape[0] * vec_2.shape[0]), vec_1.shape[-1])  # shape is n**2 x dim
    prior_l = diffs @ M
    multed = torch.sum(prior_l * diffs, dim=1)
    final = multed.reshape(vec_1.shape[0], vec_2.shape[0])
    return sig_f * torch.exp(-(1 / 2) * (final))
    # maybe = faster_elliptical_kernel(all_diffs, M, sig_f)
    # return maybe

def elliptical_kernel(x1, x2, M, sig_f):
    return sig_f * torch.exp(-(1/2) * (x1 - x2) @ M @ (x1 - x2).T)

def faster_elliptical_kernel(diffs, M, sig_f):
    prior_l = diffs @ M
    multed = torch.sum(prior_l * diffs, dim=1)
    final = multed.reshape(int(np.sqrt(prior_l.shape[0])), int(np.sqrt(prior_l.shape[0])))
    return sig_f * torch.exp(-(1 / 2) * ( final ))

def elliptic_kernel(vec_1, vec_2, sig_f, M):
    diffs = (vec_1[None, ...] - vec_2[:, None, :]).reshape((vec_1.shape[0] * vec_2.shape[0]), vec_1.shape[-1])  # shape is n**2 x dim
    prior_l = diffs @ M
    multed = np.sum(prior_l * diffs, axis=1)
    final = multed.reshape(vec_1.shape[0], vec_2.shape[0])
    return sig_f * np.exp(-(1 / 2) * (final))

def find_optimized_length_scales():
    sig_f = 1
    start, stop, num = 0, 25, 10
    train_X, train_Y, train_Z = get_2d_data(start, stop, num, train=True)
    test_X, test_Y, test_Z = get_2d_data(start, stop, num, train=False)

    # plot_2d_data(train_X, train_Y, train_Z, "Train")
    # plot_2d_data(test_X, test_Y, test_Z, "Test")

    ''' Make positions '''
    pos = []
    for x, y in zip(train_X, train_Y):
        pos.append([x, y])
    pos = np.array(pos)
    test_points = []
    for x, y in zip(test_X, test_Y):
        test_points.append([x, y])
    test_points = np.array(test_points)
    ''' Make theta '''
    # start_theta = np.array( [0.1, 0.1, 0.05] )
    start_theta = np.array([0.1, 0.1])
    m = Model(pos, train_Z, test_points, start_theta, 0.1, sig_f)

    optimizer = torch.optim.Adam(m.parameters(), lr=0.01)#lr=0.3)
    iters = 10000
    losses, all_theta = [], []
    ''' Early stopping vars '''
    no_change_epochs = 50
    change_counter = 0
    worse_epsilon = 50
    best_loss = np.inf
    best_idx = None
    ''' Early stopping vars '''
    for i in range(iters):
        if i % 1000 == 0:
            print(f"Optimization iteration: {i}")

        loss = m()
        loss.backward()

        optimizer.step()
        optimizer.zero_grad()

        losses.append(loss)
        all_theta.append(m.theta_weights.detach().clone().numpy())
        if loss.item() < best_loss:
            best_loss = loss.item()
            best_idx = i
            change_counter = 0
        else:
            change_counter += 1
        if change_counter >= no_change_epochs:  # meaning the best hasn't gotten better in no_change_epochs
            break  # we exit the loop and do some early stopping because it hasn't gotten better yet
        if loss.item() >= (best_loss + worse_epsilon):
            break  # meaning we are just getting too bad to continue so we should break

    print(f"Total number of iterations for optimization: {i}")
    print(f"Best loss was {best_loss} at iteration {best_idx}")
    print(f"Best theta: {all_theta[best_idx]}")

    # opt_M = np.array([ [all_theta[best_idx][0][0], all_theta[best_idx][2][0]], [all_theta[best_idx][2][0], all_theta[best_idx][1][0]] ])
    opt_M = np.array([[all_theta[best_idx][0][0], 0],
                      [0, all_theta[best_idx][1][0]]])
    is_psd = check_if_mat_psd(opt_M, 13)
    print(f"matrix M output is psd: {is_psd}")
    print(f"Matrix M:\n{opt_M}")
    '''
        Matrix M:
        [[ 1.3366697  -0.12234474]
         [-0.12234474  0.08760289]]
         
         [[11.337394   -0.13586769]
          [-0.13586769  0.03981906]]
    '''

    losses = [l.item() for l in losses]
    if True:
        plt.plot(losses, label='Loss')
        plt.title("Loss over training")
        plt.legend()
        plt.show()

    train_xy = np.concatenate((train_X, train_Y), axis=1)
    test_xy = np.concatenate((test_X, test_Y), axis=1)
    K_ff = elliptic_kernel(train_xy, train_xy, sig_f, opt_M)
    K_fs = elliptic_kernel(train_xy, test_xy, sig_f, opt_M)
    K_sf = K_fs.T
    K_ss = elliptic_kernel(test_xy, test_xy, sig_f, opt_M)

    mean = K_sf @ np.linalg.inv(K_ff) @ train_Z
    Ksf_Kff_Kfs = K_sf @ np.linalg.inv(K_ff) @ K_fs
    cov = K_ss - Ksf_Kff_Kfs

    if False:
        visualize_cov(Ksf_Kff_Kfs, "Ksf_Kff_Kfs")
        visualize_cov(K_ss, "K_ss")
        visualize_cov(cov, "Prediction Covariance")

    Ksf_is_psd = check_if_mat_psd(Ksf_Kff_Kfs, 13)
    Kss_is_psd = check_if_mat_psd(K_ss, 13)
    cov_is_psd = check_if_mat_psd(cov, 13)
    print(f"Ksf is psd: {Ksf_is_psd}")
    print(f"Kss is psd: {Kss_is_psd}")
    print(f"Cov is psd: {cov_is_psd}")

    mse = ((test_Z - mean)**2).mean(axis=0)
    print(f"MSE of prediction: {mse}")


    return opt_M

def main_k():
    print(f"--- Top of kernel main ---")
    # find_random_length_scales()
    best_M = find_optimized_length_scales()
    return
    import time
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel

    np.random.seed(315)
    start, stop, num = 0, 25, 100
    train_X, train_Y, train_Z = get_2d_data(start, stop, num, train=True)
    train = np.concatenate((train_X, train_Y), axis=1)
    test_X, test_Y, test_Z = get_2d_data(start, stop, num, train=False)
    test = np.concatenate((test_X, test_Y), axis=1)

    # design_matrix = np.array([ [0.1, 0.1], [0.1, 0.1] ])
    design_matrix = np.array([0.1, 0.1])
    kernel = RBF(design_matrix)

    gp = GaussianProcessRegressor(kernel=kernel, n_restarts_optimizer=1)

    print("initial params")
    params = gp.get_params()
    print(params)

    print('\nTraining...')
    t = time.time()
    gp = gp.fit(train, train_Z)
    elapsed = time.time() - t
    print(f"elapsed time: {elapsed}\n")

    score = gp.score(test, test_Z)
    print(f"score: {score}")

    print("\nlearned kernel params")
    print(gp.kernel_.get_params())

    K_ff = gp.kernel(train)
    K_sf = gp.kernel(test, train)
    K_ss = gp.kernel(test)
    cov = K_ss - K_sf @ np.linalg.inv(K_ff) @ K_sf.T
    is_psd = check_if_mat_psd(cov, 13)
    print(f"Cov was psd: {is_psd}")

    '''
        nr = 1
        Training...
        elapsed time: 0.06752610206604004
        
        score: 0.9992592438013176
        
        learned kernel params
        {'length_scale': array([0.61799445, 8.69814444]), 'length_scale_bounds': (1e-05, 100000.0)}
        
        nr = 10
        Training...
        elapsed time: 0.08167409896850586
        
        score: 0.9992884027889855
        
        learned kernel params
        {'length_scale': array([0.52077039, 8.69649795]), 'length_scale_bounds': (1e-05, 100000.0)}
    '''


if __name__=='__main__':
    main_k()