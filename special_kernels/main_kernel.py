import random
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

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

def laplace_kernel(diffs, sig_f, len_scale):
    k = sig_f * (np.exp(-len_scale * np.abs(np.sqrt( np.sum(np.asarray([diff**2 for diff in diffs]), axis=0) ))))
    return k

def create_K_matrix(pos_1, pos_2, sig_f, len_scale):
    pos_1_cols = [ pos_1[:, i] for i in range(pos_1.shape[1])]
    pos_2_cols = [pos_2[:, i] for i in range(pos_2.shape[1])]
    diff_lst = [ pos_1_cols[i][np.newaxis, :] - pos_2_cols[i][:, np.newaxis] for i in range(len(pos_1_cols)) ]
    vec_K_GPR = laplace_kernel(diff_lst, sig_f, len_scale)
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

def main_k():
    print(f"--- Top of kernel main ---")

    len_scale_K_ff = 0.7
    len_scale_K_sf = 0.7
    len_scale_K_ss = 0.9

    sig_f = 1
    start, stop, train_num, test_num = 0, 1, 2, 2
    train_X, train_Y = get_data(start, stop, train_num)
    train_X[0][0] = train_X[0][0] + np.random.normal(scale=0.05)
    train_X[1][0] = train_X[1][0] + np.random.normal(scale=0.05)
    train_Y = np.sin(train_X)
    test_X, test_Y = get_data(start, stop, test_num)
    # print(f"train_X: {train_X}")

    # Out of 100000 iteration(s), we found 51754 valid covariance matrices
    psd_counter = 0
    iters = 1000
    for i in range(iters):
        if i % 100 == 0:
            print(f"Iteration: {i}")
        first_rand = random.uniform(0.001, 5)
        second_rand = random.uniform(0.001, 5)
        len_scale_K_ff = first_rand
        len_scale_K_sf = second_rand #first_rand
        len_scale_K_ss = second_rand

        # len_scale_K_ff, len_scale_K_sf, len_scale_K_ss = 2.338620173077578, 2.338620173077578, 3.3949857315049945
        # len_scale_K_ff, len_scale_K_sf, len_scale_K_ss = 9.33360412193066, 4.253823809787025, 4.253823809787025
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

        # print(f"\nChecking Ksf_Kff_Kfs PSD?")
        Ksf_is_psd = check_if_mat_psd(Ksf_Kff_Kfs, 13)
        # print(f"\nChecking K_ss PSD?")
        Kss_is_psd = check_if_mat_psd(K_ss, 13)

        # compare_eigs(Ksf_Kff_Kfs, K_ss)

        # print(f"\nChecking Cov PSD?")
        cov_is_psd = check_if_mat_psd(cov, 13)

        # print(f"\nChecking Ksf_Kff_Kfs - Cov PSD?")
        # is_psd = check_if_mat_psd((Ksf_Kff_Kfs - K_ss), 13)
        # print()

        Ksf_Kff_Kfs_sym = check_symmetric(Ksf_Kff_Kfs)
        K_ss_sym = check_symmetric(K_ss)
        cov_sym = check_symmetric(cov)
        if Ksf_Kff_Kfs_sym and K_ss_sym and cov_sym:
            pass
        else:
            raise Exception("Major problem, one of the three was not symmetric")
        # print(f"Ksf_Kff_Kfs is it symmetric? {Ksf_Kff_Kfs_sym}")
        # print(f"K_ss is it symmetric? {K_ss_sym}")
        # print(f"Cov is it symmetric? {cov_sym}")

        if cov_is_psd:
            if len_scale_K_ss == len_scale_K_sf and len_scale_K_sf == len_scale_K_ff:  # meaning they are all the same
                pass
            else:
                psd_counter += 1
                print(f"Cov was PSD at iteration: {i} with length scales (in order) {len_scale_K_ff, len_scale_K_sf, len_scale_K_ss}")

        # if is_psd:
        #     print(f"The covariance IS PSD with the following length scales")
        # else:
        #     print(f"The covariance IS NOT PSD with the following length scales")
        # print(f"K_ff: {len_scale_K_ff}")
        # print(f"K_sf: {len_scale_K_sf}")
        # print(f"K_ss: {len_scale_K_ss}")
    print(f"Out of {iters} iteration(s), we found {psd_counter} valid covariance matrices")


if __name__=='__main__':
    main_k()