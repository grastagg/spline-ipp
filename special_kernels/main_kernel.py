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
    if is_psd:
        print(f"Input matrix IS PSD")
    else:
        print(f"Input matrix IS NOT PSD")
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

    len_scale_K_ff = 0.3
    len_scale_K_sf = 0.3
    len_scale_K_ss = 0.3

    sig_f = 1
    start, stop, train_num, test_num = 0, 10, 4, 12
    train_X, train_Y = get_data(start, stop, train_num)
    test_X, test_Y = get_data(start, stop, test_num)
    # print(f"train_X: {train_X}")

    if True:
        plotting_all_data(train_X, train_Y, test_X, test_Y, "Sampled Data", "Ground Truth Data", "Data")

    K_ff = create_K_matrix(train_X, train_X, sig_f, len_scale_K_ff)
    K_sf = create_K_matrix(train_X, test_X, sig_f, len_scale_K_sf)
    K_fs = K_sf.T
    K_ss = create_K_matrix(test_X, test_X, sig_f, len_scale_K_ss)

    mean = K_sf @ np.linalg.inv(K_ff) @ train_Y
    Ksf_Kff_Kfs = K_sf @ np.linalg.inv(K_ff) @ K_fs
    cov = K_ss - Ksf_Kff_Kfs

    plot_prediction_comparison(test_X, test_Y, mean)
    visualize_cov(Ksf_Kff_Kfs, "Ksf_Kff_Kfs")
    visualize_cov(K_ss, "K_ss")
    visualize_cov(cov, "Prediction Covariance")

    print(f"\nChecking Ksf_Kff_Kfs PSD?")
    check_if_mat_psd(Ksf_Kff_Kfs, 13)
    print(f"\nChecking K_ss PSD?")
    check_if_mat_psd(K_ss, 13)

    # compare_eigs(Ksf_Kff_Kfs, K_ss)

    print(f"\nChecking Cov PSD?")
    is_psd = check_if_mat_psd(cov, 13)

    print(f"\nChecking Ksf_Kff_Kfs - Cov PSD?")
    is_psd = check_if_mat_psd((Ksf_Kff_Kfs - K_ss), 13)
    print()

    Ksf_Kff_Kfs_sym = check_symmetric(Ksf_Kff_Kfs)
    K_ss_sym = check_symmetric(K_ss)
    cov_sym = check_symmetric(cov)
    print(f"Ksf_Kff_Kfs is it symmetric? {Ksf_Kff_Kfs_sym}")
    print(f"K_ss is it symmetric? {K_ss_sym}")
    print(f"Cov is it symmetric? {cov_sym}")

    if is_psd:
        print(f"The covariance IS PSD with the following length scales")
    else:
        print(f"The covariance IS NOT PSD with the following length scales")
    print(f"K_ff: {len_scale_K_ff}")
    print(f"K_sf: {len_scale_K_sf}")
    print(f"K_ss: {len_scale_K_ss}")


if __name__=='__main__':
    main_k()