import copy
import time
import torch
import random
import pickle
import gpytorch
import numpy as np
import seaborn as sns
import matplotlib.cm as cm
import matplotlib.pyplot as plt
import matplotlib.patches as patches

def visualize( input_mat, descr ):
    '''
    Used code from https://juanitorduz.github.io/gaussian_process_reg/
    '''
    sns.set_style(
    style='darkgrid',
    rc={'axes.facecolor': '.9', 'grid.color': '.8'})
    sns.set_palette(palette='deep')
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(data=input_mat, cmap='Blues', ax=ax)
    ax.set(title=descr)
    plt.show()

def load_data():
    path = "/home/tannort5/repos/wind_estimation/pos_meas_04.py"
    with open(path, 'rb') as f:
        d_load = pickle.load(f)
    adjusted = []
    for dl in d_load:
        adjusted.append((dl.real[0], dl.imag[0]))
    return adjusted

def generate_data(x_low, y_low, x_bound, y_bound, num_samples):
    points, xs, ys = [], [], []
    for n in range(num_samples):
        x = np.random.uniform(x_low, x_bound)
        y = np.random.uniform(y_low, y_bound)
        points.append((x, y))
    # Sort the Data
    points = sorted( points, key=lambda k: [k[0], k[1]] )
    for p in points:
        xs.append(p[0])
        ys.append(p[1])
    return points, xs, ys

def create_dummy_data(num_samples):
    # Create Dummy Data
    np.random.seed(2276)
    x_bound, y_bound = (50, 50)
    x_low, y_low = (0, 0)
    num_samples = num_samples
    l_low, l_top = (0, 5)
    mid = l_top / 2
    kernel = gpytorch.kernels.RBFKernel(lengthscale_constraint=gpytorch.constraints.Interval(l_low, l_top))
    data, all_x, all_y = generate_data(x_low, y_low, x_bound, y_bound, num_samples)
    # data = load_data()
    return data, kernel

def scatter_plot_data(data):
    # Plot Data
    colors = cm.rainbow(np.linspace(0, 1, len(data)))
    for xy, c in zip(data, colors):
        plt.scatter(xy[0], xy[1], color=c, label="Data Points")
    plt.show()

def plot_clusters(clusters, centroids):
    fig, ax = plt.subplots()
    c_colors = [('#%06X' % random.randint(0, 0xFFFFFF)) for _ in range(len(clusters))]  # creates random colors
    for i, cluster in enumerate(clusters):
        clust = np.stack(cluster)
        plt.scatter(clust[:, 0], clust[:, 1], color=c_colors[i])
    lit = "Number of Clusters: " + str(len(clusters))
    for cent in centroids:
        plt.scatter(cent[0], cent[1], marker="*", color='black')
    plt.title(lit)
    plt.show()

def calc_sig_radius(s_factor, len_s, sig_f):
    return ( (np.log(s_factor) / sig_f) * (-2 * len_s**2) )

def meaner(lst):
    return sum(lst) / len(lst)

def centroidnp(arr):
    length = arr.shape[0]
    sum_x = np.sum(arr[:, 0])
    sum_y = np.sum(arr[:, 1])
    return sum_x/length, sum_y/length


# Kernel Clustering
def kernel_clustering(K, coords, s_rad, show_plot=False):
    # Clusters
    clusters, all_biggest, coord_times = [], [], []
    rad_2 = s_rad ** 2
    row_sums = K.sum(axis=1)

    w_counter, coord_counter = 0, 0
    coord_len = len(coords)

    while sum([len(sublist) for sublist in clusters]) < coord_len:
        # Get row sums
        biggest = np.argmax(row_sums)
        all_biggest.append(biggest)
        inside, inside_idx, temp_coords, temp_sums = [], [], [], []
        center_x, center_y = coords[biggest]

        # BROADCAST
        #         b_sum = np.sum((np.stack(coords) - np.stack(coords[biggest]))**2, axis=1)
        #         inside_idx = np.where(b_sum <= rad_2)[0]  # looks at whole array and finds indices that are lower
        #         print(f"inside idx: {inside_idx}")
        #         print(f"inside idx shape: {inside_idx.shape}")
        #         print(f"len of coords: {len(coords)}")
        #         print(f"stacked coords shape: {np.stack(coords).shape}")
        #         print(f"inside: {np.stack(coords)[inside_idx].shape}")
        #         inside = np.stack(coords)[inside_idx]
        #         for i, bs in enumerate(b_sum):
        #             if bs <= rad_2:
        #                 inside.append(coords[i])
        #                 inside_idx.append(i)
        # BROADCASAT

        # NORMAL
        coord_time = time.time()
        for i, (cx, cy) in enumerate(coords):
            coord_counter += 1
            left = (cx - center_x) ** 2 + (cy - center_y) ** 2
            if left <= rad_2:
                inside.append((cx, cy))
            else:
                temp_sums.append(row_sums[i])
                temp_coords.append((cx, cy))
        coords = temp_coords
        coord_times.append(time.time() - coord_time)
        # NORMAL

        clusters.append(inside)
        row_sums = np.asarray(temp_sums)
        w_counter += 1

    centroids = [centroidnp(np.stack(cluster)) for cluster in clusters]

    if show_plot:
        plot_clusters(clusters, centroids)

    # print(f"coord_times: {meaner(coord_times):14f}")
    # print(f"copy_times: {meaner(copy_times):14f}")
    # print(f"w counter: {w_counter}")
    # print(f"coord counter: {coord_counter}")

    return centroids

def run_it(data, kernel):
    num_runs = 3
    sig_factor = 0.6
    length_scale = kernel.lengthscale.item()
    sigma_f = 1
    sig_radius = calc_sig_radius(sig_factor, length_scale, sigma_f)
    print("Time Trial including K_nn")
    print(f"Data size: {len(data)}")
    print(f"Length Scale: {length_scale}")
    print(f"Sigma f: {sigma_f}")
    print(f"Significant Factor: {sig_factor}")
    print(f"Significant Radius: {sig_radius}")
    print(f"Data length: {len(data)}")
    print(f"Number of runs to average time over: {num_runs}")

    stacked = torch.FloatTensor(np.stack(data))
    kern_time = time.time()
    K_nn = kernel(stacked).detach().numpy()
    print(f"Kernel time: {time.time()-kern_time}")

    times, kerns = [], []
    for _ in range(num_runs):
        start = time.time()

        # stacked = torch.FloatTensor(np.stack(data))
        #
        # kern_time = time.time()
        # K_nn = kernel(stacked).detach().numpy()
        # kerns.append(time.time() - kern_time)

        centroids = kernel_clustering(K_nn, data, sig_radius, show_plot=False)

        times.append((time.time() - start))
    # print(f"Kernel avg times: {meaner(kerns)}")
    print(f"Number of centroids: {len(centroids)}")
    # print(f"Ratio of Kernel time to total time: {meaner(kerns) / meaner(times)}")
    print(f"Average time: {meaner(times)}")
    print("fin")

def clust_main():
    num_samples = 16000
    show_plots = False
    data, kernel = create_dummy_data(num_samples)


    stacked = torch.FloatTensor(np.stack(data))
    K_nn = kernel(stacked)
    if show_plots:
        scatter_plot_data(data)
        visualize(K_nn.detach().numpy(), "K_nn of points")

    run_it(data, kernel)


if __name__ == "__main__":
    clust_main()