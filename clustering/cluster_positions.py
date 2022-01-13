import time
import random
import numpy as np
import matplotlib.pyplot as plt
plt.style.use('seaborn-whitegrid')
from itertools import product, combinations

def centroidnp(arr):
    length = arr.shape[0]
    centroid = [np.sum(arr[:, i])/length for i in range(arr.shape[1])]  # sum each column and divide by length
    return centroid
    # sum_x = np.sum(arr[:, 0])
    # sum_y = np.sum(arr[:, 1])
    # return sum_x/length, sum_y/length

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

# Radial Clustering
def radial_clustering(coords, s_rad, show_plot=False):
    rad_sqed = s_rad ** 2
    rad_centers, clusters = [], []

    # for (dx, dy) in coords:
    for c_row in coords:
        not_in = True
        # for ir, (rx, ry) in enumerate(rad_centers):
        for ir, r_row in enumerate(rad_centers):
            dist_from = np.sum(np.array([ (c - r)**2 for (c, r) in zip(c_row, r_row) ]))  # (dx - rx) ** 2 + (dy - ry) ** 2
            if dist_from <= rad_sqed:
                clusters[ir].append(tuple(c_row))   #  .append((dx, dy))
                not_in = False
                break
        if not_in:
            rad_centers.append(tuple(c_row))   #.append((dx, dy))
            clusters.append([tuple(c_row)])   #.append([(dx, dy)])

    centroids = [centroidnp(np.stack(cluster)) for cluster in clusters]

    if show_plot:
        plot_clusters(clusters, centroids)

    return centroids, clusters

# Radial Kernel Clustering
def radial_kernel_clustering(K, coords, s_rad, show_plot=False):
    # NEW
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
        # coord_time = time.time()
        for i, (cx, cy) in enumerate(coords):
            coord_counter += 1
            left = (cx - center_x) ** 2 + (cy - center_y) ** 2
            if left <= rad_2:
                inside.append((cx, cy))
            else:
                temp_sums.append(row_sums[i])
                temp_coords.append((cx, cy))
        coords = temp_coords
        # coord_times.append(time.time() - coord_time)
        # NORMAL

        clusters.append(inside)
        row_sums = np.asarray(temp_sums)
        w_counter += 1

    centroids = [centroidnp(np.stack(cluster)) for cluster in clusters]

    if show_plot:
        plot_clusters(clusters, centroids)

    return centroids, clusters

    # NEW

    # OLD
    # # Clusters
    # clusters, clusters_idx, all_biggest = [], [], []
    # rad_2 = s_rad ** 2
    # row_sums = K.sum(axis=1)
    #
    # while sum([len(sublist) for sublist in clusters_idx]) < len(coords):
    #     # Get row sums
    #     biggest = np.argmax(row_sums)
    #     all_biggest.append(biggest)
    #
    #     # Gather points found inside biggest's significant radius
    #     inside, inside_idx = [], []
    #     center_x, center_y = coords[biggest]
    #
    #     for i, coord in enumerate(coords):
    #         cx, cy = coord
    #         left = (cx - center_x) ** 2 + (cy - center_y) ** 2
    #         if left <= rad_2 and row_sums[i] > 0:
    #             inside.append(coord)
    #             inside_idx.append(i)
    #     clusters.append(inside)
    #     clusters_idx.append(inside_idx)
    #
    #     row_sums[np.asarray(inside_idx)] = 0  # reset all row sum values of clustered coords to 0
    #
    # centroids = [centroidnp(np.stack(cluster)) for cluster in clusters]
    #
    # if show_plot:
    #     c_colors = [('#%06X' % random.randint(0, 0xFFFFFF)) for _ in range(len(clusters))]  # creates random colors
    #     for i, cluster in enumerate(clusters):
    #         clust = np.stack(cluster)
    #         plt.scatter(clust[:, 0], clust[:, 1], color=c_colors[i])
    #     lit = "Number of Clusters: " + str(len(clusters))
    #     for cent in centroids:
    #         plt.scatter(cent[0], cent[1], marker="*", color='black')
    #     plt.title(lit)
    #     plt.show()
    #
    # return centroids, clusters

def cluster_past_positions(all_data, p, show_plots=False):
    '''
    The purpose of this method is to cluster all currently seen data points
    without having to specify the number of clusters manually
    We are starting out by using the DBSCAN algorithm to accomplish this task
    We ultimately want the number of clusters to represent the number of
    inducing points we will use in our sparse GP approximations. This will
    give us a novel way of choosing the number of inducing points based on the
    spatial configuration of our data. Also, this approach lends itself well to the
    idea that we can potentially sample multiple points near one area (over a long
    number of timestps 1000+) and a point that we sample at a different time  but near
    a previous point should be clustered in the same group and have one inducing point
    that represents both of them. Other clustering algorithms can potentially be used.

    Parameters
    ----------
    all_data: comes in as a np array of complex values
    p: dictionary of parameters that describe our current run

    Returns:
    num_clusters: The number of clusters found by the chosen clustering algorithm
    centers: Centers of each of the clusters
    -------

    '''
    data = np.stack(all_data)
    data_r = data[:, 0]  #data.real
    data_i = data[:, 1]  #data.imag
    # data = np.stack((data_r, data_i), axis=1)
    print("Data shape: %s" % str(data.shape))
    # bandwidth = 2

    # model = ms.MeanShift(kernel_func=ms.flat_kernel, bandwidth=3, n_jobs=-1)  # ms.gaussian_kernel
    # labels = model.fit_predict(data)

    # IMPORTANT: Radial Kernel Clustering
    print(f"Significance Radius: {p['sig_radius']}")
    # K = create_K_GPR_matrix(data, p)
    # K = p['Cent_K_nn']
    # print(f"K shape from central: {K.shape}")
    # centroids, clusters = radial_kernel_clustering(K, data, p['sig_radius'], show_plot=show_plots)
    centroids, clusters = radial_clustering(data, p['sig_radius'], show_plot=show_plots)
    stacked_cent = np.stack(centroids)

    num_cluster = stacked_cent.shape[0]  #len(set(labels))
    print("Number of clusters from Clustering: %s" % str(num_cluster))

    # clusters = [[] for _ in set(labels)]
    # for lab, dat in zip(labels, data):  # loop through data and labels
    #     clusters[lab].append( dat )

    # Plot the data

    # b_x = p['boundary'].real
    # b_y = p['boundary'].imag
    # fig, ax = plt.subplots()
    # plt.xlim((-1, b_x + 1))
    # plt.ylim((-1, b_y + 1))
    # colors = ['tab:blue', 'tab:orange', 'tab:green', 'tab:red', 'tab:purple', 'tab:brown', 'tab:pink',
    #           'tab:gray', 'tab:olive', 'tab:cyan']
    # # colors = [('#%06X' % random.randint(0, 0xFFFFFF)) for _ in range(len(clusters))]  # creates random colors
    # for i, cluster in enumerate(clusters):
    #     x = np.stack(cluster)[:, 0]
    #     y = np.stack(cluster)[:, 1]
    #     plt.scatter(x, y, color=colors[(i % len(colors))])
    #
    # # col_1, col_2 = clustered.cluster_centers_[:, 0], clustered.cluster_centers_[:, 1]
    # col_1, col_2 = stacked_cent[:, 0], stacked_cent[:, 1]
    #
    # plt.scatter(col_1, col_2, marker='*', color='m', label="Centers")
    # plt.legend()
    # title_ = "Clustering with " + str(num_cluster) + " clusters"
    # plt.title(title_)
    # plt.show()

    return num_cluster, stacked_cent, clusters #clustered.cluster_centers_


import sys
def compute_inducing_point_bound(p):
    print(f"Boundary space is a cube with w,l, and h of {p['boundary']} meters")
    sig_rad = determine_sig_rad(p)
    if p['num_spatial_dims'] == 3:  # 3D
        visual_test_3D(sig_rad, p)


    sys.exit(0)
    return 0


def visual_test_3D(rad, p):
    w, l, h = p['boundary'], p['boundary'], p['boundary']

    colors = ['red', 'green', 'blue', 'orange', 'black', 'pink', 'yellow', 'brown', 'teal', 'gold']

    fig = plt.figure()
    ax = fig.add_subplot(projection='3d')

    # draw cube
    r = [0, p['boundary']]
    for s, e in combinations(np.array(list(product(r, r, r))), 2):
        if np.sum(np.abs(s - e)) == r[1] - r[0]:
            ax.plot3D(*zip(s, e), color='gray')

    data_points = 25  # lower shows granular sphere more
    stride = 2  # lower shows granular sphere more

    u = np.linspace(0, 2 * np.pi, data_points)
    v = np.linspace(0, np.pi, data_points)

    rad = 10.8
    ci = get_circle_intersection(rad)

    last_x, last_y, last_z = 0, 0, 0
    row, col, depth = 0, 0, 0  # -1 so it gets pushed to 0 on first pass
    sphere_counter = 0
    not_filled = True
    while not_filled:
        x = row + rad * np.outer(np.cos(u), np.sin(v))
        y = col + rad * np.outer(np.sin(u), np.sin(v))
        z = depth + rad * np.outer(np.ones(np.size(u)), np.cos(v))
        ax.plot_surface(x, y, z, rstride=stride, cstride=stride, color=colors[sphere_counter % len(colors)], linewidth=0, alpha=0.4)
        print(f"Row: {row}\tCol: {col}\tDepth: {depth}")
        sphere_counter += 1
        ''' Update row, col, depth'''
        if row + ci > w:  # meaning our last plotted sphere will pass the boundary
            row = 0
            col += rad
        else:
            row += rad
        if ((col - rad) + ci) >= l:  # col + ci > l:
            col = 0
            depth += rad
        if ((depth - rad) + ci) >= h:
            not_filled = False
    tittle = str(sphere_counter) + " Spheres With Radius " + str(rad)
    plt.title(tittle)
    plt.show()

def get_circle_intersection(rad):
    # c = np.sqrt(rad ** 2 - (rad ** 2 / (2 * rad)) ** 2)  # this is the point where the circles intersect
    c = (np.sqrt(3) / 2) * rad
    print(f"circle intersection: {c}")
    return c


def determine_sig_rad(p):
    ''' Determine the significance radius given the sig factor and length scale and sigma_f '''
    significance_factor = p['sig_factor']
    length_scale = p['length_scale']
    sigma_f = p['sigma_f']
    sig_rad = (np.log(significance_factor) / (sigma_f * -length_scale))
    print(f"Significance Radius: {sig_rad}")
    return significance_factor, length_scale, sigma_f, sig_rad