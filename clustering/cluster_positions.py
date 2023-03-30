import copy
import math
import time
import random
import numpy as np
import matplotlib.pyplot as plt
plt.style.use('seaborn-whitegrid')
from itertools import product, combinations
from upper_bound.main_upper_bound import main_upper, two_D_main

def centroidnp(arr):
    length = arr.shape[0]
    centroid = [np.sum(arr[:, i])/length for i in range(arr.shape[1])]  # sum each column and divide by length
    return centroid
    # sum_x = np.sum(arr[:, 0])
    # sum_y = np.sum(arr[:, 1])
    # return sum_x/length, sum_y/length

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

    return centroids, clusters

def cluster_past_positions(all_data, p, show_plots=False, ag_id='Centralized'):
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

    centroids, clusters = radial_clustering(data, p['sig_radius'], show_plot=show_plots)
    stacked_cent = np.stack(centroids)

    num_cluster = stacked_cent.shape[0]  #len(set(labels))
    print(f"Agent {ag_id} clustering results in {num_cluster} clusters)")

    return num_cluster, stacked_cent, clusters #clustered.cluster_centers_

def determine_sig_rad(p):
    ''' Determine the significance radius given the sig factor and length scale and sigma_f '''
    significance_factor = p['sig_factor']
    length_scale = p['length_scale']
    sigma_f = p['sigma_f']
    sig_rad = (np.log(significance_factor) / (sigma_f * -length_scale))
    print(f"Significance Radius: {sig_rad}")
    return significance_factor, length_scale, sigma_f, sig_rad
