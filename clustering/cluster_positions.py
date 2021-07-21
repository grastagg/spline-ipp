import numpy as np
import matplotlib.pyplot as plt
plt.style.use('seaborn-whitegrid')
from sklearn.cluster import DBSCAN
from sklearn.cluster import MeanShift
from mean_shift.quick_ms import meanshift
from mean_shift.best_ms import run_best_ms
from mean_shift import ms_and_kernels as ms
from mean_shift.ms_scratch import mean_shift_scratch



def cluster_past_positions(all_data, p):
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
    data_r = data.real
    data_i = data.imag
    data = np.stack((data_r, data_i), axis=1)
    print("Data shape: %s" % str(data.shape))
    bandwidth = 2
    # labels = mean_shift_scratch(data, 1.5)

    # clustered = meanshift(data, bandwidth=2, steps=300)
    # labels = enumerate(clustered)

    # clustered = DBSCAN(eps=3, min_samples=3).fit(data)

    clustered = MeanShift(bandwidth=bandwidth, bin_seeding=True, n_jobs=-1).fit(data)
    labels = clustered.labels_  # if there are '-1's in this list then it thinks some points are outliers/noise

    # labels, centers = run_best_ms(data, bandwidth=3)

    # model = ms.MeanShift(kernel_func=ms.flat_kernel, bandwidth=3, n_jobs=-1)  # ms.gaussian_kernel
    # labels = model.fit_predict(data)

    if -1 in labels:
        print("<><><><><><><><><><><><><><><><><><><><> -1 in CLUSTERING <><><><><><><><><><><><><><><><><><><><>")
    num_cluster = len(set(labels))
    print("Number of clusters from Clustering: %s" % str(num_cluster))

    clusters = [[] for _ in set(labels)]
    for lab, dat in zip(labels, data):  # loop through data and labels
        clusters[lab].append( dat )

    # Plot the data
    # plt.scatter(data, label='Past Positions', color='gold')
    b_x = p['boundary'].real
    b_y = p['boundary'].imag
    fig, ax = plt.subplots()
    plt.xlim((-1, b_x + 1))
    plt.ylim((-1, b_y + 1))
    colors = ['tab:blue', 'tab:orange', 'tab:green', 'tab:red', 'tab:purple', 'tab:brown', 'tab:pink',
              'tab:gray', 'tab:olive', 'tab:cyan']
    for i, cluster in enumerate(clusters):
        cluster_lab = "Cluster " + str(i)
        x = np.stack(cluster)[:, 0]
        y = np.stack(cluster)[:, 1]
        plt.scatter(x, y, color=colors[(i % len(colors))])  #  label=cluster_lab,

    col_1, col_2 = clustered.cluster_centers_[:, 0], clustered.cluster_centers_[:, 1]

    plt.scatter(col_1, col_2, marker='*', color='m', label="Centers")

    circles = [ plt.Circle((x,y), bandwidth, fill=False, lw=0.25, color='r') for x,y in zip(col_1, col_2) ]
    for c in circles:
        ax.add_patch(c)

    # plt.scatter(centers[:, 0], centers[:, 1], marker='*', color='m', label="Centers")
    plt.legend()
    title_ = "Clustering with " + str(num_cluster) + " clusters"
    plt.title(title_)
    plt.show()

    return num_cluster, clustered.cluster_centers_  #model.cluster_centers_  #clustered.cluster_centers_