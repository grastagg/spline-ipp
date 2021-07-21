import matplotlib.pyplot as plt
from matplotlib import style

style.use('ggplot')
import numpy as np


class Mean_Shift:
    def __init__(self, bandwidth=4):
        self.bandwidth = bandwidth

    def fit(self, data):
        centroids = {}

        for i in range(len(data)):
            centroids[i] = data[i]

        while True:
            new_centroids = []
            for i in centroids:
                in_bandwidth = []
                centroid = centroids[i]
                for featureset in data:
                    if np.linalg.norm(featureset - centroid) < self.bandwidth:
                        in_bandwidth.append(featureset)

                new_centroid = np.average(in_bandwidth, axis=0)
                new_centroids.append(tuple(new_centroid))

            uniques = sorted(list(set(new_centroids)))

            prev_centroids = dict(centroids)

            centroids = {}
            for i in range(len(uniques)):
                centroids[i] = np.array(uniques[i])

            optimized = True

            for i in centroids:
                if not np.array_equal(centroids[i], prev_centroids[i]):
                    optimized = False
                if not optimized:
                    break

            if optimized:
                break

        self.centroids = centroids

def plot_results(X, centroids):
    colors = ["g", "r", "c", "b", "k"]
    plt.scatter(X[:, 0], X[:, 1], s=150)
    for c in centroids:
        plt.scatter(centroids[c][0], centroids[c][1], color='k', marker='*', s=150)
    plt.show()

def mean_shift_scratch(X, bandwidth):
    ms = Mean_Shift(bandwidth=bandwidth)
    ms.fit(X)
    centroids = ms.centroids
    plot_results(X, centroids)
    print("Number of clusters: %s" % str(len(centroids)))
    return None