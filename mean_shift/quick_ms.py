import numpy as np
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import fcluster

def num(points):
    expd=np.expand_dims(points,2) #need another dimension...
    tiled=np.tile(expd, points.shape[0]) #...to tile up the vectors
    trans=np.transpose(points) #Also need to transpose the points matrix to fit well with broadcasting
    diff=trans-tiled           #doing the difference, exploiting Numpy broadcasting capabilities
    num=np.sum(np.square(diff), axis=1) #an then obtain the squared norm of the difference
    return num

def den(points):
    sq_norm=1-np.sum(np.square(points),1) #subtracting from 1 the squared norm of the vectors
    expd=np.expand_dims(sq_norm,1)   #this operation is needed to obtain a correctly transposed version of the vector
    den_all=expd * expd.T #multiply the object by his transpose
    return den_all

def poinc_dist_vec(points):
    numb = num(points)
    deno = den(points)
    return np.arccosh(1+2*numb/ deno)

def gaussian(d, bw):
    return np.exp(-0.5*(d/bw)**2) / (bw*np.sqrt(2*np.pi))


def meanshift_vec(points, sigma):
    dists=poinc_dist_vec(points) #the matrix of the distances
    weights = gaussian(dists, sigma) #the matrix of the weights
    expd_w=np.dot(weights, points) #the weighted vectors
    summed_weight=np.sum(weights,0) # the array of the summed weights, for normalize the weighted vectors
    shifted_pts=expd_w/np.expand_dims(summed_weight,1) #the normalized vectors
    return shifted_pts


# def _dist_poinc(a, b):
#     numb=np.dot(a-b, a-b)
#     den1=1-np.dot(a,a)
#     den2=1-np.dot(b,b)
#     return np.arccosh(1+ 2* (numb) / (den1*den2))
# def dist_poinc(a, A):
#     res=np.empty(A.shape[0])
#     for i, el in enumerate(A):
#         res[i]=_dist_poinc(a, el)
#     return res
# def gaussian(d, bw):
#     return np.exp(-0.5*(d/bw)**2) / (bw*np.sqrt(2*np.pi))

def plot_data(data1, data2, lab1, lab2):
    dx = data1[:,0]
    dy = data1[:,1]
    plt.scatter(dx, dy, label=lab1)

    dx = data2[:, 0]
    dy = data2[:, 1]
    plt.scatter(dx, dy, label=lab2)

    plt.legend()
    plt.show()

def meanshift(data, bandwidth=1, steps=300):
    d1 = np.copy(data)                        # Need to copy the data, don't want to modify the originals
    for it in range(steps):                   # at each step
        d1 = meanshift_vec(d1, bandwidth)
        # for i, p in enumerate(d1):            # for each point
        #     dists = dist_poinc( p, d1)        # we calculate the distance from that point to all the other ones
        #     weights = gaussian(dists, sigma)  # then we weight those distances by our gaussian kernel
        #     d1[i] = (np.expand_dims(weights,1)*d1).sum(0) / weights.sum()     # and substitute the point with the weighted sum
    plot_data(data, d1, "original", "mean shifted")
    return d1