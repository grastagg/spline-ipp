import sys
import copy
import numpy as np
from scipy import interpolate
import matplotlib.pyplot as plt
from scipy.linalg import cholesky, cho_solve


def get_coords(path):
    with open(path, "r") as file:
        lines = file.readlines()
    coords = []
    for line in lines:
        line = line.strip()
        point = line.split()
        x = float(point[0])
        y = float(point[1])
        coords.append( (x,y) )
    return coords

def multiply_length_by(times, coords):
    new_coords = copy.deepcopy(coords)
    for _ in range(times):
        coords.reverse()
        for c in coords:
            new_coords.append(c)
    return new_coords

def separate_coords(coords):
    x = [p[0] for p in coords]
    y = [p[1] for p in coords]
    return x, y

def plot_scatter(coords, label_): # comes in as (x,y)
    x, y = separate_coords(coords)
    plt.scatter(x,y, label=label_)

def scipy_interpolate( coords ):
    x_points, y_points = separate_coords(coords)

    tck = interpolate.splrep(x_points, y_points)
    results = []
    for (x,y) in coords:
        results.append(interpolate.splev(x, tck))

    diff = []
    for y, r in zip(y_points, results):
        diff.append( abs(y-r) )

    obj_size = sys.getsizeof(tck)
    print("Size of tck object in bytes: %s" % str(obj_size))
    arr_one = tck[0]
    arr_two = tck[1]
    maths = (arr_one.size * arr_one.itemsize) + (arr_two.size * arr_two.itemsize)
    print("Memory size of numpy arrays in bytes: %s" % str(maths))
    return diff, results


# 100 Points 1680 bytes
# 200 Points 3296 bytes
# 300 Points 4912 bytes
# 1000 Points 16224 bytes
# 2000 Points 30768 bytes
# 4000 Points 59856 bytes
# 8000 Points 118032 bytes
# 16000 Points 234384 bytes

def main():
    path = "/Users/tannernorton/Documents/byu/masters/thesis/repos/wind_estimation/runs/run_01_mar_11_2021/agent_1_position.txt"
    coords = get_coords(path)
    # coords = multiply_length_by(144, coords)
    x_ = [(i, p[0]) for i, p in enumerate(coords)]
    y_ = [(i, p[1]) for i, p in enumerate(coords)]

    x_diff, x_results = scipy_interpolate(x_)

    x_axis = [i for i in range(len(x_diff))]
    y_axis = [d for d in x_diff]
    plt.bar(x_axis, y_axis)
    plt.title("X Points")
    plt.show()


    y_diff, y_results = scipy_interpolate(y_)

    x_axis = [i for i in range(len(y_diff))]
    y_axis = [d for d in y_diff]
    plt.bar(x_axis, y_axis)
    plt.title("Y Points")
    plt.show()

    plot_scatter(x_, "X points")
    plot_scatter(y_, "Y points")
    plt.plot(x_results, label="X Results", color='yellow', linewidth=0.5)
    plt.plot(y_results, label="Y Results", color='black', linewidth=0.5)
    plt.legend()
    plt.show()

def get_A(a_size):
    mat = np.random.rand(a_size, a_size)
    return np.matmul(mat, mat.transpose())
def get_y(y_size):
    y = np.random.rand(y_size)
    return y

def get_equiv(A, L):
    LL = np.matmul(L, L.transpose())
    # return np.array_equal(A, LL)
    return np.allclose(A, LL)

def get_inv_equiv(A, L):
    LL = np.matmul(L.transpose(), L)
    # return np.array_equal(A, LL)
    return np.allclose(A, LL)

def chol_main():
    print("Bruh")
    a_size = 5
    y_size = 5
    lower = True
    A = get_A(a_size)
    K_s = get_A(a_size)
    y = get_y(y_size)
    L = cholesky(A, lower=lower)
    cholesky_worked = get_equiv(A, L)
    if cholesky_worked:
        print("LL^T is equal to A")
    else:
        print("LL^T is NOT equal to A")

    inv_A = np.linalg.inv(A)
    inv_L = np.linalg.inv(L)
    inverse_worked = get_inv_equiv(inv_A, inv_L)
    if inverse_worked:
        print("LL^T inverse is equal to A inverse")
    else:
        print("LL^T inverse is NOT equal to A inverse")

    orig_alpha = np.matmul(inv_A, y)
    chol_alpha = cho_solve((L, lower), y)
    alpha_checker = np.allclose(orig_alpha, chol_alpha)
    if alpha_checker:
        print("Chol Solve with y is equal to A inverse times y")
    else:
        print("Chol Solve with y is NOT equal to A inverse times y")

    orig_right_cov = np.matmul( K_s.transpose(), np.matmul(inv_A, K_s))
    v = cho_solve( (L, lower), K_s.transpose() )
    chol_right_cov = np.matmul(K_s, v)
    v_checker = np.allclose(orig_right_cov, chol_right_cov)
    if v_checker:
        print("Chol Solve with v is equal to K_s^T A inverse times K_s")
    else:
        print("Chol Solve with v is NOT equal to K_s^T A inverse times K_s")



if __name__ == '__main__':
    # main()
    chol_main()