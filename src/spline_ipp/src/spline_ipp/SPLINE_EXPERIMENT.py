import time
import random
import numpy as np
import matplotlib.pyplot as plt
from scipy import interpolate

np.random.seed(time.time_ns() % 100)

def generate_first_spline_cp(num_points, start_x, start_y, noise=2):
    xi = [random.uniform(-1, 1) for x in range(num_points)]
    yi = [random.uniform(-1, 1) for x in range(num_points)]
    xi[0] = start_x
    yi[0] = start_y

    return [xi, yi]

def add_spline_cp(first_spline, num_points, noise=2):
    first_spline_x, first_spline_y = first_spline
    xi = [random.uniform(-1, 1) for x in range(num_points)]
    yi = [random.uniform(-1, 1) for x in range(num_points)]

    xi[0] = first_spline_x[-1]
    xi[1] = 2*xi[0] - first_spline_x[-2]

    yi[0] = first_spline_y[-1]
    yi[1] = 2*yi[0] - first_spline_y[-2]

    return [xi, yi]

def generate_spline(cp, t0, tf):
    cp_x, cp_y = cp
    control_points = [(cp_x[i], cp_y[i]) for i in range(0, len(cp_x))]
    l = len(control_points)
    t = np.linspace(t0, tf, l-2, endpoint=True)
    t = np.append([t0, t0, t0], t)
    t = np.append(t, [tf, tf, tf])

    spline = interpolate.BSpline(t, control_points, 3) # cubic spline

    return spline

def plot_spline(spl,num_points, color):
    t0 = spl.t[0]
    tf = spl.t[-1]
    t = np.linspace(t0, tf, num_points, endpoint=True)
    x = spl(t)[:,0]
    y = spl(t)[:,1]
    plt.plot(x,y, color)
    # plt.scatter(x,y,)
    # control_points = spl.c
    # print(control_points)
    # plt.plot(control_points[:, 0], control_points[:, 1], color + '--', label='Control polygon', marker='o')

def generate_multiple(num, start_x=1, start_y=-1):
    if num < 1:
        num = 1

    spline_list = []
    cp_x_list = []
    cp_y_list = []

    colors = ['g', 'b', 'r']

    while (True):
        cp_prev = generate_first_spline_cp(4, start_x, start_y)
        spl_prev = generate_spline(cp_prev, 0, 20)
        spline_list.append(spl_prev)
        cp_x_list.append(cp_prev[0])
        cp_y_list.append(cp_prev[1])

        for i in range(num - 1):
            cp_current = add_spline_cp(cp_prev, 4)
            spl_current = generate_spline(cp_current, 0, 20)
            spline_list.append(spl_current)
            cp_x_list.append(cp_current[0])
            cp_y_list.append(cp_current[1])
            cp_prev = cp_current
            spl_prev = spl_current

        for spl, i in zip(spline_list, [i for i in range(len(spline_list))]):
            plot_spline(spl, 500, colors[i % len(colors)])
        
        plt.show()

        user_approval = input("Is this spline ok ('yes' to accept): ")
        if (user_approval == 'yes'):
            return cp_x_list, cp_y_list, spline_list
        else:
            spline_list.clear()
            cp_x_list.clear()
            cp_y_list.clear()

if __name__ == "__main__":
    generate_multiple(3)