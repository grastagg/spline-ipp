import time
import datetime
import random
import math
import numpy as np
import matplotlib.pyplot as plt
from scipy import interpolate

np.random.seed(time.time_ns() % 100)

max_north = 1.5
min_north = -1.5
max_east = 1.5
min_east = -1.5

spline_time = 40

def test_spline_max_speed(control_points):
        spline = generate_spline(control_points, 0, spline_time)
        x_derivative = spline.derivative(1)(np.linspace(0, spline_time, 40))[:,0]
        x_2derivative = spline.derivative(2)(np.linspace(0, spline_time, 40))[:,0]
        y_derivative = spline.derivative(1)(np.linspace(0, spline_time, 40))[:,1]
        y_2derivative = spline.derivative(2)(np.linspace(0, spline_time, 40))[:,1]
        max_velocity = np.sqrt(np.square(x_derivative) + np.square(y_derivative))
        max_velocity_compare = np.amax(max_velocity)
        min_velocity_compare = np.amin(max_velocity)

        if (max_velocity_compare > 0.2) and (min_velocity_compare < 0.05):
            print("random spline does not match linear constraints...", datetime.datetime.now().strftime("%H:%M:%S"))
            print("max velocity", max_velocity_compare)
            print("min velocity", min_velocity_compare)
            return False
        else:
            f_num = (np.multiply(x_derivative, y_2derivative) - np.multiply(y_derivative, x_2derivative))
            g_den = (np.square(x_derivative) + np.square(y_derivative))
            u = f_num / g_den
            if (np.amax(np.abs(u))) > 0.25:
                print("random spline does not match angular constraints...", datetime.datetime.now().strftime("%H:%M:%S"))
                print("Max Turn Rate:", np.amax(u))
                return False
            else:
                print("Max Velocity: ", max_velocity_compare)
                print("Max Turn Rate:", np.amax(u))
                return True

def generate_first_spline_cp(num_points, start_x, start_y, x_orient, y_orient, z, w, noise=2):
    
    satisfactory_spline_cp = False
    xi = None
    yi = None

    while not satisfactory_spline_cp:
        xi = [random.uniform(min_east, max_east) for x in range(num_points)]
        yi = [random.uniform(min_north, max_north) for x in range(num_points)]
        xi[0] = start_x
        yi[0] = start_y
        # xi[1] = start_x
        # yi[1] = start_y

        yaw = euler_from_quaternion(x_orient, y_orient, z, w)[2]
        xi[1] = start_x + 0.2*np.cos(yaw)
        yi[1] = start_y + 0.2*np.sin(yaw)
        # xi[2] = start_x + 0.2*np.cos(yaw)
        # yi[2] = start_y + 0.2*np.sin(yaw)

        satisfactory_spline_cp = test_spline_max_speed([xi, yi])

    return [xi, yi]

def add_spline_cp(first_spline, num_points, noise=2):

    satisfactory_spline_cp = False
    xi = None
    yi = None

    while not satisfactory_spline_cp:

        first_spline_x, first_spline_y = first_spline
        xi = [random.uniform(min_east, max_east) for x in range(num_points)]
        yi = [random.uniform(min_north, max_north) for x in range(num_points)]

        xi[0] = first_spline_x[-1]
        xi[1] = 2*xi[0] - first_spline_x[-2]

        yi[0] = first_spline_y[-1]
        yi[1] = 2*yi[0] - first_spline_y[-2]

        satisfactory_spline_cp = test_spline_max_speed([xi, yi])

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
    # plt.axes().set_aspect('equal')
    # plt.scatter(x,y,)
    control_points = spl.c
    print(control_points)
    plt.plot(control_points[:, 0], control_points[:, 1], color + '--', label='Control polygon', marker='o')
    plt.plot(control_points[0,0], control_points[0, 1], color='red', marker='*')

def generate_multiple(num, start_x=1, start_y=-1, x_orient=0, y_orient=0, z=0, w=0):
    if num < 1:
        num = 1

    spline_list = []
    cp_x_list = []
    cp_y_list = []

    colors = ['g', 'b', 'r']

    while (True):
        cp_prev = generate_first_spline_cp(8, start_x, start_y, x_orient, y_orient, z, w)
        spl_prev = generate_spline(cp_prev, 0, spline_time)
        spline_list.append(spl_prev)
        cp_x_list.append(cp_prev[0])
        cp_y_list.append(cp_prev[1])

        for i in range(num - 1):
            cp_current = add_spline_cp(cp_prev, 4)
            spl_current = generate_spline(cp_current, 0, spline_time)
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

def euler_from_quaternion(x, y, z, w):
        """
        Convert a quaternion into euler angles (roll, pitch, yaw)
        roll is rotation around x in radians (counterclockwise)
        pitch is rotation around y in radians (counterclockwise)
        yaw is rotation around z in radians (counterclockwise)
        """
        t0 = +2.0 * (w * x + y * z)
        t1 = +1.0 - 2.0 * (x * x + y * y)
        roll_x = math.atan2(t0, t1)
     
        t2 = +2.0 * (w * y - z * x)
        t2 = +1.0 if t2 > +1.0 else t2
        t2 = -1.0 if t2 < -1.0 else t2
        pitch_y = math.asin(t2)
     
        t3 = +2.0 * (w * z + x * y)
        t4 = +1.0 - 2.0 * (y * y + z * z)
        yaw_z = math.atan2(t3, t4)
     
        return roll_x, pitch_y, yaw_z # in radians

if __name__ == "__main__":
    generate_multiple(2)
