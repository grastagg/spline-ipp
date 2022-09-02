from cProfile import label
import math
import time
import matplotlib
import numpy as np
import seaborn as sns
import matplotlib as mpl
import matplotlib.collections
import matplotlib.pyplot as plt
from utils import get_spaced_X_Y
from matplotlib.lines import Line2D
from scipy.signal import savgol_filter
import matplotlib.animation as animation
from matplotlib.patches import Rectangle
from itertools import product, combinations
from ode import get_beta, get_estimated_beta, get_beta_wrapper
from matplotlib.patches import Circle, PathPatch
from mpl_toolkits.mplot3d import Axes3D
import mpl_toolkits.mplot3d.art3d as art3d
import matplotlib.cm as cm
from matplotlib.patches import Patch
from matplotlib.colors import LinearSegmentedColormap

cm_data = [[0.2422, 0.1504, 0.6603],
[0.2444, 0.1534, 0.6728],
[0.2464, 0.1569, 0.6847],
[0.2484, 0.1607, 0.6961],
[0.2503, 0.1648, 0.7071],
[0.2522, 0.1689, 0.7179],
[0.254, 0.1732, 0.7286],
[0.2558, 0.1773, 0.7393],
[0.2576, 0.1814, 0.7501],
[0.2594, 0.1854, 0.761],
[0.2611, 0.1893, 0.7719],
[0.2628, 0.1932, 0.7828],
[0.2645, 0.1972, 0.7937],
[0.2661, 0.2011, 0.8043],
[0.2676, 0.2052, 0.8148],
[0.2691, 0.2094, 0.8249],
[0.2704, 0.2138, 0.8346],
[0.2717, 0.2184, 0.8439],
[0.2729, 0.2231, 0.8528],
[0.274, 0.228, 0.8612],
[0.2749, 0.233, 0.8692],
[0.2758, 0.2382, 0.8767],
[0.2766, 0.2435, 0.884],
[0.2774, 0.2489, 0.8908],
[0.2781, 0.2543, 0.8973],
[0.2788, 0.2598, 0.9035],
[0.2794, 0.2653, 0.9094],
[0.2798, 0.2708, 0.915],
[0.2802, 0.2764, 0.9204],
[0.2806, 0.2819, 0.9255],
[0.2809, 0.2875, 0.9305],
[0.2811, 0.293, 0.9352],
[0.2813, 0.2985, 0.9397],
[0.2814, 0.304, 0.9441],
[0.2814, 0.3095, 0.9483],
[0.2813, 0.315, 0.9524],
[0.2811, 0.3204, 0.9563],
[0.2809, 0.3259, 0.96],
[0.2807, 0.3313, 0.9636],
[0.2803, 0.3367, 0.967],
[0.2798, 0.3421, 0.9702],
[0.2791, 0.3475, 0.9733],
[0.2784, 0.3529, 0.9763],
[0.2776, 0.3583, 0.9791],
[0.2766, 0.3638, 0.9817],
[0.2754, 0.3693, 0.984],
[0.2741, 0.3748, 0.9862],
[0.2726, 0.3804, 0.9881],
[0.271, 0.386, 0.9898],
[0.2691, 0.3916, 0.9912],
[0.267, 0.3973, 0.9924],
[0.2647, 0.403, 0.9935],
[0.2621, 0.4088, 0.9946],
[0.2591, 0.4145, 0.9955],
[0.2556, 0.4203, 0.9965],
[0.2517, 0.4261, 0.9974],
[0.2473, 0.4319, 0.9983],
[0.2424, 0.4378, 0.9991],
[0.2369, 0.4437, 0.9996],
[0.2311, 0.4497, 0.9995],
[0.225, 0.4559, 0.9985],
[0.2189, 0.462, 0.9968],
[0.2128, 0.4682, 0.9948],
[0.2066, 0.4743, 0.9926],
[0.2006, 0.4803, 0.9906],
[0.195, 0.4861, 0.9887],
[0.1903, 0.4919, 0.9867],
[0.1869, 0.4975, 0.9844],
[0.1847, 0.503, 0.9819],
[0.1831, 0.5084, 0.9793],
[0.1818, 0.5138, 0.9766],
[0.1806, 0.5191, 0.9738],
[0.1795, 0.5244, 0.9709],
[0.1785, 0.5296, 0.9677],
[0.1778, 0.5349, 0.9641],
[0.1773, 0.5401, 0.9602],
[0.1768, 0.5452, 0.956],
[0.1764, 0.5504, 0.9516],
[0.1755, 0.5554, 0.9473],
[0.174, 0.5605, 0.9432],
[0.1716, 0.5655, 0.9393],
[0.1686, 0.5705, 0.9357],
[0.1649, 0.5755, 0.9323],
[0.161, 0.5805, 0.9289],
[0.1573, 0.5854, 0.9254],
[0.154, 0.5902, 0.9218],
[0.1513, 0.595, 0.9182],
[0.1492, 0.5997, 0.9147],
[0.1475, 0.6043, 0.9113],
[0.1461, 0.6089, 0.908],
[0.1446, 0.6135, 0.905],
[0.1429, 0.618, 0.9022],
[0.1408, 0.6226, 0.8998],
[0.1383, 0.6272, 0.8975],
[0.1354, 0.6317, 0.8953],
[0.1321, 0.6363, 0.8932],
[0.1288, 0.6408, 0.891],
[0.1253, 0.6453, 0.8887],
[0.1219, 0.6497, 0.8862],
[0.1185, 0.6541, 0.8834],
[0.1152, 0.6584, 0.8804],
[0.1119, 0.6627, 0.877],
[0.1085, 0.6669, 0.8734],
[0.1048, 0.671, 0.8695],
[0.1009, 0.675, 0.8653],
[0.0964, 0.6789, 0.8609],
[0.0914, 0.6828, 0.8562],
[0.0855, 0.6865, 0.8513],
[0.0789, 0.6902, 0.8462],
[0.0713, 0.6938, 0.8409],
[0.0628, 0.6972, 0.8355],
[0.0535, 0.7006, 0.8299],
[0.0433, 0.7039, 0.8242],
[0.0328, 0.7071, 0.8183],
[0.0234, 0.7103, 0.8124],
[0.0155, 0.7133, 0.8064],
[0.0091, 0.7163, 0.8003],
[0.0046, 0.7192, 0.7941],
[0.0019, 0.722, 0.7878],
[0.0009, 0.7248, 0.7815],
[0.0018, 0.7275, 0.7752],
[0.0046, 0.7301, 0.7688],
[0.0094, 0.7327, 0.7623],
[0.0162, 0.7352, 0.7558],
[0.0253, 0.7376, 0.7492],
[0.0369, 0.74, 0.7426],
[0.0504, 0.7423, 0.7359],
[0.0638, 0.7446, 0.7292],
[0.077, 0.7468, 0.7224],
[0.0899, 0.7489, 0.7156],
[0.1023, 0.751, 0.7088],
[0.1141, 0.7531, 0.7019],
[0.1252, 0.7552, 0.695],
[0.1354, 0.7572, 0.6881],
[0.1448, 0.7593, 0.6812],
[0.1532, 0.7614, 0.6741],
[0.1609, 0.7635, 0.6671],
[0.1678, 0.7656, 0.6599],
[0.1741, 0.7678, 0.6527],
[0.1799, 0.7699, 0.6454],
[0.1853, 0.7721, 0.6379],
[0.1905, 0.7743, 0.6303],
[0.1954, 0.7765, 0.6225],
[0.2003, 0.7787, 0.6146],
[0.2061, 0.7808, 0.6065],
[0.2118, 0.7828, 0.5983],
[0.2178, 0.7849, 0.5899],
[0.2244, 0.7869, 0.5813],
[0.2318, 0.7887, 0.5725],
[0.2401, 0.7905, 0.5636],
[0.2491, 0.7922, 0.5546],
[0.2589, 0.7937, 0.5454],
[0.2695, 0.7951, 0.536],
[0.2809, 0.7964, 0.5266],
[0.2929, 0.7975, 0.517],
[0.3052, 0.7985, 0.5074],
[0.3176, 0.7994, 0.4975],
[0.3301, 0.8002, 0.4876],
[0.3424, 0.8009, 0.4774],
[0.3548, 0.8016, 0.4669],
[0.3671, 0.8021, 0.4563],
[0.3795, 0.8026, 0.4454],
[0.3921, 0.8029, 0.4344],
[0.405, 0.8031, 0.4233],
[0.4184, 0.803, 0.4122],
[0.4322, 0.8028, 0.4013],
[0.4463, 0.8024, 0.3904],
[0.4608, 0.8018, 0.3797],
[0.4753, 0.8011, 0.3691],
[0.4899, 0.8002, 0.3586],
[0.5044, 0.7993, 0.348],
[0.5187, 0.7982, 0.3374],
[0.5329, 0.797, 0.3267],
[0.547, 0.7957, 0.3159],
[0.5609, 0.7943, 0.305],
[0.5748, 0.7929, 0.2941],
[0.5886, 0.7913, 0.2833],
[0.6024, 0.7896, 0.2726],
[0.6161, 0.7878, 0.2622],
[0.6297, 0.7859, 0.2521],
[0.6433, 0.7839, 0.2423],
[0.6567, 0.7818, 0.2329],
[0.6701, 0.7796, 0.2239],
[0.6833, 0.7773, 0.2155],
[0.6963, 0.775, 0.2075],
[0.7091, 0.7727, 0.1998],
[0.7218, 0.7703, 0.1924],
[0.7344, 0.7679, 0.1852],
[0.7468, 0.7654, 0.1782],
[0.759, 0.7629, 0.1717],
[0.771, 0.7604, 0.1658],
[0.7829, 0.7579, 0.1608],
[0.7945, 0.7554, 0.157],
[0.806, 0.7529, 0.1546],
[0.8172, 0.7505, 0.1535],
[0.8281, 0.7481, 0.1536],
[0.8389, 0.7457, 0.1546],
[0.8495, 0.7435, 0.1564],
[0.86, 0.7413, 0.1587],
[0.8703, 0.7392, 0.1615],
[0.8804, 0.7372, 0.165],
[0.8903, 0.7353, 0.1695],
[0.9, 0.7336, 0.1749],
[0.9093, 0.7321, 0.1815],
[0.9184, 0.7308, 0.189],
[0.9272, 0.7298, 0.1973],
[0.9357, 0.729, 0.2061],
[0.944, 0.7285, 0.2151],
[0.9523, 0.7284, 0.2237],
[0.9606, 0.7285, 0.2312],
[0.9689, 0.7292, 0.2373],
[0.977, 0.7304, 0.2418],
[0.9842, 0.733, 0.2446],
[0.99, 0.7365, 0.2429],
[0.9946, 0.7407, 0.2394],
[0.9966, 0.7458, 0.2351],
[0.9971, 0.7513, 0.2309],
[0.9972, 0.7569, 0.2267],
[0.9971, 0.7626, 0.2224],
[0.9969, 0.7683, 0.2181],
[0.9966, 0.774, 0.2138],
[0.9962, 0.7798, 0.2095],
[0.9957, 0.7856, 0.2053],
[0.9949, 0.7915, 0.2012],
[0.9938, 0.7974, 0.1974],
[0.9923, 0.8034, 0.1939],
[0.9906, 0.8095, 0.1906],
[0.9885, 0.8156, 0.1875],
[0.9861, 0.8218, 0.1846],
[0.9835, 0.828, 0.1817],
[0.9807, 0.8342, 0.1787],
[0.9778, 0.8404, 0.1757],
[0.9748, 0.8467, 0.1726],
[0.972, 0.8529, 0.1695],
[0.9694, 0.8591, 0.1665],
[0.9671, 0.8654, 0.1636],
[0.9651, 0.8716, 0.1608],
[0.9634, 0.8778, 0.1582],
[0.9619, 0.884, 0.1557],
[0.9608, 0.8902, 0.1532],
[0.9601, 0.8963, 0.1507],
[0.9596, 0.9023, 0.148],
[0.9595, 0.9084, 0.145],
[0.9597, 0.9143, 0.1418],
[0.9601, 0.9203, 0.1382],
[0.9608, 0.9262, 0.1344],
[0.9618, 0.932, 0.1304],
[0.9629, 0.9379, 0.1261],
[0.9642, 0.9437, 0.1216],
[0.9657, 0.9494, 0.1168],
[0.9674, 0.9552, 0.1116],
[0.9692, 0.9609, 0.1061],
[0.9711, 0.9667, 0.1001],
[0.973, 0.9724, 0.0938],
[0.9749, 0.9782, 0.0872],
[0.9769, 0.9839, 0.0805]]

parula_map = LinearSegmentedColormap.from_list('parula', cm_data)

def plot_level_set_error(percent_correct_list,labels_list,file):
    plt.figure()
    for j in range(len(percent_correct_list)):
        t = np.linspace(1,len(percent_correct_list[j]),len(percent_correct_list[j]))
        plt.plot(t,percent_correct_list[j],label = labels_list[j])
    
    
    plt.legend()
    plt.title("Percent Correct")
    # plt.show()
    plt.savefig(file)


def plot_MSE(mse,past_MSE):
    t = np.linspace(1,len(mse),len(mse))
    t_past = np.linspace(1, len(past_MSE), len(past_MSE))
    plt.figure()
    plt.plot(t,mse)
    plt.plot(t_past,past_MSE,label="Spline")
    plt.legend()
    plt.show()

def plot_path_planning(sparse_model,agents,p,file,i,path_planners,plot_plume = False,waypoints = None):
    num_points = 20
    [X, Y] = get_spaced_X_Y(p)
    # print(sparse_model.cov.diagonal())
    fig,ax = plt.subplots()
    ax.set_aspect('equal', adjustable='box')
    if plot_plume:
        plt_plume = np.array(sparse_model.dec_means).reshape((p['n_2'],p['n_2']))
        c = plt.pcolormesh(X, Y, plt_plume, cmap=parula_map)
        plt.colorbar(c)

    else:
        plt_cov = sparse_model.dec_cov.diagonal().reshape((p['n_2'],p['n_2']))
        c = plt.pcolormesh(X,Y,plt_cov,cmap=parula_map)
        plt.colorbar(c)

    colors = ['blue','green', 'red', 'cyan', 'magenta', 'yellow', 'black', 'white','lime','coral']

    ##plot spline
    if not p['lawn_mower'] and not p['greedy']:
        for k in range(len(path_planners)):
            if not waypoints is None:
                plt.scatter(path_planners[k].waypoints[path_planners[k].current_waypoint][0],
                            path_planners[k].waypoints[path_planners[k].current_waypoint ][1],
                            c = colors[k],marker='*',s = 200,zorder=100)
            # plt.scatter(path_planners[k].waypoints[:,0],
            #             path_planners[k].waypoints[:,1],
            #             c=colors[k], marker='*', s=200, zorder=100)
            t0 = path_planners[k].spline.t[0]
            tf = path_planners[k].spline.t[-1]
            t = np.linspace(t0, tf, num_points, endpoint=True)
            x = path_planners[k].spline(t)[:, 0]
            y = path_planners[k].spline(t)[:, 1]
            plt.plot(x, y, c=colors[k])
            # plt.scatter(x, y, c=colors[k])
            control_points = path_planners[k].spline.c
            plt.plot(control_points[:, 0], control_points[:, 1], 'k--', label='Control polygon', marker='o',
                     markerfacecolor='r')
            plt.xlabel("East(m)")
            plt.ylabel("North(m)")
            plt.title("B-Spline Path Planning")

            # plt.plot(np.array(path_planners[k].waypoints)[:, 0], np.array(path_planners[k].waypoints)[:, 1], c=colors[k])


    handle = []
    for j in range(len(agents)):
        # print("plotting agent ",j)
        # if i > num_points:
        #     points = np.array(agents[j].all_r)
        #     plt.scatter(points[-num_points:, 0], points[-num_points:, 1],c = "g")
        # else:
        #     points = np.array(agents[j].all_r)
        #     plt.scatter(points[:,0],points[:,1],c = "g")

        # print("y_0",p['y_0'])
        x = p['y_0'][2*j]
        y = p['y_0'][2*j + 1]
        # print("at (",x,y,")")
        circle = Circle((x,y),radius = 1,fill = False,color = colors[j])
        handle.append(circle)
        ax.add_patch(circle)

        h = p['y_0'][len(p['y_0']) - p['num_part'] + j]
        # print("heading",h)
        x_end = x + 2 * np.cos(h)
        y_end = y + 2 * np.sin(h)
        line = Line2D(np.array([x, x_end]), np.array([y, y_end]), color=colors[j])
        ax.add_patch(line)
        handle.append(line)
        if p['lawn_mower']:
            plt.scatter(agents[j].current_target[0],agents[j].current_target[1],zorder=1000,color = colors[j])

    plt.savefig(file)
    plt.clf()
    plt.cla()
    plt.close()
    



def plot_path_planning_level_sets(level_set,path_planners,agents,p,file):
    num_points = 20
    
    [X, Y] = get_spaced_X_Y(p)
    fig,ax = plt.subplots()
    ax.set_aspect('equal', adjustable='box')
    plt.scatter(0,0,color = 'blue' , label = 'L',marker='s')
    plt.scatter(0,0,color = 'red',label = 'H',marker='s')
    plt_level_sets = np.array(level_set.level_set).reshape((p['n_2'], p['n_2']))
    c = plt.pcolormesh(X, Y, plt_level_sets,vmin=0,vmax=1,cmap="bwr")
    # c = plt.contour(X, Y, plt_level_sets,vmin=0,vmax=1,cmap="PiYG")
    # plt.colorbar(c)

    colors = ['blue','green', 'red', 'cyan', 'magenta', 'yellow', 'black', 'white','lime','coral']

    ##plot spline
    if False:#p['spline_ipp']:
        for k in range(len(path_planners.path_planners)):
            t0 = path_planners.path_planners[k].spline.t[0]
            tf = path_planners.path_planners[k].spline.t[-1]
            t = np.linspace(t0, tf, num_points, endpoint=True)
            x = path_planners.path_planners[k].spline(t)[:, 0]
            y = path_planners.path_planners[k].spline(t)[:, 1]
            plt.plot(x, y, c=colors[k])
            # plt.scatter(x, y, c=colors[k])
            control_points = path_planners.path_planners[k].spline.c
            plt.plot(control_points[:, 0], control_points[:, 1], 'k--', label='Control polygon', marker='o',
                     markerfacecolor='r')
            plt.xlabel("East(m)")
            plt.ylabel("North(m)")
            plt.title("B-Spline Path Planning")

            # plt.plot(np.array(path_planners[k].waypoints)[:, 0], np.array(path_planners[k].waypoints)[:, 1], c=colors[k])

    for i,agent in enumerate(agents):
        arr = np.array(agent.all_r)
        if i ==0:
            plt.scatter(arr[:,0],arr[:,1], color = 'green' , marker = '+', zorder = 3,label = 'measurments')
        else:
            plt.scatter(arr[:,0],arr[:,1], color = 'green' , marker = '+', zorder = 3)
        path_arr = np.array(agent.past_path)
        plt.plot(path_arr[:,0],path_arr[:,1])
    # handle = []
    # for j in range(len(agents)):
    #     x = p['y_0'][2*j]
    #     y = p['y_0'][2*j + 1]
    #     circle = Circle((x,y),radius = 1,fill = False,color = colors[j])
    #     handle.append(circle)
    #     ax.add_patch(circle)

    #     h = p['y_0'][len(p['y_0']) - p['num_part'] + j]
    #     x_end = x + 2 * np.cos(h)
    #     y_end = y + 2 * np.sin(h)
    #     line = Line2D(np.array([x, x_end]), np.array([y, y_end]), color=colors[j])
    #     ax.add_patch(line)
    #     handle.append(line)
    #     if p['lawn_mower'] or p['greedy']:
    #         plt.scatter(path_planners[j].waypoint[0], path_planners[j].waypoint[1],zorder=1000,color = colors[j])
    plt.legend(facecolor='white', framealpha=1,frameon=True)
    plt.xlabel("East (m)")
    plt.ylabel("North (m)")
    plt.title("Level Set Estimation")
    plt.savefig(file)
    plt.clf()
    plt.cla()
    plt.close()


def plot_flow_field_info( r, est_X, est_Y, wind_var, est_X_res, est_Y_res, wind_var_res, p, a_r_close, a_i_close, type_ ):
    bound = p['boundary']
    [X, Y] = get_spaced_X_Y(p)
    beta = get_beta( X + Y * 1j, bound, p ).reshape(X.shape)
    q_len = 7
    U = q_len * beta.real + 0 * X
    V = q_len * beta.imag + 0 * Y

    # if p['counter_'] > 3:
    #     cov_heatmap(wind_var, type_, p)

    #--------------Non-Parametric Version--------------
    if 'numpy' in str(type(est_X)):
        non_param_err = non_parametric_plots(X, Y, U, V, est_X, est_Y, r, beta, wind_var, p, type_)
        semi_param_err = semi_parametric_plots(X, Y, U, V, est_X_res, est_Y_res, a_r_close, a_i_close, beta, wind_var_res, r, p, type_)
    else:
        non_param_err = 147
        semi_param_err = 147

    # #--------------Semi-Parametric Version-------------
    # semi_param_err = semi_parametric_plots(X, Y, U, V, est_X_res, est_Y_res, a_r_close, a_i_close, beta, wind_var_res, r, p)

    #--------------Parametric Version------------------
    param_err = parametric_plots( X, Y, U, V, a_r_close, a_i_close, beta, r, p, type_, wind_var)

    return non_param_err, semi_param_err, param_err

def cov_heatmap(cov, type_, p):
    # /Users/tannernorton/Documents/byu/masters/thesis/repos/wind_estimation/images/cov_imgs
    # plt.figure(figsize=(10, 10))
    # sns.set(font_scale=1.5)
    # hm = sns.heatmap( cov, cbar=True, annot=True, square=True, fmt='.2f', annot_kws={'size': 12} )
    title_ = 'Covariance Matrix for ' + type_ + ' ' + str(p['counter_'])
    # plt.title(title_) # Central, Agent 0, Agent 1
    # plt.tight_layout()
    # plt.show()
    d = np.diag(cov)
    d_shape = d.reshape(p['flow_x'].shape)

    plt.pcolor(p['flow_x'][0, :], p['flow_y'][:, 0], d_shape, shading='auto')  # , vmax=.25)

    plt.title(title_)
    plt.colorbar()

    plt.xlabel('East (m)')
    plt.ylabel('North (m)')
    if type_ == 'Central':
        name = '/Users/tannernorton/Documents/byu/masters/thesis/repos/wind_estimation/images/cov_imgs/Central/' + str(p['counter_'])
        plt.savefig(name)
    elif type_ == 'Agent 0':
        name = '/Users/tannernorton/Documents/byu/masters/thesis/repos/wind_estimation/images/cov_imgs/Agent_0/' + str(p['counter_'])
        plt.savefig(name)
    else:
        name = '/Users/tannernorton/Documents/byu/masters/thesis/repos/wind_estimation/images/cov_imgs/Agent_1/' + str(p['counter_'])
        plt.savefig(name)
    plt.clf()

def non_parametric_plots( X, Y, U, V, est_X, est_Y, r, beta, wind_var, p, type_ ):
    wind_scalar = 2
    X_ = p['wind_field_measures'][:, 0]
    Y_ = p['wind_field_measures'][:, 1]
    U_ = wind_scalar * p['wind_field_measures'][:, 2]
    V_ = wind_scalar * p['wind_field_measures'][:, 3]
    p['title_'] = "Non-Parametric Field Estimate " + type_

    typ = type_ + ' Non'
    if 'complex' in str(type(r)):
        quiver_plot(X, Y, U, V, X_, Y_, U_, V_, wind_scalar * est_X, wind_scalar * est_Y, np.asarray([r]), p, p['want'][:,0], p['want'][:,1], wind_var, typ)
    else:
        quiver_plot(X, Y, U, V, X_, Y_, U_, V_, wind_scalar * est_X, wind_scalar * est_Y, r, p, p['want'][:,0], p['want'][:,1], wind_var, typ)

    wind_est = est_X + 1j * est_Y
    wind_est_2 = wind_est.reshape(X.shape)
    data = np.abs(beta - wind_est_2)
    t = "Non-Parametric Error " + type_
    non_param_err = error_plot(X, Y, data, t, p)

    t = 'GPR Estimated Field Variance for Non-Parametric ' + type_
    wind_var_plot(wind_var, p, t)

    return non_param_err

def semi_parametric_plots( X, Y, U, V, est_X_res, est_Y_res, a_r_close, a_i_close, beta, wind_var_res, r, p, type_ ):
    if 'complex' in str(type(r)):
        return 99999
    bound = p['boundary']
    t = 'GPR Estimated Field Variance for Semi-Parametric ' + type_
    wind_var_plot(wind_var_res, p, t)

    wr = p['wind_field_measures_res']
    f_params_points = (get_estimated_beta(wr[:, 0] + wr[:, 1] * 1j, a_r_close, bound) +
                       get_estimated_beta(wr[:, 0] + wr[:, 1] * 1j, a_i_close, bound) * 1j)
    X_, Y_ = wr[:, 0], wr[:, 1]
    U_ = (wr[:, 2] + f_params_points.real)
    V_ = (wr[:, 3] + f_params_points.imag)
    f_param = (get_estimated_beta(p['want'][:, 0] + p['want'][:, 1] * 1j, a_r_close, bound) +
               get_estimated_beta(p['want'][:, 0] + p['want'][:, 1] * 1j, a_i_close, bound) * 1j).transpose()
    est_x_slot = (est_X_res + f_param[:].real)
    est_y_slot = (est_Y_res + f_param[:].imag)
    p['title_'] = "Semi-Parametric Field Estimate " + type_
    type_ = "Semi-Parametric Field Estimate " + type_

    quiver_plot(X, Y, U, V, X_, Y_, U_, V_, est_x_slot, est_y_slot, r, p, p['want'][:,0], p['want'][:,1], wind_var_res, type_)

    wind_est = est_X_res + 1j * est_Y_res
    wind_est_err = wind_est.reshape(X.shape)
    r_in = X + Y * 1j
    f_param_2 = (get_estimated_beta(r_in, a_r_close, bound) + get_estimated_beta(r_in, a_i_close, bound) * 1j)
    wind_param = wind_est_err + f_param_2
    data = np.abs(beta - wind_param)
    t = "Semi-Parametric Error " + type_
    semi_param_err = error_plot(X, Y, data, t, p)

    return semi_param_err


def parametric_plots( X, Y, U, V, a_r_close, a_i_close, beta, r, p, type_, cov):
    wind_scalar = 2
    q_len = 7
    r_in = X + Y * 1j
    bound = p['boundary']
    beta_2 = ( get_estimated_beta( r_in, a_r_close, bound ) + get_estimated_beta( r_in, a_i_close, bound) * 1j)
    data = np.abs(beta - beta_2)

    t = "Parametric Error " + type_
    param_err = error_plot( X, Y, data, t , p )
    if 'complex' in str(type(r)):
        return param_err

    p['title_'] = "Parametric Field Estimate " + type_
    X_ = p['wind_field_measures'][:,0]
    Y_ = p['wind_field_measures'][:,1]
    U_ = wind_scalar * p['wind_field_measures'][:,2]
    V_ = wind_scalar * p['wind_field_measures'][:, 3]
    est_X_slot = q_len * beta_2.real
    est_Y_slot = q_len * beta_2.imag
    quiver_plot(X, Y, U, V, X_, Y_, U_, V_, est_X_slot, est_Y_slot, r, p, X[1,:], Y[:,1], cov, type_)

    return param_err

def wind_var_plot( wind_var, p, title_, inducing_points=None, sampled_points=None ):
    d = np.diag( wind_var )
    d_shape = d.reshape(p['flow_x'].shape)

    plt.pcolor(p['flow_x'][0,:], p['flow_y'][:,0], d_shape, shading='auto', cmap=plt.cm.plasma)#, vmax=.25)

    plt.title(title_)
    plt.colorbar()

    if sampled_points is not None:
        x_r = sampled_points[0]
        x_i = sampled_points[1]
        plt.scatter(x_r, x_i, label='Sampled Points', c='white', linewidths=.25)

    if inducing_points is not None:
        x_ur = inducing_points[0]
        x_ui = inducing_points[1]
        plt.scatter(x_ur, x_ui, label='Inducing variables', c='cyan')

    plt.xlabel('East (m)')
    plt.ylabel('North (m)')

    if p['save_plots']:
        if 'Semi-Sparse' in title_:
            name_ = p['runs_dir'] + p['run_name'] + '/Central/Semi_Sparse/Heat/' + str(p['counter_']) + '.png'
        elif 'Sparse' in title_:
            name_ = p['runs_dir'] + p['run_name'] + '/Central/Sparse/Heat/' + str(p['counter_']) + '.png'
        elif 'Semi' in title_:
            name_ = p['runs_dir'] + p['run_name'] + '/Central/Semi/Heat/' + str(p['counter_']) + '.png'
        else:
            name_ = p['runs_dir'] + p['run_name'] + '/Central/Non/Heat/' + str(p['counter_']) + '.png'
        plt.savefig(name_)

    if p['show_plots']:
        plt.show()
    plt.clf()

def error_plot( X, Y, data, title_, p ):
    plt.pcolor( X, Y, data, shading='auto')#, vmax=.25 )

    plt.title(title_)
    plt.colorbar()

    plt.xlabel('East (m)')
    plt.ylabel('North (m)')

    if p['save_plots']:
        if 'Non' in title_:
            if 'Central' in title_:
                name_ = p['runs_dir'] + p['run_name'] + '/Central/Non/Error/' + str(p['counter_']) + '.png'
                plt.savefig(name_)

    if p['show_plots']:
        plt.show()
    plt.clf()
    return np.sum(data)



def quiver_plot(X, Y, U, V, X_, Y_, U_, V_, est_x_slot, est_y_slot, r, p, true_x, true_y, cov, type_):
    # q_len = 7
    wind_scalar = 2
    fig, ax = plt.subplots()
    t = p['title_'] + ' ' + str(p['counter_'])
    plt.title(t)
    plt.quiver(X, Y, U, V, color='grey', pivot='tip')  # , scale=wind_scalar)
    # plt.quiver(X_, Y_, U_, V_, color='lime', scale=4) # the semi parametric needs scale to be 1 to look right
    Qv = ax.quiver( true_x, true_y, est_x_slot, est_y_slot, color='blue', pivot='tip')#, scale=wind_scalar)

    for i in range( r.shape[0] ):
        plt.plot( r.real[i], r.imag[i], color='white', marker='o', markeredgecolor='red', markeredgewidth=2, markersize=12)

    # Those two plot commands I have skipped --- problem?????
    x_tips = []
    y_tips = []
    for i in range(true_x.shape[0]):
        x_tips.append( true_x[i] )#+ est_x_slot[i] )
        y_tips.append(true_y[i] )#+ est_y_slot[i])
    x_np = np.asarray(x_tips)
    y_np = np.asarray(y_tips)
    diags = cov.diagonal()

    plt.xlabel('East (m)')
    plt.ylabel('North (m)')

    # Note that the patches won't be added to the axes, instead a collection will
    patches = [plt.Circle((x, y), r, color='black', fill=False) for x, y, r in zip(x_np, y_np, diags)]


    coll = matplotlib.collections.PatchCollection(patches, facecolors='none', edgecolors='black')
    ax.add_collection(coll)

    ax.margins(0.01)

    if p['save_plots']:
        if 'Non' in type_:
            if 'Central' in type_:
                name = '/Users/tannernorton/Documents/byu/masters/thesis/repos/wind_estimation/images/quiver_imgs/Central/' + str(p['counter_']) + '.png'
            elif 'Agent 0' in type_:
                name = '/Users/tannernorton/Documents/byu/masters/thesis/repos/wind_estimation/images/quiver_imgs/Agent_0/' + str(p['counter_']) + '.png'
            else:
                name = '/Users/tannernorton/Documents/byu/masters/thesis/repos/wind_estimation/images/quiver_imgs/Agent_1/' + str(p['counter_']) + '.png'
            fig.savefig(name, format="png", dpi=fig.dpi)
        elif 'Semi' in type_:
            if 'Central' in type_:
                name = p['runs_dir'] + p['run_name'] + '/Central/Semi/Quiver/' + str(p['counter_']) + '.png'
            elif 'Agent 0' in type_:
                name = '/Users/tannernorton/Documents/byu/masters/thesis/repos/wind_estimation/images/quiver_imgs/2_Agent_0/' + str(p['counter_']) + '.png'
            else:
                name = '/Users/tannernorton/Documents/byu/masters/thesis/repos/wind_estimation/images/quiver_imgs/2_Agent_1/' + str(p['counter_']) + '.png'
            fig.savefig(name, format="png", dpi=fig.dpi)

    if p['show_plots']:
        plt.show()

    plt.clf()
    plt.close(fig)

    # plt.quiver(p['want'][:, 0], p['want'][:, 1], est_x_slot, est_y_slot, color='blue')  # , scale=wind_scalar)

def simple_quiver_plot(X, Y, U, V, est_x_slot, est_y_slot, r, p, true_x, true_y, headings, all_r):
    # q_len = 7
    wind_scalar = 2
    b_x = p['boundary'].real
    b_y = p['boundary'].imag
    fig, ax = plt.subplots()
    # ax.set_aspect('equal', adjustable='box')
    # plt.axis('square')
    t = p['title_'] + ' ' + str(p['counter_'])
    plt.title(t)
    ax.set_xlim((-2, b_x+2))
    ax.set_ylim((-2, b_y+2))
    plt.quiver(X, Y, U, V, color='grey', pivot='tip')  # , scale=wind_scalar)
    # plt.quiver(X_, Y_, U_, V_, color='lime', scale=4) # the semi parametric needs scale to be 1 to look right
    Qv = ax.quiver( true_x, true_y, est_x_slot, est_y_slot, color='blue', pivot='tip')#, scale=wind_scalar)

    circles = []
    for i in range( r.shape[0] ):
        plt.plot( r.real[i], r.imag[i], color='white', marker='o', markeredgecolor='red', markeredgewidth=2, markersize=12)
        # circles.append( plt.Circle((r.real[i], r.imag[i]), p['neighbor_radius'], color='firebrick', fill=False) )
        # circles.append(plt.Circle((r.real[i], r.imag[i]), p['greedy_radius'], color='lime', fill=False))

    # for pos in all_r:
    #     circles.append(plt.Circle((pos.real, pos.imag), p['sig_radius'], fill=False, color='lime'))
    circles.append(plt.Circle((all_r[-1].real, all_r[-1].imag), p['sig_radius'], fill=False, color='lime'))
    circles.append(plt.Circle((all_r[-2].real, all_r[-2].imag), p['sig_radius'], fill=False, color='lime'))

    for circle in circles:
        ax.add_patch(circle)

    # for pos in all_r:
    #     plt.scatter(pos.real, pos.imag, color='m')

    plot_dir = []
    for ii, h in enumerate(headings):
        x_end = r.real[ii] + 5 * np.cos(h)
        y_end = r.imag[ii] + 5 * np.sin(h)
        plot_dir.append(Line2D(np.array([r.real[ii], x_end]), np.array([r.imag[ii], y_end]), color="red"))
    for pl in plot_dir:
        ax.add_line(pl)

    plt.xlabel('East (m)')
    plt.ylabel('North (m)')

    if p['save_plots']:
        if 'Non' in t:
            if 'Central' in t:
                name_ = p['runs_dir'] + p['run_name'] + '/Central/Non/Simple_Quiver/' + str(p['counter_']) + '.png'
                plt.savefig(name_)


    if p['show_plots']:
        plt.show()

    plt.clf()
    plt.close(fig)

def scale(val, minn, maxx, scale_val):
    return (((val - minn) / (maxx - minn)) * scale_val)

def find_nearest(array, value):
    array = np.asarray(array)
    idx = (np.abs(array - value)).argmin()
    return idx

def visualize_cov( input_mat, descr, all_r=None ):
    '''
    Used code from https://juanitorduz.github.io/gaussian_process_reg/
    '''
    if all_r is not None:
        x, y = [], []
        for comp in all_r:
            x.append(scale(comp.real, 0, 50, 20))
            y.append(scale(comp.imag, 0, 50, 20))

    epsilon = 0.5  #0.2 #np.percentile(input_mat.flatten(), 75)
    # index_closest_eps = find_closest_to_eps(input_mat.flatten(), epsilon)
    closest_idx = find_nearest(input_mat.flatten(), epsilon)
    idx_2D = (closest_idx // input_mat.shape[0], closest_idx % input_mat.shape[0])

    highest = np.argmax(input_mat.flatten())
    highest_2D = (highest // input_mat.shape[0], highest % input_mat.shape[0])

    idx_2D = (idx_2D[1], idx_2D[0])
    highest_2D = (highest_2D[1]+.5, highest_2D[0]+.5)

    dist = get_distance_to_goal(highest_2D, idx_2D)

    descr += " distance " + str(dist)

    sns.set_style(
    style='darkgrid',
    rc={'axes.facecolor': '.9', 'grid.color': '.8'})
    sns.set_palette(palette='deep')
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(data=input_mat, cmap='Blues', ax=ax, vmin=epsilon)
    ax.set(title=descr)
    ax.invert_yaxis()
    if all_r is not None:
        plt.scatter(x, y, label='all_points', color='lightcoral')
    # circ = plt.Circle((highest_2D[0], highest_2D[1]), dist, color='lime', fill=False)
    # ax.add_patch(circ)
    plt.show()
    return

def visualize_K(K, p):  # can be K or Ks or Kss
    print(f"K shape: {K.shape}")
    visualize_cov(K[p['counter_']].reshape(20,20), "Centralized K_fs")
    return


def overall_run_plot(est_x_slot, est_y_slot, a_pos, p):
    bound = p['boundary']
    b_x = bound#.real
    b_y = bound#.imag
    alen = bound#.real
    alen_linspace = np.linspace(0, alen, p['n_2'])
    [X, Y] = np.meshgrid(alen_linspace, alen_linspace)
    # added this section line for wind-field changes
    combined = []
    for x, y in zip(X.flatten(), Y.flatten()):
        combined.append(x)
        combined.append(y)
    ac = np.array(combined)
    beta = get_beta_wrapper(ac, bound, p, flatten=False) # get_beta(X + Y * 1j, bound, p).reshape(X.shape)
    q_len = 7
    # this section of code is broken for the 3 dim case # IMPORTANT
    U = q_len * beta.real + 0 * X
    V = q_len * beta.imag + 0 * Y
    true_x = p['want'][:, 0]
    true_y = p['want'][:, 1]

    fig, ax = plt.subplots()
    ax.set_xlim((-2, b_x + 2))
    ax.set_ylim((-2, b_y + 2))
    t = 'Overall Run'
    plt.title(t)
    plt.quiver(X, Y, U, V, color='grey', pivot='tip')
    Qv = ax.quiver( true_x, true_y, est_x_slot, est_y_slot, color='blue', pivot='tip')

    colors = ['limegreen', 'orange', 'magenta', 'lavender', 'khaki']
    circles = []
    for i, a_p in enumerate(a_pos):
        x_s = np.asarray(a_p)[:, 0]  #.real
        y_s = np.asarray(a_p)[:, 1]  #.imag
        plt.plot(x_s, y_s, linewidth=1.5, color=colors[i])
        # next two lines are agent's starting and ending positions respectively
        plt.plot(a_p[0][0], a_p[0][1], color='white', marker='o', markeredgecolor='green', markeredgewidth=2, markersize=10)
        plt.plot(a_p[-1][0], a_p[-1][1], color='white', marker='o', markeredgecolor='red', markeredgewidth=2, markersize=10)
        # circles.append(plt.Circle((a_p[-1].real, a_p[-1].imag), p['neighbor_radius'], color='firebrick', fill=False))
    # for circle in circles:
    #     ax.add_patch(circle)



    plt.xlabel('East (m)')
    plt.ylabel('North (m)')

    if p['save_plots']:
        name_ = p['runs_dir'] + p['run_name'] + '/Overall_Plot_' + str(p['counter_']) + '.png'
        plt.savefig(name_)

    if p['show_plots']:
        plt.show()

    plt.clf()
    plt.close(fig)


def sigma_3_a1(in_err, in_P_, id_, p):
    for a in range(len(p['a_r'])):

        err = [abs_err[a] for abs_err in in_err]
        var = [p_[a] for p_ in in_P_]
        # for agent in agents:

        name = "Agent " + str(id_) + " 3 Sigma Plot for Var " + str(a)
        std = 3 * np.sqrt(np.asarray(var))
        plt.plot(err, label='Abs. Error of a_1', marker='*', linestyle='-')
        plt.plot(std, '--', label='3 Sigma')
        plt.xlim(100, 500)
        plt.ylim(0, 0.00001)
        plt.legend()
        # plt.legend(bbox_to_anchor=(1.05, 1.04), shadow=True)
        plt.title(name)
        plt.show()

        all_greater = [ err[e] for e in range(len(err)) if err[e] > std[e] ]
        percent_greater = len(all_greater) / len(std)

        print("\nVar %s details" % str(a))
        print("Percent Greater: %s" % str(percent_greater))
        print("All Greater Len: %s" % str(len(all_greater)))
        print("Std len: %s" % str(len(std)))

    return

def modded_sigma_3_a1(in_err, in_P_, id_, p):
    for a in range(len(p['a_r'])):
        # for agent in agents:
        err = [abs_err[a] for abs_err in in_err]
        var = [p_[a] for p_ in in_P_]
        name = "Agent " + str(id_) + " Average 3 Sigma Plot for Var " + str(a)
        std = 3 * np.mean( np.sqrt(np.asarray(var)) )
        plt.plot(err, label='Abs. Error of a_1')
        plt.hlines(std, xmin=0, xmax=100, color='orange', linestyles='dashed')
        plt.legend()
        plt.title(name)
        plt.show()
    return


def gpr_mean_variance_plots(cent_results_p, agents, p):
    # plt.plot(cent_results_p['gpr_cov_mean'], label='Centralized GPR Mean Variance')
    agent = agents[0]
    lab_g = 'GPR for Agent' # + str(agent.id)
    plt.plot(agent.gpr_cov_means, label=lab_g)

    plt.ylabel('Mean Variance')
    plt.xlabel('Time Steps')

    title = "GPR Mean Variance Comparison"
    plt.title(title)
    plt.legend()

    plt.show()

def semi_mean_variance_plots(cent_results_p, agents, p):
    # plt.plot(cent_results_p['semi_cov_mean'], label='Centralized Semi-GPR Mean Variance')
    agent = agents[0]
    lab_s = 'Semi-GPR for Agents' # + str(agent.id)
    plt.plot(agent.semi_cov_means, label=lab_s)

    plt.ylabel('Mean Variance')
    plt.xlabel('Time Steps')

    title = "Semi-Parametric GPR Mean Variance Comparison"
    plt.title(title)
    plt.legend()

    plt.show()


def uncertainty_comparisons( cent_total_cov_sums, agents, p ):
    plt.plot(cent_total_cov_sums, label='Centralized')
    for agent in agents:
        lab = 'Agent ' + str(agent.id)
        plt.plot(agent.total_cov_sums, label=lab)

    plt.ylabel('Cov Sum')
    plt.xlabel('Time Steps')

    title = "Total Uncertainty Comparison with " + str(100 * p['message_drop_perc']) + "% Drop Rate"
    plt.title(title)
    plt.legend()

    plt.show()

def plot_NEES(cent_results_p, norm_avg, semi_avg):
    fig, (ax1, ax2) = plt.subplots(2)  # (1,2)
    ax1.plot(cent_results_p['norm_nees'], color='orange', label='Central_GPR')
    ax1.legend()
    ax2.plot(norm_avg, color='orange', label='Agent_GPR')
    ax2.legend()
    ax1.set_title("Centralized GPR Nees")
    ax2.set_title("Avg Agent GPR Nees")
    plt.legend()
    plt.show()

    fig, (ax1, ax2) = plt.subplots(2)  # (1,2)
    ax1.plot(cent_results_p['semi_nees'], color='blue', label='Central_Semi-GPR')
    ax1.legend()
    ax2.plot(semi_avg, color='blue', label='Agent_Semi-GPR')
    ax2.legend()
    ax1.set_title("Centralized Semi-GPR Nees")
    ax2.set_title("Avg Agent Semi-GPR Nees")
    plt.legend()
    plt.show()

def mean_summed_comparisons( agents, p ):
    for agent in agents:
        lab = 'Agent ' + str(agent.id)
        x_pre = "X Pre" + lab
        y_pre = "Y Pre" + lab
        x_post = "X Post" + lab
        y_post = "Y Post" + lab
        plt.plot(agent.mean_x_sum_pre, label=x_pre)
        plt.plot(agent.mean_y_sum_pre, label=y_pre)
        plt.plot(agent.mean_x_sum_post, label=x_post)
        plt.plot(agent.mean_y_sum_post, label=y_post)

    plt.ylabel('Mean Sums')
    plt.xlabel('Time Steps')

    title = "Overall Mean Sum Comparison with " + str(100 * p['message_drop_perc']) + "% Drop Rate"
    plt.title(title)
    plt.legend()

    plt.show()

def param_error_plot_comparisons( cent_param_err, agents, p ):
    plt.plot(cent_param_err, label='Centralized')
    for agent in agents:
        pre = 'Agent ' + str(agent.id) + ' Pre Message'
        post = 'Agent ' + str(agent.id) + ' Post Message'
        plt.plot(agent.param_err_pre, label=pre)
        plt.plot(agent.param_err_post, label=post)

    plt.ylabel('Error')
    plt.xlabel('Time Steps')

    title = "Parametric Error Comparison " #+ str(100 * p['message_drop_perc']) + "% Drop Rate"
    plt.title(title)
    plt.legend()

    plt.show()

def bhatta_comparison(cent_results_p, p):
    plt.plot(cent_results_p['bhatta_cent_gp_to_sgp'], label="Bhatta Distance Centralized GP and SGP")
    plt.plot(cent_results_p['bhatta_cent_semi_to_ssgp'], label="Bhatta Distance Centralized Semi and Semi-SGP")

    plt.ylabel('Bhatta Distance Value')
    plt.xlabel('Time Steps')

    title = "Bhatta Distance Comparison"
    plt.title(title)
    plt.legend()

    plt.show()

def all_traces_comparison(cent_results_p, p):
    plt.plot(cent_results_p['cent_gp_trace'], label="Centralized GPR Trace")
    plt.plot(cent_results_p['cent_sgp_trace'], label="Centralized SGPR Trace")
    plt.plot(cent_results_p['cent_semi_sgp_trace'], label="Centralized Semi SGPR Trace")

    plt.ylabel('Trace Value')
    plt.xlabel('Time Steps')

    title = "All Traces Comparison"
    plt.title(title)
    plt.legend()

    plt.show()

def all_times_comparison(cent_results_p, p):
    from torch.utils.tensorboard import SummaryWriter
    writer = SummaryWriter(log_dir=p['t_board_dir'])

    # bb = 15
    # num_breaks = p['counter_'] // bb
    # new_p, new_gp, new_sgp, new_semi = [], [], [], []
    p_time, gp_time = cent_results_p['cent_p_time'], cent_results_p['cent_gp_time']
    sgp_time, semi_sgp_time = cent_results_p['cent_sgp_time'], cent_results_p['cent_semi_sgp_time']

    for i, (pt, gt, st, sst) in enumerate(zip(p_time, gp_time, sgp_time, semi_sgp_time)):
        writer.add_scalars('All Model Times', {'Parametric': np.asarray(pt), 'GPR': np.asarray(gt),
                                              'SGPR': np.asarray(st), 'Semi SGPR': np.asarray(sst)}, i)
        # writer.add_scalar('All Model Times', np.asarray(pt), i)
        # writer.add_scalar('All Model Times', np.asarray(gt), i)
        # writer.add_scalar('All Model Times', np.asarray(st), i)
        # writer.add_scalar('All Model Times', np.asarray(sst), i)
    writer.flush()
    writer.close()
    # for i in range(num_breaks):
    #     new_p.append(p_time[i*bb])
    #     new_gp.append(gp_time[i*bb])
    #     new_sgp.append(sgp_time[i*bb])
    #     new_semi.append(semi_sgp_time[i*bb])
    #     for _ in range(1, bb):
    #         new_p.append(np.mean(np.asarray(p_time)[(i * bb) + 1: (i * bb) + bb]))
    #         new_gp.append(np.mean(np.asarray(gp_time)[(i * bb) + 1: (i * bb) + bb]))
    #         new_sgp.append(np.mean(np.asarray(sgp_time)[(i * bb) + 1: (i * bb) + bb]))
    #         new_semi.append(np.mean(np.asarray(semi_sgp_time)[(i * bb) + 1: (i * bb) + bb]))

    # Plain times
    # plt.plot(p_time, label="Centralized Parametric Time")
    # plt.plot(sgp_time, label="Centralized SGPR Time")
    # plt.plot(semi_sgp_time, label="Centralized Semi SGPR Time")
    # plt.plot(gp_time, label="Centralized GPR Time")

    # bb spread
    # plt.plot(new_p, label="Centralized Parametric Time")
    # plt.plot(new_sgp, label="Centralized SGPR Time")
    # plt.plot(new_semi, label="Centralized Semi SGPR Time")
    # plt.plot(new_gp, label="Centralized GPR Time")

    # plt.ylabel('Time in Seconds')
    # plt.xlabel('Time Steps')
    #
    # title = "All Times Comparison Smoothed"
    # plt.title(title)
    # plt.legend()
    #
    # plt.show()


def avg_times_comparison(cent_results_p, p):

    p_time, gp_time = cent_results_p['cent_p_time'], cent_results_p['cent_gp_time']
    sgp_time, semi_sgp_time = cent_results_p['cent_sgp_time'], cent_results_p['cent_semi_sgp_time']

    window = 75#51  # must be odd
    poly_order = 1
    new_p = savgol_filter(p_time, window, poly_order)
    new_sgp = savgol_filter(sgp_time, window, poly_order)
    new_semi = savgol_filter(semi_sgp_time, window, poly_order)
    new_gp = savgol_filter(gp_time, window, poly_order)

    plt.plot(new_p, label="Centralized Parametric Time")
    plt.plot(new_sgp, label="Centralized SGPR Time")
    plt.plot(new_semi, label="Centralized Semi SGPR Time")
    plt.plot(new_gp, label="Centralized GPR Time")

    plt.ylabel('Time in Seconds')
    plt.xlabel('Time Steps')

    title = "All Times Average Comparison"
    plt.title(title)
    plt.legend()

    plt.show()

def centroidnp(arr):
    length = arr.shape[0]
    sum_x = np.sum(arr[:, 0])
    sum_y = np.sum(arr[:, 1])
    return sum_x/length, sum_y/length

def get_cmap(n, name='hsv'):
    '''Returns a function that maps each index in 0, 1, ..., n-1 to a distinct
    RGB color; the keyword argument name must be a standard mpl colormap name.'''
    return plt.cm.get_cmap(name, n)

def inducing_vid(agents, headings, r, X_ur, X_ui, clusters, p):  # IMPORTANT only works for one agent
    fig, ax = plt.subplots()

    b_x = p['boundary'].real
    b_y = p['boundary'].imag

    ax.set_xlim((-2, b_x + 2))
    ax.set_ylim((-2, b_y + 2))

    circles = []
    for i in range(r.shape[0]):
        plt.plot(r.real[i], r.imag[i], color='white', marker='o', markeredgecolor='red', markeredgewidth=2,
                 markersize=12)

    for circle in circles:
        ax.add_patch(circle)

    plot_dir = []
    for ii, h in enumerate(headings):
        x_end = r.real[ii] + 2 * np.cos(h)
        y_end = r.imag[ii] + 2 * np.sin(h)
        plot_dir.append(Line2D(np.array([r.real[ii], x_end]), np.array([r.imag[ii], y_end]), color="red"))
    for pl in plot_dir:
        ax.add_line(pl)

    # # cmap = get_cmap(X_ur.shape[0], name='tab20c')
    # import random
    # cmap = [('#%06X' % random.randint(0, 0xFF0000)) for _ in range(X_ur.shape[0])]  # creates random colors
    # # cmap = list(np.random.choice(range(256), size=X_ur.shape[0]))
    # for agent in agents:
    #     # plt.scatter(np.asarray(agent.all_positions).real, np.asarray(agent.all_positions).imag, s=4, color='blue')
    #     for r, (xr, xi) in enumerate(zip(X_ur, X_ui)):
    #         # Loop through each inducing point
    #         cluster_x, cluster_y = [], []
    #         for pos in agent.all_positions:  # loops through the complex numbers
    #             if get_distance_to_goal((xr, xi), (pos.real, pos.imag)) <= p['sig_radius']:
    #                 cluster_x.append(pos.real)
    #                 cluster_y.append(pos.imag)
    #         plt.scatter(cluster_x, cluster_y, s=12, color=cmap[r])
    import random
    my_rad = (np.log(p['re_cluster_threshold']) / (p['sigma_f'] * -p['length_scale']))

    # cmap = get_cmap(X_ur.shape[0], name='Set1')#'tab20c')
    cmap = [('#%06X' % random.randint(0, 0xFF0000)) for _ in range(X_ur.shape[0])]  # creates random colors

    centroids = [centroidnp(np.stack(cluster)) for cluster in clusters]  # centroids are in order of clusters

    for agent in agents:
        for pos in agent.all_positions:
            # check to see if its already been clustered
            for cluster in clusters:
                for point in cluster:
                    comp_point = point[0] + 1j * point[1]
                    if pos == comp_point:
                        continue  # if clustered already then we just skip it

            minn = np.inf
            best_point = None
            for (ur, ui) in zip(X_ur, X_ui):
                dist = get_distance_to_goal((ur, ui), (pos.real, pos.imag))
                if dist < minn and dist <= my_rad:  # meaning that it is the best ind point and our point is within its radius
                    best_point = (ur, ui)

            if best_point == None:  # this means that it falls outside the range of inducing points and should be reclustered
                plt.scatter(pos.real, pos.imag, s=30, color='black')
            else:
                for c, cent in enumerate(centroids):
                    if cent == best_point:  # meaning this is the cluster this point belongs to
                        plt.scatter(pos.real, pos.imag, s=30, color=cmap[c])#cmap(c))
                        break

    # cmap = get_cmap(X_ur.shape[0], name='tab20c')
    cmap = []
    for c, cluster in enumerate(clusters):
        xx = [x[0] for x in cluster]
        yy = [y[1] for y in cluster]
        plt.scatter(xx, yy, s=8, color="pink")#cmap[c])#cmap(c))


    for _ in agents:
        plt.scatter(X_ur, X_ui, s=8, color='m', marker='*')


    plt.xlabel('East (m)')
    plt.ylabel('North (m)')

    name_ = p['runs_dir'] + p['run_name'] + '/Video/' + str(p['counter_']) + '.png'
    plt.savefig(name_)
    plt.clf()
    plt.close(fig)

def video_plot(agents, headings, r, mean_r, mean_i, cov, p):
    fig, ax = plt.subplots()

    # HEATMAP
    d = np.diag(cov)
    d_shape = d.reshape(p['flow_x'].shape)
    plt.pcolor(p['flow_x'][0, :], p['flow_y'][:, 0], d_shape, shading='auto')
    plt.colorbar()
    # HEATMAP


    bound = p['boundary']
    alen = bound.real
    alen_linspace = np.linspace(0, alen, p['n_2'])
    [X, Y] = np.meshgrid(alen_linspace, alen_linspace)
    beta = get_beta(X + Y * 1j, bound, p).reshape(X.shape)
    q_len = 7
    U = q_len * beta.real + 0 * X
    V = q_len * beta.imag + 0 * Y

    true_x = p['want'][:, 0]
    true_y = p['want'][:, 1]


    b_x = p['boundary'].real
    b_y = p['boundary'].imag

    ax.set_xlim((-2, b_x + 2))
    ax.set_ylim((-2, b_y + 2))
    plt.quiver(X, Y, U, V, color='gold', pivot='tip')
    Qv = ax.quiver(true_x, true_y, mean_r, mean_i, color='blue', pivot='tip')

    circles = []
    for i in range(r.shape[0]):
        plt.plot(r.real[i], r.imag[i], color='white', marker='o', markeredgecolor='red', markeredgewidth=2, markersize=12)

    for circle in circles:
        ax.add_patch(circle)

    plot_dir = []
    for ii, h in enumerate(headings):
        x_end = r.real[ii] + 2 * np.cos(h)
        y_end = r.imag[ii] + 2 * np.sin(h)
        plot_dir.append(Line2D(np.array([r.real[ii], x_end]), np.array([r.imag[ii], y_end]), color="red"))
    for pl in plot_dir:
        ax.add_line(pl)

    # for agent in agents:
    #     # plt.scatter(np.asarray(agent.all_positions).real, np.asarray(agent.all_positions).imag, s=4, color='red')
    #     plt.plot(np.asarray(agent.all_positions).real, np.asarray(agent.all_positions).imag, color='hotpink', linewidth=1.2)

    plt.xlabel('East (m)')
    plt.ylabel('North (m)')

    name_ = p['runs_dir'] + p['run_name'] + '/Video/' + str(p['counter_']) + '.png'
    plt.savefig(name_)
    plt.clf()
    plt.close(fig)

def all_methods_trace_comparison(cent_non, cent_opt, agents, p):
    # pop because this is because the first timestep is messy and not all models have an estimation yet
    if p['run_cent_gpr']:
        cent_non.pop(0)
        plt.plot(cent_non, label='Centralized Exact GPR', color='#2A2B2DFF')#'#404040')
    if p['run_cent_opt_sgpr']:
        cent_opt.pop(0)
        plt.plot(cent_opt, label='Centralized Optimized Sparse', color='red')

    params, semis, nons, sparse, semi_SGPR = [], [], [], [], []
    for i, agent in enumerate(agents):
        # params.append(agent.param_err_post)
        # semis.append(agent.semi_err_post)
        # nons.append(agent.non_param_err_post)
        sparse.append(agent.all_global_traces)
        # semi_SGPR.append( agent.all_semi_SGPR_err )

    # if p['run_dec_param']:
    #     param_avg = np.mean(np.asarray(params), axis=0)
    # if p['run_dec_param'] and p['run_dec_semi_exact']:
    #     semi_avg = np.mean(np.asarray(semis), axis=0)
    # if p['run_dec_gpr']:
    #     non_avg = np.mean(np.asarray(nons), axis=0)
    if p['run_dec_sgpr']:
        sparse_avg = np.mean(np.asarray(sparse), axis=0)
    # if p['run_dec_param'] and p['run_dec_semi_sgpr']:
    #     semi_SGPR_avg = np.mean(np.asarray(semi_SGPR), axis=0)

    # if p['run_dec_param']:
    #     param_avg = np.delete(param_avg, 0)
    # if p['run_dec_param'] and p['run_dec_semi_exact']:
    #     semi_avg = np.delete(semi_avg, 0)
    # if p['run_dec_gpr']:
    #     non_avg = np.delete(non_avg, 0)
    if p['run_dec_sgpr']:
        sparse_avg = np.delete(sparse_avg, 0)
    # if p['run_dec_param'] and p['run_dec_semi_sgpr']:
    #     semi_SGPR_avg = np.delete(semi_SGPR_avg, 0)
    post = 'Average '
    p_t = post + 'Parametric Agent'
    n_t = post + 'Non-Parametric Agent'
    s_t = post + 'Semi-Parametric Agent'
    spt = post + 'Decentralized Global SGPR'
    sst = post + 'Semi SGPR Agent'

    # if p['run_dec_param']:
    #     plt.plot(param_avg, label=p_t)
    # if p['run_dec_gpr']:
    #     plt.plot(non_avg, label=n_t)
    # if p['run_dec_param'] and p['run_dec_semi_exact']:
    #     plt.plot(semi_avg, label=s_t)
    if p['run_dec_sgpr']:
        plt.plot(sparse_avg, label=spt, color='#2DA8D8FF')#'#a0b6f7')
    # if p['run_dec_param'] and p['run_dec_semi_sgpr']:
    #     plt.plot(semi_SGPR_avg, label=sst)

    plt.ylabel('Trace')
    plt.xlabel('Samples')

    title = "GPR Trace Comparison"  # + str(100 * p['message_drop_perc']) + "% Drop Rate"
    plt.title(title)
    plt.legend()

    if p['super_save']:
        name_ = p['runs_dir'] + p['run_name'] + '/Trace_comp_' + str(p['counter_']) + '.png'
        plt.savefig(name_)
    else:
        plt.show()

    plt.clf()
    plt.close()



def all_methods_error_comparison(cent_param, cent_semi, cent_non, cent_sparse, cent_s_sparse, cent_opt, agents, p):
    # pop because this is because the first timestep is messy and not all models have an estimation yet
    if p['run_cent_param']:
        cent_param.pop(0)
        plt.plot(cent_param, label='Centralized Parametric')
    if p['run_cent_gpr']:
        cent_non.pop(0)
        plt.plot(cent_non, label='Centralized Exact GPR', color='#2A2B2DFF')#'#404040')
    if p['run_cent_opt_sgpr']:
        cent_opt.pop(0)
        plt.plot(cent_opt, label='Centralized Optimized Sparse', color='red')
    if p['run_cent_semi_exact'] and p['run_cent_param']:
        cent_semi.pop(0)
        plt.plot(cent_semi, label='Centralized Semi-Parametric')
    if p['run_cent_sgpr']:
        cent_sparse.pop(0)
        plt.plot(cent_sparse, label='Centralized SGPR', color='#D9514EFF')#'#f2f261')
    if p['run_cent_semi_sgpr'] and p['run_cent_param']:
        cent_s_sparse.pop(0)
        plt.plot(cent_s_sparse, label='Centralized Semi-SGPR')

    params, semis, nons, sparse, semi_SGPR = [], [], [], [], []
    for i, agent in enumerate(agents):
        params.append(agent.param_err_post)
        semis.append(agent.semi_err_post)
        nons.append(agent.non_param_err_post)
        sparse.append(agent.all_sparse_err)
        semi_SGPR.append( agent.all_semi_SGPR_err )

    if p['run_dec_param']:
        param_avg = np.mean(np.asarray(params), axis=0)
    if p['run_dec_param'] and p['run_dec_semi_exact']:
        semi_avg = np.mean(np.asarray(semis), axis=0)
    if p['run_dec_gpr']:
        non_avg = np.mean(np.asarray(nons), axis=0)
    if p['run_dec_sgpr']:
        sparse_avg = np.mean(np.asarray(sparse), axis=0)
    if p['run_dec_param'] and p['run_dec_semi_sgpr']:
        semi_SGPR_avg = np.mean(np.asarray(semi_SGPR), axis=0)

    if p['run_dec_param']:
        param_avg = np.delete(param_avg, 0)
    if p['run_dec_param'] and p['run_dec_semi_exact']:
        semi_avg = np.delete(semi_avg, 0)
    if p['run_dec_gpr']:
        non_avg = np.delete(non_avg, 0)
    if p['run_dec_sgpr']:
        sparse_avg = np.delete(sparse_avg, 0)
    if p['run_dec_param'] and p['run_dec_semi_sgpr']:
        semi_SGPR_avg = np.delete(semi_SGPR_avg, 0)
    post = 'Average '
    p_t = post + 'Parametric Agent'
    n_t = post + 'Non-Parametric Agent'
    s_t = post + 'Semi-Parametric Agent'
    spt = post + 'Decentralized SGPR'
    sst = post + 'Semi SGPR Agent'

    if p['run_dec_param']:
        plt.plot(param_avg, label=p_t)
    if p['run_dec_gpr']:
        plt.plot(non_avg, label=n_t)
    if p['run_dec_param'] and p['run_dec_semi_exact']:
        plt.plot(semi_avg, label=s_t)
    if p['run_dec_sgpr']:
        plt.plot(sparse_avg, label=spt, color='#2DA8D8FF')#'#a0b6f7')
    if p['run_dec_param'] and p['run_dec_semi_sgpr']:
        plt.plot(semi_SGPR_avg, label=sst)

    plt.ylabel('MSE')
    plt.xlabel('Samples')

    title = "GPR Error Comparison"  # + str(100 * p['message_drop_perc']) + "% Drop Rate"
    plt.title(title)
    plt.legend()

    if p['super_save']:
        name_ = p['runs_dir'] + p['run_name'] + '/MSE_comp_' + str(p['counter_']) + '.png'
        plt.savefig(name_)
    else:
        plt.show()

    plt.clf()
    plt.close()

def get_animated_max(cent_param_err, agents_err):
    all_err, maxes = [], []
    all_err.append(cent_param_err)
    for err in agents_err:
        all_err.append(err)
    for err_list in all_err:
        maxes.append(max(err_list))
    max_y = max(maxes) + 10
    return all_err, max_y

def animated_error_plots( cent_param_err, agents_err, p, writer, name_ ):
    title = name_ + " Error Comparison Animated"

    all_err, max_y = get_animated_max(cent_param_err, agents_err)

    fig = plt.figure()
    ax1 = plt.axes(xlim=(0, p['counter_']), ylim=(0, max_y))
    plt.xlabel('Time Steps')
    plt.ylabel('Error')
    plt.title(title)

    num = len(all_err)
    lines = []
    for index in range(num):
        lobj = ax1.plot([], [], lw=2)[0]
        lines.append(lobj)

    def init():
        for line in lines:
            line.set_data([], [])
        return lines

    y_s = [ [] for i in range(num) ]
    x_s = []

    frame_num = len(cent_param_err)

    def animate(i):
        x_s.append(i)
        for jk in range(num):
            y_s[jk].append(all_err[jk][i])

        xlist = [ x_s for _ in range(num) ]
        ylist = y_s

        # for index in range(0,1):
        for lnum, line in enumerate(lines):
            line.set_data(xlist[lnum], ylist[lnum])  # set data for each line separately.
            if lnum == 0:
                line.set_label("Central")
            else:
                label_ = "Agent " + str(lnum)
                line.set_label(label_)
            plt.legend()

        return lines

    # call the animator.  blit=True means only re-draw the parts that have changed.
    anim = animation.FuncAnimation(fig, animate, init_func=init,
                                   frames=frame_num, interval=10, blit=True)
    # plt.legend()
    path = p['runs_dir'] + p['run_name'] + '/' + name_ + '_error_animation_' + str(p['counter_']) + '.mp4'
    anim.save(path, writer=writer)


def non_param_error_plot_comparisons( cent_non_param_err, agents, p ):
    plt.plot(cent_non_param_err, label='Centralized')
    # plt.plot(get_matlab_list(len(cent_non_param_err)), label='MatLab Centralized')
    for agent in agents:
        pre = 'Agent ' + str(agent.id) + ' Pre Message'
        post = 'Agent ' + str(agent.id) + ' Post Message'
        plt.plot(agent.non_param_err_pre, label=pre)
        if agent.id == 0:
            plt.plot(agent.non_param_err_post, '-', label=post)
        else:
            plt.plot(agent.non_param_err_post, '--', label=post)

    plt.ylabel('Error')
    plt.xlabel('Time Steps')

    title = "Non-Parametric Error Comparison " #+ str(100 * p['message_drop_perc']) + "% Drop Rate"
    plt.title(title)
    plt.legend()

    plt.show()


def semi_param_error_plot_comparisons( cent_semi_param_err, agents, p ):
    plt.plot(cent_semi_param_err, label='Centralized')
    for agent in agents:
        pre = 'Agent ' + str(agent.id) + ' Pre Message'
        post = 'Agent ' + str(agent.id) + ' Post Message'
        plt.plot(agent.semi_err_pre, label=pre)
        if agent.id == 0:
            plt.plot(agent.semi_err_post, '-', label=post)
        else:
            plt.plot(agent.semi_err_post, '--', label=post)

    plt.ylabel('Error')
    plt.xlabel('Time Steps')

    title = "Semi-Parametric Error Comparison " #+ str(100 * p['message_drop_perc']) + "% Drop Rate"
    plt.title(title)
    plt.legend()

    plt.show()

def redraw_positions(agents, plt_positions, plt_greedy_rad, fig, p):
    start = time.time()
    for iiter, agent in enumerate(agents):
        (ag_x, ag_y) = agent.get_current_position_as_xy()
        (g_x, g_y) = agent.get_final_goal_position_as_xy()
        plt_positions[iiter][0].set_xdata(ag_x)
        plt_positions[iiter][0].set_ydata(ag_y)
        if p['greedy_path_planning']:
            plt_greedy_rad[iiter].center = ag_x, ag_y
    fig.canvas.draw()
    plt.pause(0.0001)
    fig.canvas.flush_events()
    print("-=-=-=-=-=-=-=-=-=-=-=-=-= The redraw stuff took: %s seconds" % str(time.time() - start))
    return plt_positions, plt_greedy_rad, fig

def initialize_interactive_plots(agents, p):
    # mpl.use('macosx')
    matplotlib.use('Qt5Agg')
    plt.ion()
    fig = plt.figure()
    plt_ax = fig.add_subplot(111)
    #
    plt_ax.set_title("Live Positions")
    [plt_X, plt_Y] = get_spaced_X_Y(p)
    x_row = plt_X[0]
    x_half = x_row[1] / 2
    plt_w, plt_h = plt_X[0][1], plt_X[0][1]
    rect_x = [plt_x for plt_x in (plt_X.flatten() - x_half)]
    rect_y = [plt_y for plt_y in (plt_Y.flatten() - x_half)]

    bound = p['boundary']
    b_x = bound.real
    b_y = bound.imag
    beta = get_beta(plt_X + plt_Y * 1j, bound, p).reshape(plt_X.shape)
    q_len = 7
    U = q_len * beta.real + 0 * plt_X
    V = q_len * beta.imag + 0 * plt_Y
    plt_ax.set_xlim((-2, b_x + 2))
    plt_ax.set_ylim((-2, b_y + 2))

    plt_ax.quiver(plt_X, plt_Y, U, V, color='grey', pivot='tip')

    plt_positions, circles = [], []
    for agent in agents:
        (ag_x, ag_y) = agent.get_current_position_as_xy()
        (g_x, g_y) = agent.get_final_goal_position_as_xy()
        plt_positions.append(plt_ax.plot(ag_x, ag_y, c='white', marker='o', mec='red', mew=2, ms=12))

        if p['greedy_path_planning']:
            circles.append(plt.Circle((ag_x, ag_y), p['greedy_radius'], color='lime', fill=False))

    rects = [Rectangle((x, y), width=plt_w, height=plt_h, edgecolor='black', facecolor='none', fill=False) for x, y in
             zip(rect_x, rect_y)]
    points_and_rects = []
    for rect, x, y in zip(rects, plt_X.flatten(), plt_Y.flatten()):
        points_and_rects.append([(x, y), rect])
    for rect in rects:
        plt_ax.add_patch(rect)
    for circle in circles:
        plt_ax.add_patch(circle)

    return fig, plt_ax, plt_positions, circles

def plot_n_2_space( agent, data_tup, title_, p ):
    w, h, rect_x, rect_y, old_goal_index, squares, closest_index, quads = data_tup
    [X, Y] = get_spaced_X_Y(p)
    agent_colors = ['magenta', 'cyan']
    fig, ax = plt.subplots()
    plt.scatter(X, Y, s=10, linewidths=0.5)
    plt.title( title_ )
    plt.xlabel('East (m)')
    plt.ylabel('North (m)')

    plt.plot( agent.current_position.real, agent.current_position.imag, color='none',
              marker='o', markeredgecolor=agent_colors[agent.id], markeredgewidth=2, markersize=12)

    rects = [Rectangle((x, y), width=w, height=h, edgecolor='black', facecolor='none', fill=False) for x, y in zip(rect_x, rect_y)]

    points_and_rects = []
    for rect, x, y in zip(rects, X.flatten(), Y.flatten()):
        points_and_rects.append( [ (x,y), rect ] )

    for i, p_r in enumerate(points_and_rects):
        p_r[1].fill = True
        if i in quads[0]: # highest uncertainty quad
            p_r[1].set_fc('lightcoral')
        elif i in quads[1]:
            p_r[1].set_fc('lightpink')
        elif i in quads[2]:
            p_r[1].set_fc('mistyrose')
        elif i in quads[3]:
            p_r[1].set_fc('honeydew')
        else:
            p_r[1].set_fc('black')

    points_and_rects[old_goal_index][1].fill = True
    points_and_rects[old_goal_index][1].set_fc('darkgray')

    for sq_index in squares:
        points_and_rects[sq_index][1].fill = True
        points_and_rects[sq_index][1].set_fc('lightgreen')

    points_and_rects[closest_index][1].fill = True
    points_and_rects[closest_index][1].set_fc('navajowhite')

    rects = [ points_and_rects[jj][1] for jj in range(len(points_and_rects))]
    for rect in rects:
        ax.add_patch(rect)
    ax.margins(0.01)
    if p['show_plots']:
        plt.show()
    if p['save_plots'] and agent.id == 0:
        if 'RRT' in title_:
            name_ = p['runs_dir'] + p['run_name'] + '/Agent_0/RRT/Uncertainty/' + str(p['counter_']) + '.png'
            plt.savefig(name_)
    plt.clf()
    # return points_and_rects, goal_point_complex

    # Important Rectangle Object Methods to Know
    # def get_path(self):
    #     """Return the vertices of the rectangle."""
    #     return Path.unit_rectangle()
    # def get_x(self):
    #     """Return the left coordinate of the rectangle."""
    #     return self._x0
    # def get_y(self):
    #     """Return the bottom coordinate of the rectangle."""
    #     return self._y0
    # def get_xy(self):
    #     """Return the left and bottom coords of the rectangle as a tuple."""
    #     return self._x0, self._y0
    # def get_width(self):
    #     """Return the width of the rectangle."""
    #     return self._width
    # def get_height(self):
    #     """Return the height of the rectangle."""
    #     return self._height

def find_index_of_closest_square( chosen_point, points_and_rects ):
    # chosen point comes in as (x,y) tuple
    min_dist = math.inf
    index = None
    for jk, p_r in enumerate(points_and_rects):
        point = p_r[0] # indexes into the tuple of x,y points
        dist = get_distance_to_goal(point, chosen_point)
        if dist < min_dist:
            min_dist = dist
            index = jk
    return index

def get_distance_to_goal(p1, p2):
    return ( (p1[0] - p2[0])**2 + (p1[1] - p2[1])**2 )**(1 / 2)



def plot_matlab_errors():
    param_err = get_matlab_param()
    semi_err = get_matlab_semi()
    non_err = get_matlab_non()
    plt.plot(param_err, label='Parametric Error')
    plt.plot(semi_err, label='Semi-Parametric Error')
    plt.plot(non_err, label='Non-Parametric Error')

    plt.ylabel('Error')
    plt.xlabel('Time Steps')

    title = "Matlab Error Comparison"
    plt.title(title)
    plt.legend()

    plt.show()

def helper_3d(ax, lst, color=None, size_s=None, alpha_=None):
    x, y, z = [], [], []
    for tup in lst:
        x.append(tup[0])
        y.append(tup[1])
        z.append(tup[2])
    ax.scatter(x, y, z, s=size_s, c=color, alpha=alpha_)
    return ax

def helper_3d_non_tuple(ax, lst, p,color=None, size_s=None, alpha_=None):
    x, y, z = [], [], []
    for ii,ele in enumerate(lst):
        if ii % p['num_spatial_dims'] == 0:
            x.append(ele)
        elif ii % p['num_spatial_dims'] == 1:
            y.append(ele)
        else:
            z.append(ele)
        # x.append(ele)
        # y.append(tup[1])
        # z.append(tup[2])
    ax.scatter(x, y, z, s=size_s, c=color, alpha=alpha_)
    return ax

### 3D Plots ###
def current_state_fs_agents(r, headings, title_, p):
    fig = plt.figure()
    ax = fig.add_subplot(projection='3d')

    # Plot Test Points
    ax = helper_3d(ax, p['want'], size_s=1, alpha_=0.3)

    # Plot Agent Orientations
    for ii, (alpha, beta, gamma) in enumerate(headings):  # alpha is on x plane and beta on y plane
        x_end = r[ii][0] + 5 * np.cos(alpha)*np.sin(beta)
        y_end = r[ii][1] + 5 * np.sin(alpha)*np.sin(beta)
        z_end = r[ii][2] + 5 * np.cos(beta)
        xa, ya, za = np.array([r[ii][0], x_end]), np.array([r[ii][1], y_end]), np.array([r[ii][2], z_end])
        ax.plot(xa, ya, za, color='red', linewidth=.5)

    # Plot Agent Positions
    ax = helper_3d(ax, r, color='m', size_s=15)

    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    plt.title(title_)
    plt.show()

    return

def current_state_fs_agents_non_tuple(r, headings, title_, p,pathsx = None,pathsy = None,pathsz = None):
    fig = plt.figure()
    ax = fig.add_subplot(projection='3d')

    # Plot Test Points
    ax = helper_3d(ax, p['want'], size_s=1, alpha_=0.3)

    # Plot Agent Orientations
    colors = ['red', 'blue', 'green', 'orange', 'black', 'gray']
    for i in range(p["num_part"]):
        alpha = headings[i*2]
        beta  = headings[i*2+1]
        x_end = r[i*p["num_spatial_dims"]] + 5 * np.cos(alpha)*np.sin(beta)
        y_end = r[i * p["num_spatial_dims"]+1] + 5 * np.sin(alpha) * np.sin(beta)
        z_end = r[i * p["num_spatial_dims"]+2] + 5 * np.cos(beta)
        xa, ya, za = np.array([r[i*p["num_spatial_dims"]] , x_end]), np.array([r[i * p["num_spatial_dims"]+1], y_end]), np.array([r[i * p["num_spatial_dims"]+2], z_end])

        ax.plot(xa, ya, za, color=colors[i], linewidth=.5)

    # Plot Agent Positions
    ax = helper_3d_non_tuple(ax, r, p, color='m', size_s=15)

    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    plt.title(title_)
    plt.plot(pathsx,pathsy,pathsz,c='r')
    if p['save_plots']:
        #name_ = p['runs_dir']+"test/" + p['run_name'] + str(p['counter_']) + '.png'
        name_ = p['runs_dir'] + p['run_name'] + str(p['counter_']) + '.png'
        plt.savefig(name_)
    plt.show()
    plt.close()

    return

def hanging_line(point1, point2):
    a = (point2[1] - point1[1])/(np.cosh(point2[0]) - np.cosh(point1[0]))
    b = point1[1] - a*np.cosh(point1[0])
    x = np.linspace(point1[0], point2[0], 100)
    y = a*np.cosh(x) + b

    return (x,y)

def curved_line(p1, p2, neg):
    xx = np.linspace(p1[0], p2[0])
    yy = np.linspace(p1[1], p2[1])
    xx = xx**2
    yy = yy**2
    return (xx, yy)

def find_shortened_point(p1_x ,p1_y, p2_x, p2_y, rad):
    angle = np.arctan2(p2_y - p1_y, p2_x - p1_x)
    # print(f"Calced angle radians {angle}, degrees {np.degrees(angle)}")
    out_x = p1_x + rad * np.cos(angle)
    out_y = p1_y + rad * np.sin(angle)
    return out_x, out_y

def sent_messages_visual(agents, p):
    '''
        new idea: make each agent a large node in a plot, then we create a line between
        two nodes if they are communicating, but the key is that we draw lines feeding
        into that main line by the color of which models are being sent
        o > --- < o
    '''
    xtra = list(np.random.choice(range(256), size=30))
    colors = ['red', 'blue', 'green', 'orange', 'black', 'gray'] + xtra
    # colors = ['red', 'green', 'blue', 'orange', 'black'] + xtra
    c_x, c_y, r, cr = 0, 0, 1.25, 0.25
    na = len(agents)
    spaced = np.linspace(0, 2 * np.pi, na, endpoint=False)
    xx = r * np.cos(spaced)
    yy = r * np.sin(spaced)
    for i in range(p['counter_']):
        fig, ax = plt.subplots()
        # circ = Circle((c_x, c_y), r, color='gray', fill=False, linewidth=0.3, alpha=0.3)
        # ax.add_patch(circ)
        for jk, (x, y) in enumerate(zip(xx, yy)):
            agent = agents[jk]
            sent_dict = agent.sent_record[i]

            for key in sent_dict.keys():  # indent under if no work
                ''' Find big line between both agent nodes '''
                nx, ny = find_shortened_point(x, y, xx[key], yy[key], cr)
                ox, oy = find_shortened_point(xx[key], yy[key], x, y, cr)

                ''' Create short line segment between points '''
                dist = get_3d_distance_special((nx, ny), (ox, oy)) / 4
                mx, my = find_shortened_point(nx, ny, ox, oy, dist)
                jx, jy = find_shortened_point(ox, oy, nx, ny, dist)
                fx, fy = [mx, jx], [my, jy]
                plt.plot(fx, fy, color='black', linewidth=0.6)

                ''' find angle of our nx, ny point '''
                num_models = len(sent_dict[key])  # get num models
                rads = np.pi
                rad_split = rads / 4
                if num_models == 0:
                    rad_between = 0
                else:
                    rad_between = rad_split / num_models
                n_angle = np.arctan2(ny - y, nx - x)

                ''' Add model lines, mx, my and nx, ny are the points we use '''
                models = sent_dict[key]
                for mi, model in enumerate(models):
                    if mi % 2 == 0:  # evens
                        new_angle = n_angle + rad_between * mi
                    else:  # odds
                        new_angle = n_angle - rad_between * mi
                    lx = x + cr * np.cos(new_angle)
                    ly = y + cr * np.sin(new_angle)
                    fx, fy = [lx, mx], [ly, my]
                    plt.plot(fx, fy, color=colors[model], linewidth=0.5)


            lab = "Agent " + str(jk)
            ax.add_patch(Circle((x, y), cr, color=colors[jk], fill=False, label=lab))
            label = ax.annotate(str(jk), xy=(x, y), fontsize=9, ha="center")

        plt.xlim(-1.5, 1.5)
        plt.ylim(-1.5, 1.5)
        plt.grid(False)
        plt.axis('off')
        ax.set_aspect('equal')
        tittle = "Message Passing: " + str(i)
        plt.title(tittle)
        # plt.legend()
        if p['save_plots']:
            name_ = p['runs_dir'] + p['run_name'] + "/Messages/Diagram/" + str(i) + '.png'
            plt.savefig(name_)
        if p['show_plots']:
            plt.show()
        plt.close()

def agent_message_size_per_time_step(agents, p):
    colors = ['red', 'blue', 'green', 'orange', 'black', 'gray',
              'm', 'brown', 'yellow', 'teal', 'gray', 'gold', 'purple']
    fig, ax = plt.subplots()
    for i, agent in enumerate(agents):
        lab = "Agent: " + str(agent.id)
        x_vals = [num for num in range(len(agent.mem_per_time))]
        plt.plot(x_vals, agent.mem_per_time, label=lab, color=colors[i])
    plt.legend()
    plt.xlabel("Timesteps")
    plt.ylabel("Total KB")
    plt.title("Message Sharing Memory Size Per Timestep (Throughput)")

    if p['super_save']:
        name_ = p['runs_dir'] + p['run_name'] + '/Message_Passing_Bit_Rate_' + str(p['counter_']) + '.png'
        plt.savefig(name_)
    else:
        plt.show()

    plt.clf()
    plt.close()

    # return
    #
    # colors = ['red', 'blue', 'green', 'orange', 'black', 'gray']
    # fig, ax = plt.subplots()
    # for i, agent in enumerate(agents):
    #     lab = "Agent: " + str(agent.id)
    #     x_vals = [num for num in range(len(agent.my_mem_per_time))]
    #     plt.plot(x_vals, agent.my_mem_per_time, label=lab, color=colors[i])
    # plt.legend()
    # plt.xlabel("Timesteps")
    # plt.ylabel("Total KB")
    # plt.title("Message Sharing Memory Size Per Timestep (Throughput) for SELF Model")
    # plt.show()

def agent_message_sending_memory(agents, p):
    colors = ['red', 'blue', 'green', 'orange', 'black', 'gray',
              'm', 'brown', 'yellow', 'teal', 'gray', 'gold', 'purple']
    fig, ax = plt.subplots()
    fig.suptitle("Message Sharing Memory", fontsize=14)
    for i, agent in enumerate(agents):
        lab = "Agent: " + str(agent.id)
        x_vals = [num for num in range(len(agent.memory_list))]
        plt.subplot(len(agents), 1, i+1)
        # plt.bar(x_vals, agent.memory_list, label=lab, color=colors[i])
        plt.plot(x_vals, agent.memory_list, label=lab, color=colors[i])
        plt.legend()
        if i < len(agents)-1:
            plt.xticks(color='w')
        # else:
        #     ax.axes.xaxis.set_ticklabels([])
    fig.text(0.51, 0.04, "Timesteps", ha='center')
    fig.text(0.04, 0.5, "KB", va='center', rotation='vertical')

    if p['super_save']:
        name_ = p['runs_dir'] + p['run_name'] + '/Message_Sharing_Memory_Summary_' + str(p['counter_']) + '.png'
        plt.savefig(name_)
    else:
        plt.show()

    plt.clf()
    plt.close()

from scipy import spatial
def c_dist(l1,l2):
    return spatial.distance.cdist(l1,l2)
def plot_pair_dists(pairs, agent):
    title_ = "Agent " + str(agent.id) + " Pairwise Distances"
    sns.set_style(style='darkgrid', rc={'axes.facecolor': '.9', 'grid.color': '.8'})
    sns.set_palette(palette='deep')
    fig, ax = plt.subplots()
    sns.heatmap(data=pairs, cmap='Blues')
    plt.title(title_)
    plt.show()
    print(f"done")

def pairwise_distances(agents, p):
    for agent in agents:
        pairs = c_dist(np.array(agent.all_r), np.array(agent.all_r))
        plot_pair_dists(pairs, agent)

def plot_inducing_points(agents, sparse_models, sig_rad, p):
    colors = ['red', 'blue', 'green', 'orange', 'black', 'gray']
    data_points = 25  # lower shows granular sphere more
    stride = 2  # lower shows granular sphere more

    for agent in agents:
        fig = plt.figure()
        ax = fig.add_subplot(projection='3d')

        # draw cube
        r = [0, p['boundary']]
        for s, e in combinations(np.array(list(product(r, r, r))), 2):
            if np.sum(np.abs(s - e)) == r[1] - r[0]:
                ax.plot3D(*zip(s, e), color='gray')

        i_points = sparse_models[agent.id].inducing_points
        # sphere stuff
        u = np.linspace(0, 2 * np.pi, data_points)
        v = np.linspace(0, np.pi, data_points)
        for tup in i_points:
            # ax = plot_sphere(tup, sig_rad, u, v, ax, stride, colors[agent.id])
            ax.scatter(tup[0], tup[1], tup[2], color='black', s=20)
        '''
        plot_color_gradients('Diverging', ['seismic'])  # blue is first then red ends it
        '''
        import matplotlib.colors as colors
        seismic = cm.get_cmap('seismic')
        cNorm = colors.Normalize(vmin=0, vmax=len(agent.all_r))
        scalarMap = cm.ScalarMappable(norm=cNorm, cmap=seismic)
        for jk, r in enumerate(agent.all_r):
            if jk in agent.clustered_at:
                s = 20
                colorVal = 'green'
            else:
                s = 1
                colorVal = scalarMap.to_rgba(jk)
            ax.scatter(r[0], r[1], r[2], color=colorVal, cmap=seismic, s=s)

        legend_elements = [Line2D([0], [0], marker='o', color='#f0ecec', label='Inducing Points', markerfacecolor='black', markersize=7),
                           Line2D([0], [0], marker='o', color='#f0ecec', label='Clustering Occurred', markerfacecolor='green', markersize=7)]
        ax.legend(handles=legend_elements)

        title_ = "Agent: " + str(agent.id) + " has " + str(len(i_points)) + " inducing points"
        plt.title(title_)

        if p['super_save']:
            name_ = p['runs_dir'] + p['run_name'] + '/Paths/Agent_' + str(agent.id) + "_epochs_" + str(p['counter_']) + '.png'
            plt.savefig(name_)
        else:
            plt.show()

        plt.clf()
        plt.close()

        dists = []
        for prev, cur in zip(i_points, i_points[1:]):
            dist = get_3d_distance_special(prev, cur)
            dists.append(dist)
        avg_dist = sum(dists) / len(dists)
        print(f"Agent: {agent.id}'s inducing points have an average distance of {avg_dist} between them")

def temporary_times_comps(c_exact_times, c_opt_times, agents, p):
    if p['run_cent_gpr']:
        plt.plot(c_exact_times, label='Centralized Exact GPR', color='#2A2B2DFF')#'#404040')
    if p['run_cent_opt_sgpr']:
        plt.plot(c_opt_times, label='Centralized Optimized Sparse', color='red')

    avg_times = []
    for i in range(len(agents[0].all_sgpr_times)):
        all_times = [agent.all_sgpr_times[i] for agent in agents]
        avg_time = sum(all_times) / len(all_times)
        avg_times.append(avg_time)
    lab = str(len(agents)) + " agent(s) average parallel times"
    plt.plot(avg_times, label=lab, color='#2DA8D8FF')
    plt.legend()
    plt.title("Model Time Comparisons")
    plt.xlabel("Timesteps")
    plt.ylabel("Time in Seconds")

    if p['super_save']:
        name_ = p['runs_dir'] + p['run_name'] + '/Computational_times_' + str(p['counter_']) + '.png'
        plt.savefig(name_)
    else:
        plt.show()

    plt.clf()
    plt.close()


def plot_sphere(center, rad, u, v, ax, stride, color_):
    x = center[0] + rad * np.outer(np.cos(u), np.sin(v))
    y = center[1] + rad * np.outer(np.sin(u), np.sin(v))
    z = center[2] + rad * np.outer(np.ones(np.size(u)), np.cos(v))
    ax.plot_surface(x, y, z, rstride=stride, cstride=stride, color=color_, linewidth=0, alpha=0.2)
    return ax

def drawSphere(xCenter, yCenter, zCenter, r):
    #draw sphere
    u, v = np.mgrid[0:2*np.pi:20j, 0:np.pi:10j]
    x=np.cos(u)*np.sin(v)
    y=np.sin(u)*np.sin(v)
    z=np.cos(v)
    # shift and scale sphere
    x = r*x + xCenter
    y = r*y + yCenter
    z = r*z + zCenter
    return (x,y,z)


def plot_3d_agents_message_passing(agents, old_maps, p):
    fig = plt.figure()
    ax = fig.add_subplot(projection='3d')

    # draw cube
    r = [0, p['boundary']]
    for s, e in combinations(np.array(list(product(r, r, r))), 2):
        if np.sum(np.abs(s - e)) == r[1] - r[0]:
            ax.plot3D(*zip(s, e), color='gray')

    # Plot Agent Orientations
    # plot agent names and which models they have
    names = ['Agent 0 has models ', 'Agent 1 has models ', 'Agent 2 has models ', 'Agent 3 has models ']
    for i, agent in enumerate(agents):
        names[i] = names[i] + str(old_maps[i].keys())
    colors = ['red', 'blue', 'green', 'orange', 'black', 'gray']
    tip_num = 5
    for i, agent in enumerate(agents):
        x, y, z = agent.current_position[0], agent.current_position[1], agent.current_position[2]
        alpha = agent.current_heading[0]
        beta = agent.current_heading[1]
        x_end = agent.current_position[0] + tip_num * np.cos(alpha) + np.sin(beta)
        y_end = agent.current_position[1] + tip_num * np.sin(alpha) + np.sin(beta)
        z_end = agent.current_position[2] + tip_num * np.cos(beta)
        xa, ya, za = np.array([ [x, x_end], [y, y_end], [z, z_end] ])

        # print(f"Agent id: {agent.id} has color {colors[i]}")
        (xs, ys, zs) = drawSphere(x, y, z, p['neighbor_radius'])
        ax.plot_wireframe(xs, ys, zs, color=colors[i], linewidth=0.2, alpha=0.6)

        for ii, oa in enumerate(agents):
            if ii == i:
                continue  # self agent
            close_bool = check_if_agents_in_neighborhood(agent.current_position, oa.current_position, p)
            if close_bool:  # meaning they are in the same neighborhood
                # draw line between the two showing they are communicating
                lx = [agent.current_position[0], oa.current_position[0]]
                ly = [agent.current_position[1], oa.current_position[1]]
                lz = [agent.current_position[2], oa.current_position[2]]
                ax.plot(lx, ly, lz, color='m', linewidth=0.5, alpha=0.8)
        ax.plot(xa, ya, za, color=colors[i], linewidth=1)  # plot line of pose
        ax.scatter(x, y, z, s=25, c=colors[i], alpha=None, label=names[i])  # plot agent's point in space

    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    ax.set_xlim(0, p['boundary'])
    ax.set_ylim(0, p['boundary'])
    ax.set_zlim(0, p['boundary'])
    title_ = "Current Message Passing Status " + str(p['counter_'])
    plt.title(title_)
    plt.legend()
    if p['save_plots']:
        name_ = p['runs_dir'] + p['run_name'] + "/Messages/Motion/" + str(p['counter_']) + '.png'
        plt.savefig(name_)
    if p['show_plots']:
        plt.show()
    plt.close()

def check_if_agents_in_neighborhood(ag_pos_1, ag_pos_2, p):
    '''
        This method simply checks to see if the the two agents are within the predetermined
        communication range with each other. Check the distance between the two agent's current
        position. This is an Oracle type procedure, this cannot be used in the modeling step,
        only to allow the simulation to simulate a true decentralized process with neighborhoods
    '''
    nr = p['neighbor_radius']
    dist = get_3d_distance_special(ag_pos_1, ag_pos_2)
    if dist > nr:  # meaning the distance between the two agents is greater than the neighborhood radius
        return False
    else:
        return True

def get_3d_distance_special(point_1, point_2):
    '''
        point_1: comes in as some dimensional tuple (x,y,z) etc could be (x,y)
        point_2: comes in as some dimensional tuple (x,y,z) etc could be (x,y)
        return dist: returns the Euclidean distance between the two points
    '''
    dist = np.sqrt(sum([ (p1 - p2)**2 for (p1, p2) in zip(point_1, point_2) ]))
    return dist

def get_matlab_param():
    param_err = [
        100.0654, 92.87378, 77.43788, 73.27118, 65.97569, 63.18511, 63.82845, 65.13179, 66.57149, 68.40105, 71.23391,
        76.08801, 84.47108, 98.04572, 117.5478, 141.6552, 166.9515, 189.2169, 205.2496, 213.9068, 215.8825, 212.7743,
        206.2769, 197.7764, 188.2624, 178.3846, 168.5501, 158.9889, 149.8257, 141.1236, 132.9025, 125.1608, 117.8867,
        111.0656, 104.6685, 98.668, 93.03601, 87.74915, 82.78571, 78.12288, 73.74123, 69.62452, 65.75747, 62.12244,
        58.70799, 55.50003, 52.4883, 49.66553, 47.02687, 44.57439, 42.32407, 40.30692, 38.54126, 37.0136, 35.70042,
        34.57318, 33.60602, 32.77449, 32.0449, 31.38569, 30.7706, 30.16652, 29.54336, 28.87902, 28.16202, 27.391,
        26.56965, 25.70576, 24.81139, 23.89961, 22.9876, 22.08699, 21.20949, 20.36533, 19.55666, 18.78548, 18.05632,
        17.36861, 16.72229, 16.11475, 15.54875, 15.02709, 14.5457, 14.09787, 13.6795, 13.28844, 12.92367, 12.58559,
        12.27201, 11.9804, 11.71227, 11.46691, 11.2496, 11.05795, 10.88532, 10.72827, 10.58553, 10.45769, 10.3461,
        10.24853, 10.1647
    ]
    return param_err

def get_matlab_semi():
    semi_err = [
        100.108, 92.86677, 77.43035, 73.28697, 66.008, 63.22099, 63.85742, 65.15818, 66.59686, 68.4287, 71.26655,
        76.12743, 84.51679, 98.09908, 117.6066, 141.7151, 167.0072, 189.2646, 205.2863, 213.9309, 215.8944, 212.7765,
        206.2722, 197.7676, 188.2513, 178.3716, 168.5346, 158.9688, 149.7977, 141.084, 132.8464, 125.0822, 117.7793,
        110.9222, 104.4815, 98.42693, 92.73105, 87.37223, 82.32658, 77.57158, 73.09345, 68.87036, 64.88791, 61.12953,
        57.57943, 54.22761, 51.0667, 48.09223, 45.2934, 42.67784, 40.26761, 38.09835, 36.19291, 34.53348, 33.09198,
        31.8405, 30.75403, 29.79846, 28.94898, 28.18222, 27.45864, 26.74644, 26.02674, 25.28392, 24.50258, 23.67414,
        22.80227, 21.89742, 20.97209, 20.04021, 19.11646, 18.21429, 17.34425, 16.51226, 15.72116, 14.97405, 14.27151,
        13.61127, 12.99173, 12.41168, 11.8704, 11.36821, 10.90506, 10.47941, 10.08722, 9.726184, 9.394303, 9.091792,
        8.815913, 8.564684, 8.339137, 8.139653, 7.969616, 7.830743, 7.73334, 7.678852, 7.651488, 7.642336, 7.645986,
        7.662435, 7.687281
    ]
    return semi_err

def get_matlab_non():
    non_err = [
        146.8331, 147.0146, 146.9349, 146.5775, 145.9379, 145.0213, 143.8467, 142.4383, 140.8225, 139.0297, 137.0894,
        135.0371, 132.9068, 130.735, 128.5429, 126.3671, 124.229, 122.1449, 120.139, 118.2276, 116.4206, 114.722,
        113.136, 111.6774, 110.3507, 109.1402, 108.0671, 107.1298, 106.2884, 105.5438, 104.8927, 104.3288, 103.8313,
        103.3875, 102.9818, 102.6152, 102.2906, 101.9893, 101.7072, 101.441, 101.1869, 100.9452, 100.7156, 100.4996,
        100.2909, 100.0886, 99.89233, 99.69612, 99.5036, 99.31632, 99.13396, 98.95538, 98.77655, 98.58894, 98.40983,
        98.27258, 98.07849, 97.84302, 97.57883, 97.28873, 96.9731, 96.62741, 96.25325, 95.8547, 95.43223, 94.98474,
        94.51466, 94.02395, 93.5118, 92.97776, 92.42747, 91.86288, 91.28565, 90.6978, 90.10159, 89.49842, 88.88784,
        88.27462, 87.66217, 87.05283, 86.44858, 85.85132, 85.26293, 84.68466, 84.11876, 83.56814, 83.03471, 82.52084,
        82.02872, 81.55942, 81.11365, 80.69225, 80.29634, 79.92708, 79.5855, 79.27238, 78.98811, 78.73318, 78.50854,
        78.31258, 78.14306
    ]
    return non_err

def get_matlab_list(l_len):
    if l_len > 120:
        matlab_list = [
            146.8331,
            147.0146,
            146.9349,
            146.5775,
            145.9379,
            145.0213,
            143.8467,
            142.4383,
            140.8225,
            139.0297,
            137.0894,
            135.0371,
            132.9068,
            130.7350,
            128.5429,
            126.3671,
            124.2290,
            122.1449,
            120.1390,
            118.2276,
            116.4206,
            114.7220,
            113.1360,
            111.6774,
            110.3507,
            109.1402,
            108.0671,
            107.1298,
            106.2884,
            105.5438,
            104.8927,
            104.3288,
            103.8313,
            103.3875,
            102.9818,
            102.6152,
            102.2906,
            101.9893,
            101.7072,
            101.4410,
            101.1869,
            100.9452,
            100.7156,
            100.4996,
            100.2909,
            100.0886,
            99.8923,
            99.6961,
            99.5036,
            99.3163,
            99.1340,
            98.9554,
            98.7765,
            98.5889,
            98.4098,
            98.2726,
            98.0785,
            97.8430,
            97.5788,
            97.2887,
            96.9731,
            96.6274,
            96.2533,
            95.8547,
            95.4322,
            94.9847,
            94.5147,
            94.0239,
            93.5118,
            92.9778,
            92.4275,
            91.8629,
            91.2857,
            90.6978,
            90.1016,
            89.4984,
            88.8878,
            88.2746,
            87.6622,
            87.0528,
            86.4486,
            85.8513,
            85.2629,
            84.6847,
            84.1188,
            83.5681,
            83.0347,
            82.5208,
            82.0287,
            81.5594,
            81.1136,
            80.6923,
            80.2963,
            79.9271,
            79.5855,
            79.2724,
            78.9881,
            78.7332,
            78.5085,
            78.3126,
            78.1431,
            77.9989,
            77.8796,
            77.7847,
            77.7130,
            77.6624,
            77.6324,
            77.6237,
            77.6308,
            77.6496,
            77.6769,
            77.7095,
            77.7437,
            77.7758,
            77.8029,
            77.8259,
            77.8420,
            77.8440,
            77.8353,
            77.8146,
            77.7778,
            77.7228,
            77.6477,
            77.5510,
            77.4321,
            77.2906,
            77.1267,
            76.9394,
            76.7283,
            76.4931,
            76.2344,
            75.9529,
            75.6496,
            75.3256,
            74.9821,
            74.6208,
            74.2431,
            73.8507,
            73.4454,
            73.0290,
            72.6032,
            72.1699,
            71.7309,
            71.2880,
            70.8428,
            70.3971,
            69.9525,
            69.5104,
            69.0723,
            68.6397,
            68.2136,
            67.7952,
            67.3857,
            66.9860,
            66.5971,
            66.2200,
            65.8557,
            65.5052,
            65.1693,
            64.8492,
            64.5456,
            64.2595,
            63.9919,
            63.7436,
            63.5156,
            63.3089,
            63.1247,
            62.9643,
            62.8285,
            62.7180,
            62.6333,
            62.5747,
            62.5425,
            62.5369,
            62.5578,
            62.6055,
            62.6798,
            62.7808,
            62.9082,
            63.0617,
            63.2410,
            63.4456,
            63.6750,
            63.9286,
            64.2059,
            64.5061,
            64.8285,
            65.1722,
            65.5366,
            65.9208,
            66.3239,
            66.7449,
            67.1830,
            67.6373,
            68.1067,
            68.5903,
            69.0870,
            69.5959,
            70.1157,
            70.6453,
            71.1835
        ]
    else:
        matlab_list = [
            146.8331,
            147.0146,
            146.9349,
            146.5775,
            145.9379,
            145.0213,
            143.8467,
            142.4383,
            140.8225,
            139.0297,
            137.0894,
            135.0371,
            132.9068,
            130.7350,
            128.5429,
            126.3671,
            124.2290,
            122.1449,
            120.1390,
            118.2276,
            116.4206,
            114.7220,
            113.1360,
            111.6774,
            110.3507,
            109.1402,
            108.0671,
            107.1298,
            106.2884,
            105.5438,
            104.8927,
            104.3288,
            103.8313,
            103.3875,
            102.9818,
            102.6152,
            102.2906,
            101.9893,
            101.7072,
            101.4410,
            101.1869,
            100.9452,
            100.7156,
            100.4996,
            100.2909,
            100.0886,
            99.8923,
            99.6961,
            99.5036,
            99.3163,
            99.1340,
            98.9554,
            98.7765,
            98.5889,
            98.4098,
            98.2726,
            98.0785,
            97.8430,
            97.5788,
            97.2887,
            96.9731,
            96.6274,
            96.2533,
            95.8547,
            95.4322,
            94.9847,
            94.5147,
            94.0239,
            93.5118,
            92.9778,
            92.4275,
            91.8629,
            91.2857,
            90.6978,
            90.1016,
            89.4984,
            88.8878,
            88.2746,
            87.6622,
            87.0528,
            86.4486,
            85.8513,
            85.2629,
            84.6847,
            84.1188,
            83.5681,
            83.0347,
            82.5208,
            82.0287,
            81.5594,
            81.1136,
            80.6923,
            80.2963,
            79.9271,
            79.5855,
            79.2724,
            78.9881,
            78.7332,
            78.5085,
            78.3126,
            78.1431
        ]
    return matlab_list
