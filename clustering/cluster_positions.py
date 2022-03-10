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
    data_r = data[:, 0]  #data.real
    data_i = data[:, 1]  #data.imag
    # data = np.stack((data_r, data_i), axis=1)
    # print("Data shape: %s" % str(data.shape))
    # bandwidth = 2

    # model = ms.MeanShift(kernel_func=ms.flat_kernel, bandwidth=3, n_jobs=-1)  # ms.gaussian_kernel
    # labels = model.fit_predict(data)

    # IMPORTANT: Radial Kernel Clustering
    # print(f"Significance Radius: {p['sig_radius']}")
    # K = create_K_GPR_matrix(data, p)
    # K = p['Cent_K_nn']
    # print(f"K shape from central: {K.shape}")
    # centroids, clusters = radial_kernel_clustering(K, data, p['sig_radius'], show_plot=show_plots)
    centroids, clusters = radial_clustering(data, p['sig_radius'], show_plot=show_plots)
    stacked_cent = np.stack(centroids)

    num_cluster = stacked_cent.shape[0]  #len(set(labels))
    print(f"Agent {ag_id} clustering results in {num_cluster} clusters)")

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



'''
    Newest problem with the stupid 3D upper bound is that when the sphere intersections
    barely pass the boundary edge then we move on as normal, but we aren't accounting
    the the depth problem in this case. While the xy intersection point covers the 
    whole space, when we move up a whole radius then we are missing when the sphere
    decreases back towards the plane where the sphere center is at and we are missing
    a whole chunk of space between those plane levels. Not sure how to proceed, maybe
    trying the cube full of points and using that method to finding the visual solution.
    No idea how to translate it into the 3D equation.
'''

def calc_sphere_packing_max(b, r):
    '''
        This is based on the Kelper conjecture that the max packing density of spheres in a container is
        pi/(18)^(1/2), 4 spheres fit in the cube that can be made for optimal packing
    '''
    ''' 
        Each cube is made up of 4 spheres, one side length of this cube can be described by 2 * sqrt(2) * r = l
        The volume of this cube of spheres can be described by l^3
        The volume of an individual sphere is V = 4/3 * pi * r^3
        The volume of N number of spheres is VT = N * 4/3 * pi * r^3
        Packing density ratio can be found by calculating the total volume of the container 
        (for cube L^3 when L is side length) and the total volume of all spheres (not the cube of spheres) 
        which is VT (when N is the number of spheres in the container) so Pack_density_ratio = VT / L^3
    '''
    opt_pack_density = np.pi / np.sqrt(18)  # keplers optimal packing density
    total_cube_vol = b**3
    optimal_sphere_vol = total_cube_vol * opt_pack_density  # total volume of all spheres
    number_optimally_packed_spheres = optimal_sphere_vol / ( (4/3) * np.pi * r**3 )  # total sphere volume / individual sphere volume
    return number_optimally_packed_spheres

def other_stuffing(b, r):
    base = b / (2 * r)
    cubic = 1 * base**3 * 8     # 8 is for the number of squares in a cubic volume of our unit cube
    squared = 6 * base**2 * 2   # 6 is for the number of faces, and 2 is how much volume is taken up on each face of unit cube
    single = 12 * base**1 * 0.5 # 12 is the number of edges/lines, 0.5 is the amount of volume taken up on an edge
    zero_th = 8 * base**0 * (1/8) # 8 is the number of corners, and they each have an extra 1/8 spherical volume
    num_spheres = cubic + squared + single + zero_th
    return num_spheres

def optimal_sphere_stuffing(b, r):
    '''
        This is my development of how to compute the packing density of the spheres we can put in a container
        given our unique clustering technique. We are allow to 'stuff' more spheres than can usually fit in a
        physical circumstance. We use the same logic as the max packing density and use that to compute the
        coefficient that is the highest number of spheres that can fit in a container.
    '''
    s_vol = ((4 / 3) * np.pi * r ** 3)  # volume of a sphere

    cubic_ratio = (8 * s_vol) / (2 * r)**3
    face_ratio = (2 * s_vol) / (2 * r)**2
    edge_ratio = (0.5 * s_vol) / (2 * r)**1
    corner_ratio = s_vol

    total_cube_vol = b**3
    total_face_area = 6 * b**2              # 6 faces on a cube, and a face's surface area is length^2
    total_edge_area = 12 * b                # 12 edges/lines on a cube, edge length is just length

    total_sphere_area = cubic_ratio * total_cube_vol + face_ratio * total_face_area + edge_ratio * total_edge_area + corner_ratio
    num_spheres = total_sphere_area / s_vol
    return num_spheres

def get_2d_spheres(b, r):
    spheres = (1 * (b / (2 * r))**2 * 4) + (4 * (b / (2 * r))**1 * 1) + (4 * (b / (2 * r))**0 * (1/4))
    return spheres


import sys
def compute_inducing_point_bound(p):
    # plot_sphere_packing_cube(p)
    print(f"Boundary space is a cube with w,l, and h of {p['boundary']} meters")
    significance_factor, length_scale, sigma_f, sig_rad = determine_sig_rad(p)
    if p['num_spatial_dims'] == 3:  # 3D
        # main_upper(p)
        # p['boundary'] = 6
        # sig_rad = 2.02 #.5 #.77

        ''' 2D CASE '''
        # two_D_main(p['boundary'], sig_rad)
        two_d_spheres = get_2d_spheres(p['boundary'], sig_rad)
        print(f"Stuffing of 2D spheres: {two_d_spheres}")
        ''' 2D CASE '''

        sphere_packing_max = calc_sphere_packing_max(p['boundary'], sig_rad)
        print(f"Optimal number of spheres that can be PACKED in the cube: {sphere_packing_max}")
        sphere_stuffing_max = optimal_sphere_stuffing(p['boundary'], sig_rad)
        print(f"UPPER number of spheres that can be STUFFED in the cube: {sphere_stuffing_max}")
        other_sphere_stuffing = other_stuffing(p['boundary'], sig_rad)
        print(f"UPPER number of spheres that can be OTHER STUFFED in the cube: {other_sphere_stuffing}")

        # third_try_visual_test_3D(sig_rad, p, plot=False)
        second_try_visual_test_3D(sig_rad, p, plot=False)
        # spheres = sphere_equation_3D(sig_rad, p)
        num_spheres = new_sphere_eq(sig_rad, p)
        ''' 
            For b=50 and sig_rad = 2.5
            Total number of visual spheres: 10017
            New Equation calculated number of spheres is 9261 --- 
         '''
    else:
        # sphere_stuffing_max = two_D_main(p['boundary'], sig_rad)
        #this might be wrong
        sphere_stuffing_max = get_2d_spheres(p['boundary'], sig_rad)
    # sys.exit(0)
    return sphere_stuffing_max

def new_sphere_eq(r, p):
    ci = get_circle_intersection(r)
    b = p['boundary']
    s = math.floor(b / r) + 1

    d_n = r * (s - 1) + ci
    v = 2 * (1 - math.floor(d_n / b))

    d_c = np.sqrt(2 * (r * (s - 1) - b) ** 2)
    a_c = math.ceil((1 / (1 + np.exp(-np.abs(math.floor(d_c / r))))) - 0.5) * math.ceil((1 / (1 + np.exp(-np.abs(d_c - r)))) - 0.5)

    t_s = ((s**2 + (s - 1) * v + a_c) - 1) * (1 - math.floor(d_n / b))

    spheres = s ** 3 + s * (s - 1) * v + s * a_c + t_s
    print(f"New Equation calculated number of spheres is {spheres} --- ")
    return spheres


def sphere_equation_3D(r, p):
    ci = get_circle_intersection(r)
    b = p['boundary']
    s = math.ceil(b / r)
    d_n = r * (s - 1) + ci
    v = 2 * (1 - math.floor(d_n / b))

    d_c = np.sqrt( 2 * (r * (s - 1) - b)**2 )
    a_c = math.ceil((1 / (1 + np.exp(-np.abs(math.floor(d_c / r))))) - 0.5) * math.ceil((1 / (1 + np.exp(-np.abs(d_c - r)))) - 0.5)

    spheres = s**3 + s * (s - 1) * v + s * a_c
    print(f"Computer number of spheres is {spheres} --- ")
    return spheres

def third_try_visual_test_3D(r, p, plot=True):
    b = p['boundary']
    spheres = cube_of_points_method(r, b, p, plot)
    check_coverage(spheres, r, 0, p['boundary'])
    if plot:
        plot_sphere_individually(spheres, r, p, plot_centers_only=True)
    print(f"Thirdy try visual test number of spheres: {len(spheres)}")

def cube_of_points_method(r, b, p, plot=True):
    point_cube = get_cube_points(b, p, plot=False)
    ''' Try version where we get other spheres '''
    spheres = calculate_all_spheres(r, p)
    if plot:
        print("PLOTTING POINTS RECEIVED FROM VISUAL TRY 2")
        plot_sphere_individually(spheres, r, p, plot_centers_only=True)
        print("PLOTTING POINTS RECEIVED FROM VISUAL TRY 2")
    for sphere in spheres:
        point_cube = remove_points_in_new_sphere(sphere, r, point_cube)
    spheres_to_add = place_spheres(point_cube, r, b, p, plot)
    if len(spheres_to_add) > 0:
        print(f"Had to add {len(spheres_to_add)} sphere(s) using the point cube method -------------- ")
    spheres = spheres + spheres_to_add
    return spheres

def place_spheres(point_cube, r, b, p, plot=True):
    if plot:
        plot_point_cloud(point_cube, p)
    spheres = []
    while len(point_cube) > 0:
        lowest_z_points = get_lowest_dim_points(point_cube, 2)
        lowest_y_points = get_lowest_dim_points(lowest_z_points, 1)
        first_lowest = min(lowest_y_points, key=lambda item: item[0])
        spheres.append(first_lowest)
        point_cube = remove_points_in_new_sphere(first_lowest, r, point_cube)
        if plot and len(point_cube) > 0:
            plot_point_cloud(point_cube, p)
    return spheres

def get_lowest_dim_points(points, dim):
    new_points = []
    point_min = min(points, key=lambda item: item[dim])[dim]
    for point in points:
        if point[dim] == point_min:
            new_points.append(point)
    return new_points

def get_cube_points(b, p, plot=True):
    start, end, num = 0, b, 50
    x = np.linspace(start, end, num=num)
    y = np.linspace(start, end, num=num)
    z = np.linspace(start, end, num=num)
    points = []
    for i in z:
        for j in y:
            for k in x:
                points.append((k, j, i))
    if plot:
        plot_point_cloud(points, p)
    return points


def second_try_visual_test_3D(rad, p, plot_all_at_once=True, plot=True):
    spheres = calculate_all_spheres(rad, p)
    # check_coverage(spheres, rad, 0, p['boundary'])
    if plot:
        if plot_all_at_once:
            plot_sphere_individually(spheres, rad, p, plot_centers_only=False)
        else:
            for i, sphere in enumerate(spheres):
                spheres_to_plot = spheres[:(i+1)]
                plot_sphere_individually(spheres_to_plot, rad, p)
    print(f"Total number of visual spheres: {len(spheres)}")


def calculate_all_spheres(rad, p):
    planes, depths = [], []
    simple_num = math.ceil(p['boundary'] / rad)
    if (p['boundary'] % rad) == 0:  # meaning its going to fit perfectly and land on the boundaries
        simple_num += 1
    start_x, start_y, start_z = 0, 0, 0
    for i in range(simple_num):
        plane, depth = create_xy_plane(rad, start_z, p)
        planes = planes + plane
        depths = depths + depth
        start_z += rad
    # top_plane = calculate_top_plane(rad, plane, p)
    top_plane = create_top_plane(rad, plane, p)
    planes = planes + top_plane
    return planes

def create_xy_plane(rad, start_z, p):
    ''' Create simply filled plane '''
    simple_plane = make_simple_plane(rad, start_z, p)
    plane_with_intersections, boundary_bool = add_plane_intersections(simple_plane, rad, start_z, p)
    # return plane_with_intersections
    plane_with_corner = add_plane_corner(simple_plane, rad, start_z, boundary_bool, p)

    depth_spheres = []
    if len(plane_with_intersections) == len(simple_plane): # meaning no intersections added
        ''' Checking for depth intersection edge case '''

        depth_spheres = find_depth_intersection_case(simple_plane, rad, p)
        # plane_with_intersections = plane_with_intersections + depth_spheres

    return (plane_with_intersections + plane_with_corner), depth_spheres

def find_depth_intersection_case(plane, rad, p):
    b = p['boundary']
    ''' we can safely find edges because the simple plane will only ever be input here '''
    x_edges, y_edges = find_xy_edge_spheres(plane, rad, p)
    depth_int = []
    for previous, current in zip(x_edges, x_edges[1:]):
        top_x = (previous[0], previous[1], (previous[2] + rad))
        p1, p2 = trilaterate(np.array(previous), np.array(current), np.array(top_x), rad, rad, rad)
        inters = [tuple(p1), tuple(p2)]
        chosen_point = max(inters, key=lambda item: item[0])
        depth_int.append(chosen_point)
    for previous, current in zip(y_edges, y_edges[1:]):
        top_x = (previous[0], previous[1], (previous[2] + rad))
        p1, p2 = trilaterate(np.array(previous), np.array(current), np.array(top_x), rad, rad, rad)
        inters = [tuple(p1), tuple(p2)]
        chosen_point = max(inters, key=lambda item: item[1])
        depth_int.append(chosen_point)

    return depth_int

def make_simple_plane(rad, start_z, p):
    y = 0
    plane = []
    simple_num = math.ceil(p['boundary'] / rad)
    if (p['boundary'] % rad) == 0:  # meaning its going to fit perfectly and land on the boundaries
        simple_num += 1
    for i in range(simple_num):
        x = 0
        for j in range(simple_num):
            plane.append((x, y, start_z))
            x = x + rad
        y = y + rad
    return plane

def add_plane_corner(plane, rad, start_z, boundary_bool, p):
    if boundary_bool:
        return [(p['boundary'], p['boundary'], start_z)]
    copied_plane = copy.deepcopy(plane)
    last_sphere = copied_plane[-1]  # grab coords of last sphere on this plane
    corner_dist = get_3d_distance_special( last_sphere, (p['boundary'], p['boundary'], start_z) )
    if corner_dist > rad:  # meaning we have an empty space in the corner
        x_val = rad * np.cos(np.pi / 4)
        y_val = rad * np.sin(np.pi / 4)
        corn_x = last_sphere[0] + x_val
        corn_y = last_sphere[1] + y_val
        #copied_plane.append((corn_x, corn_y, start_z))
        return [(corn_x, corn_y, start_z)]
    else:
        corner_spheres = []
        corner_spheres = check_crummy_z_corner_case(plane, rad, start_z, p)
        return corner_spheres

def check_crummy_z_corner_case(plane, rad, curr_z, p):
    copied_plane = copy.deepcopy(plane)
    last_sphere = copied_plane[-1]  # grab coords of last sphere on this plane
    if (last_sphere[2] + rad) > p['boundary']:
        # this is the case where we are about to surpass the top boundary, this case gets handled by top plane code
        return []
    ''' We assume that the row above us will have centers placed at our same positions exactly one radius above '''
    circle_center_of_sphere_intersection = (last_sphere[0], last_sphere[1], (last_sphere[2] + (rad/2)))
    corner_point = (p['boundary'], p['boundary'], (last_sphere[2] + (rad/2)))
    intersecting_circle_rad = np.sqrt(rad**2 - (rad/2)**2)
    corner_dist = get_3d_distance_special(circle_center_of_sphere_intersection, corner_point)
    if corner_dist > intersecting_circle_rad:
        ccosi = circle_center_of_sphere_intersection
        icr = intersecting_circle_rad
        new_x, new_y = find_shortened_point(ccosi[0], ccosi[1], corner_point[0], corner_point[1], icr)
        return [(new_x, new_y, ccosi[2])]
    else:
        return []

def find_shortened_point(p1_x ,p1_y, p2_x, p2_y, rad):
    angle = np.arctan2(p2_y - p1_y, p2_x - p1_x)
    # print(f"Calced angle radians {angle}, degrees {np.degrees(angle)}")
    out_x = p1_x + rad * np.cos(angle)
    out_y = p1_y + rad * np.sin(angle)
    return out_x, out_y


def add_plane_intersections(plane, rad, start_z, p):
    boundary_bool = False
    b = p['boundary']
    x_edges, y_edges = find_xy_edge_spheres(plane, rad, p)
    ci = get_circle_intersection(rad)
    intersections = []
    for previous, current in zip(x_edges, x_edges[1:]):
        if (previous[0] + rad) == p['boundary']:  # case where sphere sits on boundary space in x-dim
            ''' 
                This case keeps us consistent in treating exact sphere placement as infinitely
                small such that we must act as if a sphere can have a radius extending to a point
                and another sphere can have that same point as a center
            '''
            new_prev = ((previous[0] + rad), previous[1], previous[2])
            new_curr = ((current[0] + rad), current[1], current[2])
            intersections.append(new_prev)
            intersections.append(new_curr)
            boundary_bool = True
        else:
            y_dist = get_3d_distance_special(previous, current) / 2  # divide by 2 to get the correct y val
            new_sphere = ( (previous[0] + ci), (previous[1] + y_dist), start_z )
            if new_sphere[0] <= b and new_sphere[1] <= b and new_sphere[2] <= b:
                intersections.append(new_sphere)

    for previous, current in zip(y_edges, y_edges[1:]):
        if (previous[1] + rad) == p['boundary']:  # case where sphere sits on boundary space in y-dim
            ''' 
                This case keeps us consistent in treating exact sphere placement as infinitely
                small such that we must act as if a sphere can have a radius extending to a point
                and another sphere can have that same point as a center
            '''
            new_prev = (previous[0], (previous[1] + rad), previous[2])
            new_curr = (current[0], (current[1] + rad), current[2])
            intersections.append(new_prev)
            intersections.append(new_curr)
            boundary_bool = True
        else:
            x_dist = get_3d_distance_special(previous, current) / 2  # divide by 2 to get the correct x val
            new_sphere = ((previous[0] + x_dist), (previous[1] + ci), start_z)
            if new_sphere[0] <= b and new_sphere[1] <= b and new_sphere[2] <= b:
                intersections.append(new_sphere)

    # plot_sphere_individually(intersections, rad, p, plot_centers_only=True)
    # plot_sphere_individually([], rad, p, plot_centers_only=True)
    return (plane + intersections), boundary_bool

def find_xy_edge_spheres(plane, rad, p):
    x_edges, y_edges = [], []
    max_x = max([sphere[0] for sphere in plane])
    max_y = max([sphere[1] for sphere in plane])
    for i, sphere in enumerate(plane):
        x, y, z = sphere
        if x == max_x:
            x_edges.append(sphere)
        if y == max_y:
            y_edges.append(sphere)
    # plot_sphere_individually(x_edges, rad, p, plot_centers_only=True)
    # plot_sphere_individually(y_edges, rad, p, plot_centers_only=True)
    # plot_sphere_individually([], rad, p, plot_centers_only=True)
    return x_edges, y_edges

def plot_sphere_individually(spheres, rad, p, plot_centers_only=True):
    colors = ['red', 'green', 'blue', 'orange', 'black', 'pink', 'yellow', 'brown', 'teal', 'gold']
    fig = plt.figure()
    ax = fig.add_subplot(projection='3d')
    data_points = 25  # lower shows granular sphere more
    stride = 2  # lower shows granular sphere more

    # draw cube
    ax = draw_the_cube(ax, p)
    # sphere stuff
    u = np.linspace(0, 2 * np.pi, data_points)
    v = np.linspace(0, np.pi, data_points)
    for i, sphere in enumerate(spheres):
        if plot_centers_only:
            ax.scatter(sphere[0], sphere[1], sphere[2], color=colors[i % len(colors)], s=40)
        else:
            ax = plot_sphere(sphere, rad, u, v, ax, stride, colors, i)
    tittle = str(len(spheres)) + " Spheres With Radius " + str(rad)
    plt.title(tittle)
    plt.show()

def plot_point_cloud(plot_list, p):
    print("Drawing point cloud...")
    fig = plt.figure()
    ax = fig.add_subplot(projection='3d')
    # draw cube
    ax = draw_the_cube(ax, p)
    for point in plot_list:
        ax.scatter(point[0], point[1], point[2], s=10)
    plt.title("Point Cloud")
    plt.show()

def draw_the_cube(ax, p):
    r = [0, p['boundary']]
    for s, e in combinations(np.array(list(product(r, r, r))), 2):
        if np.sum(np.abs(s - e)) == r[1] - r[0]:
            ax.plot3D(*zip(s, e), color='gray')
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    return ax


def create_top_plane(rad, curr_highest_plane, p):
    # plot_sphere_individually(curr_highest_plane, rad, p, plot_centers_only=False)
    # plot_sphere_individually(curr_highest_plane, rad, p, plot_centers_only=True)

    added_spheres = principled_top(rad, curr_highest_plane, p)

    # points = point_cloud_top_plane(rad, curr_highest_plane, p)
    # added_spheres = determine_new_top_spheres(points, rad, p)

    return added_spheres

def principled_top(rad, plane, p):
    # plot_sphere_individually(plane, rad, p, plot_centers_only=False)


    return []

def determine_new_top_spheres(points, rad, p):
    points = remove_high_points(points, p)
    if len(points) == 0:
        return []
    # plot_point_cloud(points, p)
    new_spheres = []
    still_points = True
    while still_points:
        lowest_y_points = get_lowest_y_points(points)
        first_lowest = min(lowest_y_points, key=lambda item: item[0]) #item[-1])
        new_spheres.append(first_lowest)
        points = remove_points_in_new_sphere(first_lowest, rad, points)
        # plot_point_cloud(points, p)
        if len(points) == 0:
            still_points = False

    # plot_sphere_individually(new_spheres, rad, p, plot_centers_only=False)
    return new_spheres

def remove_high_points(points, p):
    new_points = []
    for point in points:
        if point[2] <= p['boundary']:
            new_points.append(point)
    return new_points

def get_lowest_y_points(points):
    new_points = []
    y_min = min(points, key=lambda item: item[1])[1]
    for point in points:
        if point[1] == y_min:
            new_points.append(point)
    return new_points

def remove_points_in_new_sphere(low_sphere, rad, points):
    new_points = []
    for point in points:
        if point_in_sphere(point, low_sphere, rad):
            continue
        else:
            new_points.append(point)
    return new_points

def point_cloud_top_plane(rad, curr_highest_plane, p):
    point_coords = []
    grid_list = get_meshgrid_list(0, p['boundary'], 50)
    plot_list = [(coord[0], coord[1], curr_highest_plane[0][2]) for coord in grid_list]
    # plot_point_cloud(plot_list, p)
    for point in plot_list:
        highest_z_point = find_highest_z(point, curr_highest_plane, rad, p)
        point_coords.append(highest_z_point)
    # plot_point_cloud(point_coords, p)

    return point_coords

def find_highest_z(point, spheres, rad, p):
    spheres_dists = [(sphere[0], sphere[1], sphere[2], get_3d_distance_special(point, sphere)) for sphere in spheres]
    close_sphere = min(spheres_dists, key=lambda item: item[-1])
    dist = close_sphere[-1]
    c_sphere = (close_sphere[0], close_sphere[1], close_sphere[2])
    if point_in_sphere(point, c_sphere, rad) == False:
        raise Exception("POINT NOT COVERED BY A SPHERE")
    # c**2 - a**2 = b**2
    # np.sqrt(c**2 - a**2) = b
    b = np.sqrt(rad**2 - dist**2)
    point_high_z = ( point[0], point[1], (b + c_sphere[2]) )
    return point_high_z

def point_in_sphere(point, sphere, rad):
    dist = get_3d_distance_special(point, sphere)
    if dist <= rad:
        return True
    else:
        return False


def get_meshgrid_list(start, stop, number):
    x_vec = np.linspace(start, stop, num=number)
    y_vec = np.linspace(start, stop, num=number)
    all_points = []
    for x in x_vec:
        for y in y_vec:
            all_points.append((x, y))
    return all_points

def all_intersection_points(rad, spheres, p):
    ci = get_circle_intersection(rad)
    all_intersections = []
    for i in range(len(spheres)):
        for j in range(len(spheres)):
            if i == j:  # skip because this is ourself and we don't intersect ourselves
                continue
            else:
                inter_point = find_intersection_two_spheres(spheres[i], spheres[j], rad, rad, ci)
                if inter_point is None:
                    continue  # meaning the spheres don't intersect
                else:
                    all_intersections.append(inter_point)
        plot_sphere_individually(all_intersections, rad, p, plot_centers_only=True)
        print(f"Sphere: {i} is done")
    plot_sphere_individually(all_intersections, rad, p, plot_centers_only=True)
    return all_intersections

def find_intersection_two_spheres(sphere_1, sphere_2, rad_1, rad_2, ci):
    if sphere_1[2] == sphere_2[2]:  # meaning they have the exact same depth, i.e. on same plane
        dist_between = get_3d_distance_special(sphere_1, sphere_2)
        if dist_between > (rad_1 + rad_2):
            return None  # no intersection
        elif dist_between == (rad_1 + rad_2) and rad_1 == rad_2:
            ''' meaning there is only a single point of intersection and it is exactly midpoint '''
            mid_x = (sphere_1[0] + sphere_2[0]) / 2
            mid_y = (sphere_1[1] + sphere_2[1]) / 2
            return (mid_x, mid_y, sphere_1[2])
        else:  # meaning there is a circle of interesection points, we want highest z point of circle
            # IMPORTANT: I DON'T THINK THIS IS WORKING DON'T USE
            h = 1 / 2 + (rad_1**2 - rad_2**2) / (2 * dist_between**2)
            center_point = np.array(sphere_1) + h * (np.array(sphere_2) - np.array(sphere_1))
            # center_point[2] = center_point[2] + ci  # this takes us up to the correct z height
            r_i = np.sqrt(rad_1 * rad_1 - h * h * dist_between * dist_between)
            # n_i = (sphere_2 - sphere_1) / dist_between
            # t_i = np.norm(np.cross(axis, n_i))
            # b_i = np.cross(t_i, n_i)
            # p_i(theta) = center_point + r_i * (t_i * np.cos(theta) + b_i * np.sin(theta))
            return tuple(center_point)
    else:
        raise Exception("Haven't implemented intersection calculation for off-plane spheres.")

# Find the intersection of three spheres
# P1,P2,P3 are the centers, r1,r2,r3 are the radii
def trilaterate(P1, P2, P3, r1, r2, r3):
    temp1 = P2-P1
    e_x = temp1 / np.linalg.norm(temp1)
    temp2 = P3-P1
    i = np.dot(e_x, temp2)
    temp3 = temp2 - i*e_x
    e_y = temp3 / np.linalg.norm(temp3)
    e_z = np.cross(e_x,e_y)
    d = np.linalg.norm(P2-P1)
    j = np.dot(e_y, temp2)
    x = (r1*r1 - r2*r2 + d*d) / (2*d)
    y = (r1*r1 - r3*r3 -2*i*x + i*i + j*j) / (2*j)
    temp4 = r1*r1 - x*x - y*y
    if temp4<0:
        raise Exception("The three spheres do not intersect!")
    z = np.sqrt(temp4)
    p_12_a = P1 + x*e_x + y*e_y + z*e_z
    p_12_b = P1 + x*e_x + y*e_y - z*e_z
    return p_12_a, p_12_b









def simple_fill(circle_centers, rad, u, v, ax, stride, colors, sphere_counter, w, h, l, depth_on=True):
    xc, yc, zc = 0, 0, 0  # sphere centers
    row_bool = True
    col_bool = True
    depth_bool = True
    planes = []
    circ_cent = (None, None, None)

    ''' DEPTH WHILE '''
    while depth_bool:
        plane = []
        yc = 0
        col_bool = True

        ''' COL WHILE '''
        while col_bool:
            xc = 0
            row_bool = True

            ''' ROW WHILE '''
            while row_bool:
                circ_cent = (xc, yc, zc)
                circle_centers.append(circ_cent)
                ax = plot_sphere(circ_cent, rad, u, v, ax, stride, colors, sphere_counter)
                sphere_counter += 1
                row_bool = generic_check(circ_cent[0], w, rad)
                xc += rad
            ''' ROW WHILE '''

            col_bool = generic_check(circ_cent[1], l, rad)
            yc += rad
        ''' COL WHILE '''
        if depth_on == False:
            break
        depth_bool = generic_check(circ_cent[2], h, rad)
        zc += rad
    ''' DEPTH WHILE '''


    return sphere_counter, circle_centers, ax

def check_row(circ_cent, rad, bound, ci):
    x, y, z = circ_cent
    if (x + rad) >= bound:
        return False
    else:
        return True

def generic_check(dim, bound, rad):
    if (dim + rad) >= bound:
        return False
    else:
        return True

def visual_test_3D(rad, p):
    w, l, h = p['boundary'], p['boundary'], p['boundary']

    colors = ['red', 'green', 'blue', 'orange', 'black', 'pink', 'yellow', 'brown', 'teal', 'gold']
    circle_centers = []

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

    ci = get_circle_intersection(rad)
    sphere_counter = 0

    sphere_counter, circle_centers, ax = simple_fill(circle_centers, rad, u, v, ax, stride, colors, sphere_counter, w, h, l, depth_on=True)

    max_num_spheres = math.ceil( p['boundary'] / rad)  # this will be true for all dimensions if cube or square, only max num per dimension
    max_pos = max_num_spheres * rad  # this is true for each dimension, largest x,y, or z value for all the dims

    ''' INTERSECTIONS '''
    intersections = []

    ''' FOR X '''
    xp, yp, zp = 0, 0, 0
    for i in range(max_num_spheres+1):
        xp, yp, = 0, 0
        for j in range(max_num_spheres - 1):  # loop through the total num of spheres that fit each dim and find intersections
            xp = max_pos - rad
            xi = xp + ci
            yi = yp + (rad/2)
            ax.scatter(xi, yi, zp, s=40, color="black")
            if xi <= w and yi <= l and zp <= h:
                intersections.append((xi, yi, zp))
            yp += rad
        zp += rad

    ''' FOR Y '''
    xp, yp, zp = 0, 0, 0
    for i in range(max_num_spheres+1):
        xp, yp = 0, 0
        for j in range(max_num_spheres - 1):  # loop through the total num of spheres that fit each dim and find intersections
            yp = max_pos - rad
            xi = xp + (rad / 2)
            yi = yp + ci
            ax.scatter(xi, yi, zp, s=40, color="black")
            if xi <= w and yi <= l and zp <= h:
                intersections.append((xi, yi, zp))
            xp += rad
        zp += rad

    ''' FOR Z '''
    xp, yp, zp = 0, 0, 0
    for i in range(max_num_spheres):
        xp, zp = 0, 0
        for j in range(max_num_spheres - 1):  # loop through the total num of spheres that fit each dim and find intersections
            zp = max_pos - rad
            zi = zp + ci
            xi = xp + (rad / 2)
            ax.scatter(xi, yp, zi, s=40, color="black")
            if xi <= w and yp <= l and zp <= h:
                intersections.append((xi, yp, zi))
            xp += rad
        yp += rad

    for inter in intersections:
        row, col, depth = inter
        x = row + rad * np.outer(np.cos(u), np.sin(v))
        y = col + rad * np.outer(np.sin(u), np.sin(v))
        z = depth + rad * np.outer(np.ones(np.size(u)), np.cos(v))
        ax.plot_surface(x, y, z, rstride=stride, cstride=stride, color=colors[sphere_counter % len(colors)], linewidth=0, alpha=0.4)
        sphere_counter += 1
    ''' INTERSECTIONS '''

    ''' CORNERS '''
    corners = []
    xc, yc, zc = 0, 0, 0
    for i in range(max_num_spheres):
        edge_point = (w, l, zc)
        last_sphere_pos = (max_pos - rad, max_pos - rad, zc)
        ax.scatter(edge_point[0], edge_point[1], edge_point[2], s=40, color='darkred')
        ax.scatter(last_sphere_pos[0], last_sphere_pos[1], last_sphere_pos[2], s=40, color='purple')
        dist = get_3d_distance_special(edge_point, last_sphere_pos)
        if dist > rad:  # meaning that the distance to the edge point is out of radius
            # ax.plot([edge_point[0], last_sphere_pos[0]], [edge_point[1], last_sphere_pos[1]], [edge_point[2], last_sphere_pos[2]], color='gray', linewidth=5)
            x_val = rad * np.cos(np.pi / 4)
            y_val = rad * np.sin(np.pi / 4)
            corn_x = last_sphere_pos[0] + x_val
            corn_y = last_sphere_pos[0] + y_val
            ax.scatter(corn_x, corn_y, zc, s=60, color='darkred')
            corners.append((corn_x, corn_y, zc))

            # corners.append((p['boundary'], p['boundary'], zc))
        zc += rad

    ''' Last corner check '''
    last_point = (w, l, h)
    uncovered = True
    for cc in circle_centers:
        dist = get_3d_distance_special(last_point, cc)
        if dist <= rad:
            uncovered = False
            break  # because the point is covered by a sphere
    if uncovered:
        ax.scatter(w, l, h, s=60, color='brown')
        corners.append((w, l, h))



    for corn in corners:
        row, col, depth = corn
        x = row + rad * np.outer(np.cos(u), np.sin(v))
        y = col + rad * np.outer(np.sin(u), np.sin(v))
        z = depth + rad * np.outer(np.ones(np.size(u)), np.cos(v))
        ax.plot_surface(x, y, z, rstride=stride, cstride=stride, color=colors[sphere_counter % len(colors)], linewidth=0, alpha=0.4)
        sphere_counter += 1
    ''' CORNERS '''
    circle_centers = circle_centers + intersections
    circle_centers = circle_centers + corners
    tittle = str(sphere_counter) + " Spheres With Radius " + str(rad)
    plt.title(tittle)
    # ax.scatter(1.99, 1.99, 1.99, color='black', s=20, label='CORNER')
    # ax.scatter(1.99, 1.99, 1, color='red', s=20, label='MIDDLE')
    # ax.scatter(1.99, 0, 1.99, color='black', s=20, label='FRONT')
    # ax.scatter(0, 1.99, 1.99, color='black', s=20, label='BACKCORNER')
    plt.show()

    check_coverage(circle_centers, rad, 0, p['boundary'])
    # check_duplicates(circle_centers, rad, p['boundary'])
    print(f"Counted {sphere_counter} spheres")

def get_circle_intersection(rad):
    # c = np.sqrt(rad ** 2 - (rad ** 2 / (2 * rad)) ** 2)  # this is the point where the circles intersect
    c = (np.sqrt(3) / 2) * rad
    # print(f"circle intersection: {c}")
    return c


def determine_sig_rad(p):
    ''' Determine the significance radius given the sig factor and length scale and sigma_f '''
    significance_factor = p['sig_factor']
    length_scale = p['length_scale']
    sigma_f = p['sigma_f']
    sig_rad = (np.log(significance_factor) / (sigma_f * -length_scale))
    print(f"Significance Radius: {sig_rad}")
    return significance_factor, length_scale, sigma_f, sig_rad

def uniformly_sample_point(low, high, three_d=True):
    if three_d:
        x = np.random.uniform(low, high)
        y = np.random.uniform(low, high)
        z = np.random.uniform(low, high)
        return (x, y, z)

def check_coverage(circle_centers, rad, low, high, print_out=True):
    count_me = 0
    iters = 100000
    any_bool = True
    for i in range(iters):
        random_point = uniformly_sample_point(low, high)
        uncovered = True
        for cc in circle_centers:
            dist = get_3d_distance_special(random_point, cc)
            if dist <= rad:
                uncovered = False
                break  # because the point is covered by a sphere
        if uncovered:  # meaning the point was covered by a sphere
            any_bool = False
            count_me += 1
            if print_out:
                print(f"Point: {random_point} was NOT covered by a sphere")
    if any_bool:
        if print_out:
            print("All points covered! ---- ")
    if print_out:
        print(f"Count me: {count_me}")
    return any_bool

def check_duplicates(sphere_centers, rad, bound):
    no_duplicates = True
    for i, cc in enumerate(sphere_centers):
        deep_centers = copy.deepcopy(sphere_centers)
        del deep_centers[i]  # remove the current circle we are iterating over
        full_coverage = check_coverage(deep_centers, rad, 0, bound, print_out=False)
        if full_coverage:
            print(f"Duplicate found! Coverage remained when removing sphere with center: {sphere_centers[i]}")
            no_duplicates = False  # meaning since a sphere was removed and everything was still covered we had a duplicate sphere
    if no_duplicates:
        print("NO Duplicates were found in the list of spheres!")
    return no_duplicates  # if True then every time a sphere was removed, there was not a full coverage which is what we want meaning no duplicates


def get_3d_distance_special(point_1, point_2):
    '''
        point_1: comes in as some dimensional tuple (x,y,z) etc could be (x,y)
        point_2: comes in as some dimensional tuple (x,y,z) etc could be (x,y)
        return dist: returns the Euclidean distance between the two points
    '''
    dist = np.sqrt(sum([ (p1 - p2)**2 for (p1, p2) in zip(point_1, point_2) ]))
    return dist

def plot_sphere(center, rad, u, v, ax, stride, colors, sphere_counter, alpha_=0.2):
    x = center[0] + rad * np.outer(np.cos(u), np.sin(v))
    y = center[1] + rad * np.outer(np.sin(u), np.sin(v))
    z = center[2] + rad * np.outer(np.ones(np.size(u)), np.cos(v))
    ax.plot_surface(x, y, z, rstride=stride, cstride=stride, color=colors[sphere_counter % len(colors)], linewidth=0, alpha=alpha_)
    return ax

def plot_sphere_packing_cube(p):
    from matplotlib.patches import Circle
    import mpl_toolkits.mplot3d.art3d as art3d

    old = p['boundary']
    colors = ['red', 'green', 'blue', 'yellow', 'black', 'purple', 'm']
    data_points = 25
    stride = 2

    side_length = 2 * np.sqrt(2)
    p['boundary'] = side_length
    rad = 1

    hemi_center = p['boundary'] / 2

    fig = plt.figure()
    ax = fig.add_subplot(projection='3d')
    ax = draw_the_cube(ax, p)

    ''' Create hemi-sphere '''
    # left hemi
    l_hu = np.linspace(np.pi / 2, np.pi + np.pi / 2, data_points)
    l_hv = np.linspace(np.pi, 2*np.pi, data_points)
    # right hemi
    r_hu = np.linspace(np.pi / 2, np.pi + np.pi / 2, data_points)
    r_hv = np.linspace(0, np.pi, data_points)
    # top hemi
    t_hu = np.linspace(0, 2 * np.pi, data_points)
    t_hv = np.linspace(np.pi / 2, np.pi, data_points)
    # bottom hemi
    b_hu = np.linspace(0, 2 * np.pi, data_points)
    b_hv = np.linspace(np.pi + np.pi/2, 2*np.pi, data_points)
    # front hemi
    f_hu = np.linspace(0, np.pi, data_points)
    f_hv = np.linspace(0, np.pi, data_points)
    # back hemi
    k_hu = np.linspace(np.pi, 2 * np.pi, data_points)
    k_hv = np.linspace(0, np.pi, data_points)


    l_h_center = (0, hemi_center, hemi_center)
    r_h_center = (side_length, hemi_center, hemi_center)
    t_h_center = (hemi_center, hemi_center, side_length)
    b_h_center = (hemi_center, hemi_center, 0)
    f_h_center = (hemi_center, 0, hemi_center)
    k_h_center = (hemi_center, side_length, hemi_center)

    my_a = .8

    # plot_sphere(l_h_center, rad, l_hu, l_hv, ax, stride, colors, 0, alpha_=my_a)
    # plot_sphere(r_h_center, rad, r_hu, r_hv, ax, stride, colors, 0, alpha_=my_a)
    # plot_sphere(t_h_center, rad, t_hu, t_hv, ax, stride, colors, 0, alpha_=my_a)
    # plot_sphere(b_h_center, rad, b_hu, b_hv, ax, stride, colors, 0, alpha_=my_a)
    # plot_sphere(f_h_center, rad, f_hu, f_hv, ax, stride, colors, 0, alpha_=my_a)
    # plot_sphere(k_h_center, rad, k_hu, k_hv, ax, stride, colors, 0, alpha_=my_a)


    ''' Create corners '''
    # corner 1
    c1_u = np.linspace(np.pi, np.pi + np.pi / 2, data_points)
    c1_v = np.linspace(np.pi, np.pi + np.pi / 2, data_points)
    # corner 2
    c2_u = np.linspace(np.pi / 2, np.pi, data_points)
    c2_v = np.linspace(np.pi, np.pi + np.pi / 2, data_points)
    # corner 3
    c3_u = np.linspace(0, np.pi / 2, data_points)
    c3_v = np.linspace(np.pi, np.pi + np.pi / 2, data_points)
    # corner 4
    c4_u = np.linspace(np.pi / 2, np.pi, data_points)
    c4_v = np.linspace(np.pi / 2, np.pi, data_points)
    # corner 5
    c5_u = np.linspace(np.pi, np.pi + np.pi / 2, data_points)
    c5_v = np.linspace(np.pi + np.pi / 2, 2 * np.pi, data_points)
    # corner 6
    c6_u = np.linspace(np.pi / 2, np.pi, data_points)
    c6_v = np.linspace(np.pi + np.pi / 2, 2 * np.pi, data_points)
    # corner 7
    c7_u = np.linspace(0, np.pi / 2, data_points)
    c7_v = np.linspace(np.pi + np.pi / 2, 2 * np.pi, data_points)
    # corner 8
    c8_u = np.linspace(np.pi / 2, np.pi, data_points)
    c8_v = np.linspace(0, np.pi / 2, data_points)


    c1_center = (0, 0, side_length)
    c2_center = (0, side_length, side_length)
    c3_center = (side_length, side_length, side_length)
    c4_center = (side_length, 0, side_length)
    c5_center = (0, 0, 0)
    c6_center = (0, side_length, 0)
    c7_center = (side_length, side_length, 0)
    c8_center = (side_length, 0, 0)

    # plot_sphere(c1_center, rad, c1_u, c1_v, ax, stride, colors, 1, alpha_=my_a)
    # plot_sphere(c2_center, rad, c2_u, c2_v, ax, stride, colors, 1, alpha_=my_a)
    # plot_sphere(c3_center, rad, c3_u, c3_v, ax, stride, colors, 1, alpha_=my_a)
    # plot_sphere(c4_center, rad, c4_u, c4_v, ax, stride, colors, 1, alpha_=my_a)
    # plot_sphere(c5_center, rad, c5_u, c5_v, ax, stride, colors, 1, alpha_=my_a)
    # plot_sphere(c6_center, rad, c6_u, c6_v, ax, stride, colors, 1, alpha_=my_a)
    # plot_sphere(c7_center, rad, c7_u, c7_v, ax, stride, colors, 1, alpha_=my_a)
    # plot_sphere(c8_center, rad, c8_u, c8_v, ax, stride, colors, 1, alpha_=my_a)

    # my_a = 1
    # ''' Draw Circles '''
    # l_c = Circle((hemi_center, hemi_center), rad, color=colors[2], alpha=my_a)
    # r_c = Circle((hemi_center, hemi_center), rad, color=colors[2], alpha=my_a)
    # t_c = Circle((hemi_center, hemi_center), rad, color=colors[2], alpha=my_a)
    # b_c = Circle((hemi_center, hemi_center), rad, color=colors[2], alpha=my_a)
    # f_c = Circle((hemi_center, hemi_center), rad, color=colors[2], alpha=my_a)
    # k_c = Circle((hemi_center, hemi_center), rad, color=colors[2], alpha=my_a)
    #
    # ax.add_patch(l_c)
    # ax.add_patch(r_c)
    # ax.add_patch(t_c)
    # ax.add_patch(b_c)
    # ax.add_patch(f_c)
    # ax.add_patch(k_c)
    # art3d.pathpatch_2d_to_3d(l_c, z=0, zdir="x")                    # l_c
    # art3d.pathpatch_2d_to_3d(r_c, z=side_length, zdir="x")          # r_c
    # art3d.pathpatch_2d_to_3d(t_c, z=side_length, zdir="z")          # t_c
    # art3d.pathpatch_2d_to_3d(b_c, z=0, zdir="z")                    # b_c
    # art3d.pathpatch_2d_to_3d(f_c, z=0, zdir="y")                    # f_c
    # art3d.pathpatch_2d_to_3d(k_c, z=side_length, zdir="y")          # k_c

    # r = rad
    # d = r
    # theta = np.linspace(np.pi + np.pi/2, 2*np.pi, 201)
    # y = d * np.cos(theta)
    # z = d * np.sin(theta)
    #
    # for i in range(1):
    #     phi = i * np.pi
    #     ax.plot(y * np.sin(phi) + d * np.sin(phi),
    #             y * np.cos(phi) + d * np.cos(phi), z, color='m')

    # circ_3d(5, 200, 'x', [0, 45, 90])

    # l_h_center, rad, l_hu, l_hv
    l_hu = np.linspace(np.pi / 2, np.pi + np.pi / 2, data_points)
    l_hv = np.linspace(np.pi, 2 * np.pi, data_points)
    l_h_center = (0, hemi_center, hemi_center)
    x = l_h_center[0] + rad * np.outer(np.cos(l_hu), np.sin(l_hv))
    y = l_h_center[1] + rad * np.outer(np.sin(l_hu), np.sin(l_hv))
    z = l_h_center[2] + rad * np.outer(np.ones(np.size(l_hu)), np.cos(l_hv))
    # ax.plot_surface(x, y, z, rstride=stride, cstride=stride, color='blue', linewidth=0, alpha=0.8)

    ax, all_x, all_y, all_z = circ_3d(rad, 0, 2 * np.pi, 0, hemi_center, hemi_center, 'x', ax)

    # ax = circ_3d(rad, 0, 2 * np.pi, side_length, hemi_center, hemi_center, 'x', ax)
    # ax = circ_3d(rad, 0, 2 * np.pi, hemi_center, 0, hemi_center, 'y', ax)
    # ax = circ_3d(rad, 0, 2 * np.pi, hemi_center, side_length, hemi_center, 'y', ax)
    # ax = circ_3d(rad, 0, 2 * np.pi, hemi_center, hemi_center, 0, 'z', ax)
    # ax = circ_3d(rad, 0, 2 * np.pi, hemi_center, hemi_center, side_length, 'z', ax)


    plt.title("Unit cube of packed spheres")
    # plt.show()
    p['boundary'] = old

    rad = 5
    R = np.linspace(0, rad, 25)
    h = rad
    u = np.linspace(0, 2 * np.pi, 25)

    x = b_h_center[0] + np.outer(R, np.cos(u))
    y = b_h_center[1] + np.outer(R, np.sin(u))
    z = b_h_center[2] + np.outer(np.ones(np.size(u)), h * np.ones(np.size(u)))

    # l_hu = np.linspace(np.pi / 2, np.pi + np.pi / 2, data_points)
    # l_hv = np.linspace(np.pi, 2 * np.pi, data_points)
    # l_h_center = (0, hemi_center, hemi_center)

    b_hu = np.linspace(0, 2 * np.pi, data_points)
    b_hv = np.linspace(np.pi + np.pi / 2, 2 * np.pi, data_points)
    b_h_center = (hemi_center, hemi_center, 0)

    l_x = b_h_center[0] + rad * np.outer(np.cos(b_hu), np.sin(b_hv))
    l_y = b_h_center[1] + rad * np.outer(np.sin(b_hu), np.sin(b_hv))
    l_z = h + b_h_center[2] + rad * np.outer(np.ones(np.size(b_hu)), np.cos(b_hv))

    nx = np.concatenate((x, l_x))
    ny = np.concatenate((y, l_y))
    nz = np.concatenate((z, l_z))

    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')
    ax.plot_surface(nx, ny, nz, color='blue')
    plt.show()


    sys.exit(0)

def circ_3d(rad, t_start, t_stop, x_off, y_off, z_off, start_rotation_axis, ax, cycle_list=[0], color_='gray'):
    all_x, all_y, all_z = [], [], []
    num_proj = 100
    fill = np.linspace(0, rad, num_proj)
    theta = np.linspace(t_start, t_stop, num_proj)
    degree_step = 360 / len(cycle_list)
    if start_rotation_axis == 'x':
        y = np.cos(theta)
        z = np.sin(theta)
        for i in range(len(cycle_list)):
            degree = cycle_list[i]
            phi = np.deg2rad(degree + 90)
            for f in fill:
                my_x = x_off + f * y * np.cos(phi)
                my_y = y_off + f * y * np.sin(phi)
                my_z = z_off + f * z
                # ax.plot(my_x, my_y, my_z, color=color_)
                all_x.append(my_x)
                all_y.append(my_y)
                all_z.append(my_z)
    elif start_rotation_axis == 'y':
        x = np.cos(theta)
        z = np.sin(theta)
        for i in range(len(cycle_list)):
            degree = cycle_list[i]
            phi = np.deg2rad(degree + 90)
            for f in fill:
                my_x = x_off + f * x * np.sin(phi)
                my_y = y_off + f * x * np.cos(phi)
                my_z = z_off + f * z
                # ax.plot(my_x, my_y, my_z, color=color_)
                all_x.append(my_x)
                all_y.append(my_y)
                all_z.append(my_z)
    elif start_rotation_axis == 'z':
        x = np.cos(theta)
        y = np.sin(theta)
        for i in range(len(cycle_list)):
            degree = cycle_list[i]
            phi = np.deg2rad(degree + 90)
            for f in fill:
                my_x = x_off + f * x
                my_y = y_off + f * y * np.sin(phi)
                my_z = z_off + f * y * np.cos(phi)
                # ax.plot(my_x, my_y, my_z, color=color_)
                all_x.append(my_x)
                all_y.append(my_y)
                all_z.append(my_z)
    else:
        raise Exception("Enter a valid axis")

    return ax, all_x, all_y, all_z