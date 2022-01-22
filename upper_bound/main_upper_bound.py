import sys
import math
import numpy as np
from upper_bound.Cube import Cube
from upper_bound.Sphere import Sphere
from upper_bound.Row_Spheres import Row_Spheres
from upper_bound.Rect_Spheres import Rect_of_Spheres
from upper_bound.main_helper import get_3d_distance, determine_sig_rad, \
    get_generic_3D_axis, draw_cube_from_lines, plot_the_axis, plot_scatter_points

''' 
    Not sure what to do next, I still need to create the Sphere class and the sphere row class and the 
    sphere rect plane class...idk if we'll want those classes. After the sphere class is made it might be
    helpful to create all the intersection functions and make sure those are working ok. Then once the 
    intersection methods are all created, I think it would be time to start filling the cube. Before filling
    the cube though it would be important to get our checker method up and running to ensure that we know
    where the uncovered points are at...this will most likely be best in a visual point cloud format. Then
    fill the cube and check our edge cases and keep track of all intersections between spheres, line segments, 
    and planes. Not sure how to track the multi-sphere intersections still, but think on that more, and then
    once all of that is done address the top plane and see if our intersection and big framework helps us 
    figure out how to proceed.....
'''

def main_upper(p):
    ''' Main method for determining of the 3D upper bound for the Radial Clustering algorithm '''
    b = 2   # Side lengths for the cube
    r = 1               # Sphere radius for ALL spheres

    cube = Cube(b)

    z_pos = 0
    s = compute_s(b, r)  # number of spheres that fit on one edge dimension
    planes = []  # IMPORTANT: change this to a sphere_containter object that holds all the planes of spheres
    for i in range(s):   # number of planes that easily fit in z dim
        sphere_rect = Rect_of_Spheres(b, r, cube.lines)
        y_pos = 0
        for j in range(s): # number of rows that easily fit in a plane
            row = Row_Spheres(b, r, cube.lines)
            x_pos = 0
            for k in range(s):
                sphere = Sphere((x_pos, y_pos, z_pos), r)
                row.add_sphere(sphere)
                x_pos += r

            # row.plot_whole_row()
            sphere_rect.add_row(row)
            y_pos += r
        sphere_rect.plot_whole_rect()
        sys.exit(0)
        planes.append(plane)
        z_pos += r

    # row = Row_Spheres(b, r)
    # sphere_1 = Sphere((0,0,0), r)
    # sphere_2 = Sphere((r, 0, 0), r)
    # row.add_sphere(sphere_1)
    # row.add_sphere(sphere_2)
    # print("asdf")


def compute_s(b, r):
    s = math.floor(b / r) + 1
    return s












