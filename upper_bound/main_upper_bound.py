import numpy as np
from upper_bound.Cube import Cube
from upper_bound.main_helper import get_3d_distance, determine_sig_rad, \
    get_generic_3D_axis, draw_cube_from_lines, plot_the_axis, plot_scatter_points

def main_upper(p):
    ''' Main method for determining of the 3D upper bound for the Radial Clustering algorithm '''
    b = 2   # Side lengths for the cube
    r = 1               # Sphere radius for ALL spheres

    cube = Cube(b)
    ''' Not sure what to do next, I still need to create the Sphere class and the sphere row class and the 
    sphere rect plane class...idk if we'll want those classes. After the sphere class is made it might be
    helpful to create all the intersection functions and make sure those are working ok. Then once the 
    intersection methods are all created, I think it would be time to start filling the cube. Before filling
    the cube though it would be important to get our checker method up and running to ensure that we know
    where the uncovered points are at...this will most likely be best in a visual point cloud format. Then
    fill the cube and check our edge cases and keep track of all intersections between spheres, line segments, 
    and planes. Not sure how to track the multi-sphere intersections still, but think on that more, and then
    once all of that is done address the top plane and see if our intersection and big framework helps us 
    figure out how to proceed.....'''










