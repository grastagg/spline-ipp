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


import sys
import math
import random
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches

def get_distance(p1, p2):
    '''
    p1: comes in as (x,y) tuple
    p2: comes in as (x,y) tuple
    return dist: returns the Euclidean distance between the two points
    '''
    return ((p1[0] - p2[0])**2 + (p1[1] - p2[1])**2)**(1 / 2)

def two_D_main(b, r):
    # NEW INTERSECTION APPROACH
    # rad = 2.7892943914276214#2.479372792380108#2.8#2.7892943914276214#1.3170064457228285   #2.779999
    # rad = 2.99273839898502003

    # rad = 4.2 # shows all edge cases
    # random.seed(2)
    # # special radius to get corner dist and rad to match perfectly: 2.99273839898502003
    # print(f"Radius: {rad}")
    # x_b = 50
    # y_b = 50

    rad = r #1.08
    random.seed(2)
    # special radius to get corner dist and rad to match perfectly: 2.99273839898502003
    print(f"Radius: {rad}")
    x_b = b
    y_b = b

    # find circle intersection
    center_1_xy = (0, 0)
    center_2_xy = (rad, 0)
    x_int, y_int = find_intersection(center_1_xy, center_2_xy, rad, rad)
    print(f"x int: {x_int}")
    print(f"y int: {y_int}")

    print("\nNEW ADVANCED PLOTTING APPROACH")
    circles = advanced_plotting(x_b, y_b, rad, x_int, y_int, plot_all=True)

    print("\nADVANCED ALGORITHMIC UPPER BOUND")
    advanced_algorithm(x_b, rad)

    print("\nADVANCED EQUATION UPPER BOUND")
    advanced_equations(x_b, rad)

    print("\nADVANCED EQUATION UPPER BOUND FOR PAPER")
    advanced_alg_follows_paper_symbols(x_b, rad)

    # theoretic_bound = calc_theoretic_max(x_b, rad)
    # print(f"Calculated theoretical upper bound: {theoretic_bound}")
    # print("\nALGORITHMIC UPPER BOUND")
    # algorithmic_bound = algorithm_theoretic_bound(x_b, rad)
    # print(f"algorithm_theoretic_bound upper bound: {algorithmic_bound}")
    return circles

def special_ceil(input_var):
    return math.ceil( (1 / (1 + np.exp(-np.abs(input_var)))) - 0.5 )

def advanced_alg_follows_paper_symbols(b, r):
    # print(f"b: {b}\tr: {r}")

    row_col = math.floor(b / r)
    # print(f"row_col: {row_col}")

    s = row_col + special_ceil((b % r))  # this is how many circles line the rows / columns
    # print(f"s: {s}")

    d_c = np.sqrt((r * (s - 1) - b) ** 2 + (r * (s - 1) - b) ** 2)  # This is the corner distance
    # print(f"d_c: {s}")

    a_c = special_ceil(math.floor((d_c / r))) * special_ceil((d_c - r))  # Additive term for corner case
    # If the d_c is less than r then add one more circle to get complete coverage. The second multiply term
    # is here in case d_c is equal to the radius, then we don't add one to the final stuff so a_c will be 0 or 1
    # print(f"a_c: {a_c}")

    c = np.sqrt(r ** 2 - (r ** 2 / (2 * r)) ** 2)  # this is the point where the circles intersect
    # print(f"c: {c}")

    d_n = r * (s - 1) + c  # point where the last intersection point touches on right column or top row
    # print(f"d_n: {d_n}")

    # nu = ( np.abs( 1 - math.floor(d_n / b) ) + (1 - math.floor(d_n / b)) ) * special_ceil( (d_n - b) )
    nu = 2 * (1 - math.floor(d_n / b))

    # Left side of nu is to ultimately to add up to 2 or 0 so we can add a row of circles for the small inter case
    # Right side of nu is for the equal case, if d_n == b then we want it to be zero, meaning the intersection
    # points kiss the boundary edge
    # print(f"nu: {nu}")

    U_B = s ** 2 + (s - 1) * nu + a_c
    # (s-1) * nu is trying to add a layer of circles
    print(f"U_B: {U_B}")

    return U_B

def advanced_equations(x_b, rad):
    # BASE COUNT
    row_col = x_b // rad

    mod_x = np.abs(x_b % rad)
    modulo_term = math.ceil((1 / (1 + np.exp(-mod_x))) - 0.5)
    row_col += modulo_term

    # ROW COL is s

    # print(f"Mod x term: {mod_x}")
    # print(f"Modulo Term: {modulo_term}")
    # print(f"Row Col: {row_col}")
    # BASE COUNT

    count_it = row_col ** 2
    # print(f"Count it after base count: {count_it}")

    # INTERSECTION COUNT

    circ_inter = (rad ** 2 - ((rad ** 2) / (2 * rad)) ** 2) ** (1 / 2)
    # print(f"circle intersection: {circ_inter}")
    # print(f"Row_col-1 * rad: {((row_col - 1) * rad)}")
    # print(f"Row_col-1 * rad + circ_inter: {((row_col - 1) * rad + circ_inter)}")

    inters = 0
    intersection_dist = (((row_col - 1) * rad) + circ_inter)
    # print(f"Intersection distance: {intersection_dist}")

    pre_inters = (row_col - 1)  # 2 * (row_col - 1)#(row_col - 1) + (row_col - 1)

    minus_floor = (1 - (intersection_dist // x_b))
    equal_case = math.ceil((1 / (1 + np.exp(-np.abs(intersection_dist - x_b)))) - 0.5)
    mult_factor = ((np.abs(minus_floor) + minus_floor)) * equal_case  # / 2) * equal_case

    inters = pre_inters * mult_factor

    # print(f"Number of intersections: {pre_inters}")
    # print(f"Mult factor: {mult_factor}")
    # print(f"Final Inters value: {inters}")

    #     if intersection_dist < x_b:
    #         inters = (row_col - 1) + (row_col - 1)
    #         print(f"Number of intersections: {inters}")

    # INTERSECTION COUNT

    count_it += inters
    # print(f"Count it after intersection: {count_it}")

    # CORNER DISTANCE TERM
    corner_dist = ((rad * (row_col - 1) - x_b) ** 2 + (rad * (row_col - 1) - x_b) ** 2) ** (1 / 2)
    # print(f"Radius:      {rad}")
    # print(f"Corner dist: {corner_dist}")
    cequal_case = math.ceil((1 / (1 + np.exp(-np.abs(corner_dist - rad)))) - 0.5)
    add_ceil = math.ceil((1 / (1 + np.exp(-np.abs(corner_dist // rad)))) - 0.5)
    additive_term = add_ceil * cequal_case
    # print(f"additive term: {additive_term}")
    # CORNER DISTANCE TERM

    count_it += additive_term
    print(f"Count it after additive term: {int(count_it)}")

def advanced_algorithm(x_b, rad):
    # BASE COUNT
    if x_b % rad == 0:
        row_col = x_b / rad
    else:
        row_col = (x_b // rad) + 1
    # print(f"Row Col: {row_col}")
    # BASE COUNT

    count_it = row_col ** 2
    # print(f"Count it after base count: {count_it}")

    # INTERSECTION COUNT
    inters = 0
    circ_inter = (rad ** 2 - ((rad ** 2) / (2 * rad)) ** 2) ** (1 / 2)
    # print(f"circle intersection: {circ_inter}")
    # print(f"Row_col-1 * rad: {((row_col - 1) * rad)}")
    # print(f"Row_col-1 * rad + circ_inter: {((row_col - 1) * rad + circ_inter)}")
    if (((row_col - 1) * rad) + circ_inter) < x_b:
        inters = (row_col - 1) + (row_col - 1)
        # print(f"Number of intersections: {inters}")
    # INTERSECTION COUNT

    count_it += inters
    # print(f"Count it after intersection: {count_it}")

    # CORNER DISTANCE TERM
    corner_dist = ((rad * (row_col - 1) - x_b) ** 2 + (rad * (row_col - 1) - x_b) ** 2) ** (1 / 2)
    # print(f"Corner dist: {corner_dist}")
    additive_term = corner_dist // rad
    # print(f"additive term: {additive_term}")
    # CORNER DISTANCE TERM

    count_it += additive_term
    print(f"Count it after additive term: {int(count_it)}")

def advanced_plotting(x_b, y_b, rad, x_int, y_int, plot_all=True):
    # Lists
    circ_centers, circ_inters, circ_top, circ_right, circles = [], [], [], [], []
    circ_counter = 0

    bottom_row = x_b // rad  # this represents the number of circles that fit easily in the boundary space
    # print(f"Initial bottom row: x_b // rad: {bottom_row}")
    while (bottom_row * rad) <= x_b:  # meaning that we need one more circle to reach the edge of boundary space
        bottom_row += 1
    # print(f"Bottom row after while loop: {bottom_row}")
    # print(f"Bottom row last circle right edge x value: {bottom_row * rad}")

    # PLOT STUFF
    c_colors = [('#%06X' % random.randint(0, 0xFFFFFF)) for _ in range(5000)]  # creates random colors
    # c_colors = ['red','blue','green','yellow']
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.set_aspect('equal')
    rect = patches.Rectangle((0, 0), x_b, y_b, linewidth=1, edgecolor='black', facecolor='none')
    ax.add_patch(rect)
    # PLOT STUFF

    for ii in range(int(bottom_row)):
        for jj in range(int(bottom_row)):

            point = (ii * rad, jj * rad)
            circ_centers.append(point)
            if plot_all:
                # circles.append( plt.Circle(point, rad, color=c_colors[circ_counter], fill=False) )
                # if ii == 0 or jj == 0 or ii == int(bottom_row - 1) or jj == int(bottom_row - 1):
                if ii == 0 or jj == 0:
                    circles.append(plt.Circle(point, rad, color='darkgreen', fill=False))
                elif ii == int(bottom_row - 1) or jj == int(bottom_row - 1):
                    circles.append(plt.Circle(point, rad, color='darkgreen', fill=False, alpha=0.5))
                else:
                    circles.append(plt.Circle(point, rad, color='crimson', fill=False, alpha=0.3))
            else:
                if ii == 0 or jj == 0 or ii == int(bottom_row - 1) or jj == int(bottom_row - 1):
                    circles.append(plt.Circle(point, rad, color=c_colors[circ_counter], fill=False))

            if jj == int(bottom_row - 1):  # these are the top circles
                circ_top.append(point)
            if ii == int(bottom_row - 1):  # these are the right circles
                circ_right.append(point)

            circ_counter += 1

    last_circ = circ_centers[-1]
    # plt.scatter(last_circ[0], last_circ[1], color='teal')
    # print(f"Last circle center point: {last_circ}")

    # INTERSECTION STUFF
    if last_circ[0] + y_int < x_b:  # means that our intersections on the edges don't cover the whole boundary space
        # print("NEEDING INTERSECTION INTERVENTION")
        for kk, ct in enumerate(circ_top):
            if kk == len(circ_right) - 1:
                break
            inter_x = ct[0] + x_int
            inter_y = ct[1] + y_int
            # plt.scatter(inter_x, inter_y, color='m')
            inter_point = (inter_x, inter_y)
            circ_centers.append(inter_point)
            # circles.append( plt.Circle(inter_point, rad, color=c_colors[circ_counter], fill=False) )
            circles.append(plt.Circle(inter_point, rad, color="m", fill=False))
            circ_counter += 1

        for kk, cr in enumerate(circ_right):
            if kk == len(circ_right) - 1:
                break
            inter_x = cr[0] + y_int
            inter_y = cr[1] + x_int
            plt.scatter(inter_x, inter_y, color='m')
            inter_point = (inter_x, inter_y)
            circ_centers.append(inter_point)
            # circles.append( plt.Circle(inter_point, rad, color=c_colors[circ_counter], fill=False) )
            circles.append(plt.Circle(inter_point, rad, color="m", fill=False))
            circ_counter += 1
    # INTERSECTION STUFF

    # CORNER CIRCLE
    corner_dist = get_distance(last_circ, (x_b, y_b))
    # print(f"Corner Distance: {corner_dist}")
    if corner_dist > rad:  # meaning we have an empty space in the corner
        x_val = rad * np.cos(np.pi / 4)
        y_val = rad * np.sin(np.pi / 4)
        corn_x = last_circ[0] + x_val
        corn_y = last_circ[1] + y_val
        # plt.scatter(corn_x, corn_y, color='orange')
        corn_point = (corn_x, corn_y)
        circ_centers.append(corn_point)
        circles.append(plt.Circle(corn_point, rad, color='blue', fill=False))
        circ_counter += 1

    # CORNER CIRCLE

    #     print(circ_top)
    #     print(circ_right)

    # print(f"Number of circles plotted: {circ_counter}")
    for iii, c in enumerate(circles):
        ax.add_patch(c)
    low, high = (-rad - 5), (x_b + rad + 5)
    # plt.xlim(low, high)
    # plt.ylim(low, high)
    # build = "Overlapping Circles - COUNTED Upper Bound - " + str(circ_counter) + " Inducing Points Max"
    build = "Two Dimensional Exact Maximum Circle Stuffing"
    # build = "Two Dimensional Optimal Circle Stuffing"

    for pt in circ_centers:
        plt.scatter(pt[0], pt[1], color='orangered')

    plt.title(build)
    plt.show()
    return circ_counter

def find_intersection(center_1, center_2, rad_1, rad_2):
    import math

    PRECISION = 32  # Decimal point precision


    class Circle(object):
        """ An OOP implementation of a circle as an object """

        def __init__(self, xposition, yposition, radius):
            self.xpos = xposition
            self.ypos = yposition
            self.radius = radius

        def circle_intersect(self, circle2):
            """
            Intersection points of two circles using the construction of triangles
            as proposed by Paul Bourke, 1997.
            http://paulbourke.net/geometry/circlesphere/
            """
            X1, Y1 = self.xpos, self.ypos
            X2, Y2 = circle2.xpos, circle2.ypos
            R1, R2 = self.radius, circle2.radius

            Dx = X2-X1
            Dy = Y2-Y1
            D = round(math.sqrt(Dx**2 + Dy**2), PRECISION)
            # print(f"D aw: {D}")
            # Distance between circle centres
            if D > R1 + R2:
                return "The circles do not intersect"
            elif D < math.fabs(R2 - R1):
                return "No Intersect - One circle is contained within the other"
            elif D == 0 and R1 == R2:
                return "No Intersect - The circles are equal and coincident"
            else:
                if D == R1 + R2 or D == R1 - R2:
                    CASE = "The circles intersect at a single point"
                else:
                    CASE = "The circles intersect at two points"
                chorddistance = (R1**2 - R2**2 + D**2)/(2*D)
                # print(f"chordistance: {chorddistance}")
                # distance from 1st circle's centre to the chord between intersects
                halfchordlength = math.sqrt(R1**2 - chorddistance**2)
                # print(f"R1: {R1}")
                # print(f"halfchordlength: {halfchordlength}")
                chordmidpointx = X1 + (chorddistance*Dx)/D
                chordmidpointy = Y1 + (chorddistance*Dy)/D
                I1 = (round(chordmidpointx + (halfchordlength*Dy)/D, PRECISION),
                      round(chordmidpointy - (halfchordlength*Dx)/D, PRECISION))
                theta1 = round(math.degrees(math.atan2(I1[1]-Y1, I1[0]-X1)),
                               PRECISION)
                I2 = (round(chordmidpointx - (halfchordlength*Dy)/D, PRECISION),
                      round(chordmidpointy + (halfchordlength*Dx)/D, PRECISION))
                theta2 = round(math.degrees(math.atan2(I2[1]-Y1, I2[0]-X1)),
                               PRECISION)
                if theta2 > theta1:
                    I1, I2 = I2, I1
                return (I1, I2, CASE)

    # Main program:
    C1 = Circle(center_1[0], center_1[1], rad_1)
    C2 = Circle(center_2[0], center_2[1], rad_2)

    output = C1.circle_intersect(C2)
    # print(output)
    x_one = output[0][0]
    x_two = output[1][0]
    y_one = output[0][1]
    y_two = output[1][1]
    # print(f"X value for intersection one: {x_one}")
    # print(f"X value for intersection two: {x_two}")
    # print(f"Y value for intersection one: {y_one}")
    # print(f"Y value for intersection two: {y_two}")
    return (x_one, y_one)



