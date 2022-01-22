import numpy as np
import matplotlib.pyplot as plt
from collections import OrderedDict

''' ---------------------------               Plot helper methods               --------------------------- '''
def get_generic_3D_axis():
    fig = plt.figure()
    ax = fig.add_subplot(projection='3d')
    ax.set_xlabel('x')
    ax.set_ylabel('y')
    ax.set_zlabel('z')
    return ax
def plot_the_axis(ax, title=""):
    plt.title(title)
    plt.show()

def draw_cube_from_lines(lines, ax, colors=None, color='gray'):
    if colors is None:
        colors = []
    for i, line in enumerate(lines):
        x = [line.start[0], line.end[0]]
        y = [line.start[1], line.end[1]]
        z = [line.start[2], line.end[2]]
        if len(colors) > 0:
            ax.plot(x,y,z, color=colors[i])
        else:
            ax.plot(x,y,z, color=color)
    return ax

def plot_scatter_points(points, ax, colors=None, s_s=30):
    if colors is None:
        colors = []
    for i, point in enumerate(points):
        if len(colors) > 0:
            ax.scatter(point[0], point[1], point[2], color=colors[i % len(colors)], s=s_s)
        else:
            ax.scatter(point[0], point[1], point[2], s=s_s)
    return ax

def plot_sphere(center, r, ax, color='yellow'):
    data_points = 25  # lower shows granular sphere more
    stride = 2  # lower shows granular sphere more
    u = np.linspace(0, 2 * np.pi, data_points)
    v = np.linspace(0, np.pi, data_points)
    x = center[0] + r * np.outer(np.cos(u), np.sin(v))
    y = center[1] + r * np.outer(np.sin(u), np.sin(v))
    z = center[2] + r * np.outer(np.ones(np.size(u)), np.cos(v))
    ax.plot_surface(x, y, z, rstride=stride, cstride=stride, color=color, linewidth=0, alpha=0.2)
    return ax

def plot_plane(A,B,C,D, bound, ax):
    ''' XA + YB + ZC + D = 0 eq for plane '''
    my_x, my_y, my_z = [], [], []

    h_space = np.linspace(-bound, bound, 40)
    for i in h_space:
        for j in h_space:
            if A == 0:
                xx = j
            else:
                xx = (-D - i * B - j * C) / A
            if B == 0 and A == 0:
                    yy = i
            elif B == 0:
                yy = j
            else:
                yy = (-D - i * A - j * C) / B
            if C == 0 and A == 0:
                zz = i
            elif C == 0 and B == 0:
                zz = i
            elif C == 0:
                zz = j
            else:
                zz = (-D - i * A - j * B) / C
            my_x.append(xx)
            my_y.append(yy)
            my_z.append(zz)

    ax.scatter(my_x, my_y, my_z, color='blue', s=2, alpha=0.5)
    points = [(x,y,z) for x,y,z in zip(my_x, my_y, my_z)]
    return ax, points


def plot_circle_points(r, circ_center, ax, just_points=False):
    px, py, pz = [], [], []
    thetas = np.linspace(0, 2*np.pi, 200)
    for theta in thetas:
        y = circ_center[1] + r * np.sin(theta)
        z = circ_center[2] + r * np.cos(theta)

        px.append(circ_center[0])
        py.append(y)
        pz.append(z)

    if just_points == False:
        ax.plot(px, py, pz, color='black', alpha=0.5)
        ax.scatter(circ_center[0], circ_center[1], circ_center[2], s=20, color='red')
        many_points = [(x,y,z) for x,y,z in zip(px,py,pz)]
        return ax, many_points
    else:
        many_points = [(x, y, z) for x, y, z in zip(px, py, pz)]
        return None, many_points

# def plot_planes(planes, b, ax, colors=None, color='gray'):
#     if colors is None:
#         colors = []
#
#     x = np.linspace(0, b, 100)
#     y = np.linspace(0, b, 100)
#     X, Y = np.meshgrid(x, y)
#     for i, plane in enumerate(planes):
#         Z = (plane.D - plane.A * X - plane.B * Y) / plane.C
#         ax.plot_surface(X, Y, Z)
#     return ax

''' ---------------------------               Intersection helper methods               --------------------------- '''
def sphere_intersection(first_sphere, last_sphere, b, r):
    '''
        Will find the circle of intersection for two given spheres, returns the center of the
        circle of intersection, and the radius of that circle of intersection, it also returns
        a list of 4 points that are at each 90 degree angle of the circle, i.e. the points at
        0, 90, 180, 270 degrees and those points will be sent back as a list of tuples. If there
        is no intersection, then inter_r will be None, if inter_r is 0 and len(four_points) == 0
        then the inter_center point will just be the point of tangency, i.e. the only intersection point
    '''
    f_center = first_sphere.center
    l_center = last_sphere.center
    dist = get_3d_distance(f_center, l_center)
    if f_center == l_center:  # meaning they have the same center point
        raise Exception("Two spheres have same center in sphere_intersection method in ./upper_bound/main_helper.py")
    if dist > (r + r):  # no intersection
        return None, None, None
    if dist == (r + r):  # there is outer tangency between the spheres
        midpoint = tuple( [ (dim_1 + dim_2)/2 for dim_1, dim_2 in zip(f_center, l_center) ] )
        return 0, midpoint, []

    ''' Once here, we assume two spheres intersecting each other with a circle describing that intersection '''
    ''' find the radius of the circle of intersection '''
    ''' inter_r equation taken from: http://www.ambrsoft.com/TrigoCalc/Sphere/TwoSpheres/Intersection.htm '''
    ''' t equation taken from: https://math.stackexchange.com/questions/1501846/all-intersection-points-of-two-spheres-having-arbitary-centres '''
    inter_r = np.sqrt( (4 * r**2 * dist**2 - (r**2 + dist**2 - r**2)**2) ) / (2 * dist)
    t = np.sqrt((r**2 - inter_r**2)) / dist
    x = f_center[0] + t * (l_center[0] - f_center[0])
    y = f_center[1] + t * (l_center[1] - f_center[1])
    z = f_center[2] + t * (l_center[2] - f_center[2])
    inter_center = (x, y, z)

    Ap, Bp, Cp, Dp = find_plane_eq_from_spheres(f_center, l_center, r)  # find plane of intersection
    planes_normal_direction = get_plane_normal_direction(Ap, Bp, Cp)

    denom = Ap**2 + Bp**2 + Cp**2
    planes_closest_point_origin = np.array([(Ap*-Dp/denom), (Bp*-Dp/denom), (Cp*-Dp/denom)])

    e_1 = np.array([(Cp - Bp), (Ap - Cp), (Bp - Ap)])
    e_2 = np.array([(Ap*(Bp+Cp) - Bp**2 - Cp**2), (Bp*(Ap+Cp) - Ap**2 - Cp**2), (Cp*(Ap+Bp) - Ap**2 - Bp**2)])
    assert np.dot(e_1, planes_normal_direction) == 0
    assert np.dot(e_1, e_2) == 0

    # Plot both spheres and this intersection
    # ax_out = get_generic_3D_axis()
    # ax_out = plot_sphere(f_center, r, ax_out)
    # ax_out = plot_sphere(l_center, r, ax_out, color='m')
    # ax_out = plot_scatter_points([f_center, l_center], ax_out)
    # ax_out = plot_scatter_points([inter_center], ax_out, s_s=50)
    # ax_out, many_points = plot_circle_points(inter_r, inter_center, ax_out)
    # # ax_out, points = plot_plane(Ap, Bp, Cp, Dp, b, ax_out)
    # plot_the_axis(ax_out, title="Spheres and their intersection")
    _, many_points = plot_circle_points(inter_r, inter_center, None, just_points=True)

    return inter_r, inter_center, many_points

def get_vector_from_points(p1, p2):
    ''' to find vector p1 -> p2 we do p2 - p1 '''
    return np.array( [p2[0] - p1[0], p2[1] - p1[1], p2[2] - p1[2]] )
def magnitude_of_vector(vec):
    ''' must be 3d vector '''
    return np.sqrt( vec[0]**2 + vec[1]**2 + vec[2]**2 )
def calc_theta(vec1, vec2, mag1, mag2):
    return np.arccos((np.dot(vec1, vec2))/(mag1 * mag2))

def find_plane_eq_from_spheres(first_center, last_center, r):
    '''
        Equation for plane is XA + YB + ZC + D = 0
        Subtract the two spheres to get general plane
        Returns A, B, C, D of general plane equation
    '''
    fx, lx = first_center[0], last_center[0]
    fy, ly = first_center[1], last_center[1]
    fz, lz = first_center[2], last_center[2]
    A = 2 * (lx - fx)
    B = 2 * (ly - fy)
    C = 2 * (lz - fz)
    D = fx**2 - lx**2 + fy**2 - ly**2 + fz**2 - lz**2 - r**2 + r**2
    return A, B, C, D

def get_plane_normal_direction(A, B, C):
    denom = np.sqrt(A**2 + B**2 + C**2)
    An = A / denom
    Bn = B / denom
    Cn = C / denom
    return np.array([An, Bn, Cn])


''' ---------------------------               Helper methods               --------------------------- '''
def get_3d_distance(point_1, point_2):
    '''
        point_1: comes in as some dimensional tuple (x,y,z) etc could be (x,y)
        point_2: comes in as some dimensional tuple (x,y,z) etc could be (x,y)
        return dist: returns the Euclidean distance between the two points
    '''
    dist = np.sqrt(sum([ (p1 - p2)**2 for (p1, p2) in zip(point_1, point_2) ]))
    return dist

def determine_sig_rad(p):
    ''' Determine the significance radius given the sig factor and length scale and sigma_f '''
    significance_factor = p['sig_factor']
    length_scale = p['length_scale']
    sigma_f = p['sigma_f']
    sig_rad = (np.log(significance_factor) / (sigma_f * -length_scale))
    print(f"Significance Radius: {sig_rad}")
    return significance_factor, length_scale, sigma_f, sig_rad