import numpy as np
import matplotlib.pyplot as plt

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