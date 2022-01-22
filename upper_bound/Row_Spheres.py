from collections import OrderedDict
from upper_bound.main_helper import sphere_intersection
from upper_bound.main_helper import get_3d_distance, determine_sig_rad, \
    get_generic_3D_axis, draw_cube_from_lines, plot_the_axis, plot_scatter_points, \
    plot_sphere, plot_circle_points

class Row_Spheres():
    def __init__(self, b, r, cube_lines):
        self.b = b
        self.r = r
        self.row = []
        self.cube_lines = cube_lines
        self.sphere_inters = OrderedDict()
        ''' 
            self.sphere_inters are sphere intersections on the same z level for a single row of spheres, 
            there will be len(row) - 1 intersections the order dict allows order to be maintained 
            for dict items so we know which sphere intersections are which 
        '''

    def add_sphere(self, center):
        self.row.append(center)
        self.update_sphere_intersections()
        # IMPORTANT need to add an update for the last sphere of the row to see where it intersections the edge xz plane

    def update_sphere_intersections(self):
        if len(self.row) < 2:  # meaning there is only one sphere so there are no intersections
            return
        last_sphere = self.row[-1]
        sec_last_sphere = self.row[-2]
        inter_r, inter_center, many_points = sphere_intersection(sec_last_sphere, last_sphere, self.b, self.r)
        key = (sec_last_sphere.center[0], sec_last_sphere.center[1], sec_last_sphere.center[2], last_sphere.center[0],
               last_sphere.center[1], last_sphere.center[2])
        self.sphere_inters[key] = [inter_r, inter_center, many_points]

    def plot_whole_row(self):
        # Plot both spheres and this intersection
        ax_out = get_generic_3D_axis()
        ax_out = draw_cube_from_lines(self.cube_lines, ax_out)
        for sphere in self.row:
            ax_out = plot_sphere(sphere.center, self.r, ax_out)

        for key, value in self.sphere_inters.items():
            ax_out, _ = plot_circle_points(value[0], value[1], ax_out)

        plot_the_axis(ax_out, title="Plot Row of Spheres")