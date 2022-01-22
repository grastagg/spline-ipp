from collections import OrderedDict
from upper_bound.main_helper import get_3d_distance, determine_sig_rad, \
    get_generic_3D_axis, draw_cube_from_lines, plot_the_axis, plot_scatter_points, \
    plot_sphere, plot_circle_points

class Rect_of_Spheres():
    def __init__(self, b, r, cube_lines):
        self.b = b
        self.r = r
        self.rows = []
        ''' ^^ List of row objects which contain spheres '''
        self.cube_lines = cube_lines
        self.row_inters = OrderedDict()

    def add_row(self, row):
        self.rows.append(row)
        self.update_intersections()

    def update_intersections(self):
        if len(self.rows) < 2:  # meaning there is only one row so there are no intersections
            return
        # IMPORTANT find intersections between all spheres in adjacent rows in this plane
        return

    def plot_whole_rect(self):
        # Plot both spheres and intersections
        ax_out = get_generic_3D_axis()
        ax_out = draw_cube_from_lines(self.cube_lines, ax_out)
        for row in self.rows:
            for sphere in row.row:
                ax_out = plot_sphere(sphere.center, self.r, ax_out)

            for key, value in row.sphere_inters.items():
                ax_out, _ = plot_circle_points(value[0], value[1], ax_out)

        plot_the_axis(ax_out, title="Plot Plane of Spheres")