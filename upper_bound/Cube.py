import matplotlib.pyplot as plt
from upper_bound.Cube_Lines import Cube_Line
from upper_bound.Cube_Plane import Cube_Plane
from upper_bound.main_helper import get_generic_3D_axis, draw_cube_from_lines, plot_the_axis, plot_planes

class Cube():
    def __init__(self, b):
        '''
            Cube object for 3D upper bound, defined only by the side length boundary b,
            forced to be positioned at (0,0,0)
        '''
        ''' Create the line segments that make up the boundaries '''
        self.b = b
        self.lines = self.generate_line_segments(b)
        self.planes = self.generate_planes(b)





    def plot_cube_using_lines(self, title='Cube'):
        ax_out = get_generic_3D_axis()
        ax_out = draw_cube_from_lines(self.lines, ax_out)
        plot_the_axis(ax_out, title=title)


    ''' ---------------------------               Cube helper methods               --------------------------- '''
    def generate_planes(self, b):
        ''' We generate all the planes associated with the cube, there are 6 planes total '''
        plane_1 = Cube_Plane( [(0,0,0), (b,0,0), (0,0,b)] )
        plane_2 = Cube_Plane( [(b,0,0), (b,b,0), (b,b,b)] )
        plane_3 = Cube_Plane( [(0,b,0), (b,b,0), (b,b,b)] )
        plane_4 = Cube_Plane( [(0,0,0), (0,b,0), (0,0,b)] )
        plane_5 = Cube_Plane( [(0,0,b), (b,0,b), (b,b,b)] )
        plane_6 = Cube_Plane( [(0,0,0), (b,0,0), (b,b,0)] )
        return [plane_1, plane_2, plane_3, plane_4, plane_5, plane_6]

    def generate_line_segments(self, b):
        '''
            Cubes have 12 edges that can each by defined as a line segment.
            This method determines/generates the 12 corresponding line
            segments of a cube starting at (0,0,0) with length of b.
        '''
        line_1 = Cube_Line((0,0,0), (b,0,0), b)
        line_2 = Cube_Line((0,0,0), (0,b,0), b)
        line_3 = Cube_Line((0,0,0), (0,0,b), b)
        line_4 = Cube_Line((b,0,0), (b,b,0), b)
        line_5 = Cube_Line((b,0,0), (b,0,b), b)
        line_6 = Cube_Line((0,b,0), (b,b,0), b)
        line_7 = Cube_Line((0,b,0), (0,b,b), b)
        line_8 = Cube_Line((0,0,b), (b,0,b), b)
        line_9 = Cube_Line((0,0,b), (0,b,b), b)
        line_10 = Cube_Line((0,b,b), (b,b,b), b)
        line_11 = Cube_Line((b,0,b), (b,b,b), b)
        line_12 = Cube_Line((b,b,0), (b,b,b), b)
        lines = [line_1, line_2, line_3, line_4, line_5, line_6, line_7, line_8, line_9, line_10, line_11, line_12]
        return lines
