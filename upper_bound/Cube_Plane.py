import numpy as np

class Cube_Plane():
    def __init__(self, points):
        ''' We only three points to determine the equation for a plane '''
        self.points = points
        self.A, self.B, self.C, self.D = self.calculate_plane_equation()


    def calculate_plane_equation(self):
        '''
            Used this website to determine the plane equation
            https://tutorial.math.lamar.edu/classes/calciii/eqnsofplanes.aspx
            Returns the values corresponding to Ax + By + Cz = D
        '''
        points = [np.array(point) for point in self.points]
        p1, p2, p3 = points[0], points[1], points[2]
        p1_p2 = p2 - p1
        p1_p3 = p3 - p1
        normal = np.cross(p1_p2, p1_p3)

        d = np.dot(p1, normal)
        # IMPORTANT: we might need to negate D here, but I'm not sure....
        return normal[0], normal[1], normal[2], d


    def __repr__(self):
        build = "Plane: A: "
        build = build + str(self.A) + " B: "
        build = build + str(self.B) + " C: "
        build = build + str(self.C) + " D: "
        build = build + str(self.D)
        return build