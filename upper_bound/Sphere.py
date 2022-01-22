import numpy as np

class Sphere():
    def __init__(self, center, r):
        self.r = r
        self.center = center
        self.A, self.B, self.C, self.D = self.parametric_sphere_eq()

    def parametric_sphere_eq(self):
        ''' Using equation: x**2 + y**2 + z**2 + Ax + By + Cz + D = 0 '''
        A = -2 * self.center[0]  # -2*x
        B = -2 * self.center[1]  # -2*y
        C = -2 * self.center[2]  # -2*z
        D = self.center[0]**2 + self.center[1]**2 + self.center[2]**2 - self.r**2

        assert self.r == (.5 * np.sqrt(A**2 + B**2 + C**2 - 4*D))
        return A, B, C, D

    def __repr__(self):
        build = "Sphere - Center: "
        build = build + str(self.center)
        build = build + " with Radius: "
        build = build + str(self.r)
        build = build + " A: "
        build = build + str(self.A)
        build = build + " B: "
        build = build + str(self.B)
        build = build + " C: "
        build = build + str(self.C)
        build = build + " D: "
        build = build + str(self.D)
        return build