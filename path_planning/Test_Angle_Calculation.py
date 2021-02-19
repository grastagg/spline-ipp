import numpy as np
import math
import cmath
from math import atan2,degrees
import matplotlib.pyplot as plt

def GetAngleOfLineBetweenTwoPoints(p1, p2): # where p1 and p2 come in as tuples of points (x,y)
    xDiff = p2[0] - p1[0]
    yDiff = p2[1] - p1[1]
    return degrees(atan2(yDiff, xDiff))

def GetAngleOfLineBetweenTwoComplexPoints(p1, p2): # where p1 and p2 come in as complex numbers
    xDiff = p2.real - p1.real
    yDiff = p2.imag - p1.imag
    return degrees(atan2(yDiff, xDiff))

# # Case where x1 < x2 and y1 > y2
# x1 = 3
# y1 = 7
# x2 = 5
# y2 = 2
# c_1 = 3 + (1j * 7)
# c_2 = 5 + (1j * 2)

# # Case where x1 < x2 and y1 < y2
# x1 = 3
# y1 = 2
# x2 = 5
# y2 = 7
# c_1 = 3 + (1j * 2)
# c_2 = 5 + (1j * 7)

# # Case where x1 > x2 and y1 > y2
# x1 = 8
# y1 = 7
# x2 = 3
# y2 = 2
# c_1 = 8 + (1j * 7)
# c_2 = 3 + (1j * 2)

# Case where x1 > x2 and y1 < y2
x1 = 6
y1 = 4
x2 = 1
y2 = 8
c_1 = 6 + (1j * 4)
c_2 = 1 + (1j * 8)

p_1 = (x1, y1)
p_2 = (x2, y2)

# Plots
plt.scatter(x1,y1, label="Agent")
plt.scatter(x2,y2, label="Goal")
plt.title("Points in Space")
plt.legend()
ax = plt.gca()
ax.set(xlim=(0, 10), ylim=(0, 10))
plt.show()

theta = GetAngleOfLineBetweenTwoPoints(p_1, p_2)
print("Angle of Line between x,y points in degrees: %s" % str(theta))

theta = GetAngleOfLineBetweenTwoComplexPoints(c_1, c_2)
print("Angle of Line between complex points in degrees: %s" % str(theta))