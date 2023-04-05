import rospy
import numpy as np
import matplotlib.pyplot as plt
from spline_ipp.controller import *

def do_run():
    try:

        cont = controller()

        # control points are [x, y, theta]. x and y have max of 11
        controlPoints = [[0,0],[0.5,0.2],[1.3,1.3], [-1.2, 2], [-0.5, -0.2], [0, 0]]
        splineTime = [0,40]



    except rospy.ROSInterruptException:
        pass