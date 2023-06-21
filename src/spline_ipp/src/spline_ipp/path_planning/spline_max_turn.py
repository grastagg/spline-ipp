from scipy.integrate import odeint

import numpy as np

import matplotlib.pyplot as plt

from scipy import interpolate


def f(state,t,omega):
    v = .2
    # omega = .1
    theta = state[2]
    x_dot = v * np.cos(theta)
    y_dot = v * np.sin(theta)
    theta_dot = omega
    return [x_dot,y_dot,theta_dot]

def compute_curved_spline():
    t0 = 0
    tf = 20
    num_cont_points = 20 

    t = np.linspace(0,20,100)
    x_initial = [0,0,0]


    #create knot points for the spline
    knot_points = np.linspace(t0, tf, num_cont_points - 2, endpoint=True)
    knot_points = np.append([t0, t0, t0], knot_points)
    knot_points = np.append(knot_points, [tf, tf, tf])
    # print("knot points",knot_points)


    fp = 1000
    tolerance = 1e-9
    omega = 2
    omega_decrament = 0.01
    while fp > tolerance:
        x_out = odeint(f, x_initial, t,args = (omega,))
        tck_u,fp,ier,msg= interpolate.splprep([x_out[:,0],x_out[:,1]],u = t, k = 3,t = knot_points,task=-1,full_output=1)
        print("fp",fp)
        print("omega", omega)
        omega -= omega_decrament
    # t = interpolate.splprep([x_out[:,0],x_out[:,1]],u = t, k = 3,t = knot_points,task=-1,full_output=1)
    # print(out)

    # print(tck)
    tck,u = tck_u
    t_knot,c,k = tck
    c = np.array(c).T
    print("NUM CONTROL POINTS", c.shape)
    # print("control poitns",c)
    # print(t_knot)




def rotate_translate_spline(control_points, p0, theta):
    homogenous_tranform = np.array([[np.cos(theta), -np.sin(theta), p0[0]],[np.sin(theta), np.cos(theta), p0[1]],[0,0,1]])
    print("hom", homogenous_tranform)

    new_control_points = np.zeros_like(control_points)
    for i,point in enumerate(control_points):
        homgenous_point = np.ones((3,1))
        homgenous_point[0:2,0] = point
        transformed_control_point = homogenous_tranform @ homgenous_point
        new_control_points[i,:] = transformed_control_point[0:2,0]
        print(transformed_control_point)
    print(control_points)
    return new_control_points

p0 = [5,5]
heading = 270 * np.pi / 180

new_control_points = rotate_translate_spline(c,p0,heading)


spline = interpolate.BSpline(t_knot,new_control_points, k, extrapolate=False)

fig, ax = plt.subplots()
ax.plot(x_out[:,0],x_out[:,1])
ax.plot(spline(t)[:,0],spline(t)[:,1])
# plt.plot(c[:, 0], c[:, 1], 'k--', label='Control polygon', marker='o',)
ax.plot(new_control_points[:, 0], new_control_points[:, 1], 'k--', label='Control polygon', marker='o',)
ax.set_aspect('equal')
plt.show()


