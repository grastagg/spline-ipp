import sys
import math
import numpy as np
from scipy import integrate
from termcolor import colored
import matplotlib.pyplot as plt


class myfuncs(object):
    def __init__(self, f, fargs=[]):
        self._f = f
        self.fargs = fargs

    def f(self, t, y):
        return self._f(t, y, *self.fargs)


def calc_ode45( step_size, p ):
    print(colored("---Top of calc_ode45---", 'blue'))
    if p['ode_function'] == 'particle_ode':
        f = particle_ode
    else:
        raise Warning("No ode45 function assigned")

    print("Params for the ode45 method:")
    print("Function name: %s" % str(p['ode_function']))
    print("Timestep: %s" % str(step_size))
    print("y_0: %s" % str(p['y_0']))
    print("N: %s" % str(p['num_part']))
    print("Theta d: %s" % str(p['theta_d']))
    print("K: %s" % str(p['K']))
    print("Boundary: %s" % str(p['boundary']))

    ode45( f, step_size, p )

    return 0, 0


def vdp1(t, y):
    return np.array([y[1], (1 - y[0]**2)*y[1] - y[0]])

def ode45( f, step_size, p ):
    y0 = p['y_0']
    N = p['num_part']
    theta_d = np.asarray( p['theta_d'] )
    K = p['K']
    boundary = p['boundary']
    t0, t1 = step_size[0], step_size[1]                # start and end
    print("t0: %s" % str(t0))
    print("t1: %s" % str(t1))
    t = np.linspace(t0, t1, p['point_evaluation'])  # the points of evaluation of solution
    # y0 = [2, 0]                   # initial value
    print("y0: %s" % str(y0))
    y = np.zeros((len(t), len(y0)), dtype=complex)   # array for solution
    y[0, :] = y0
    print("y: %s" % str(y))
    print("y0: %s" % str(y0))
    # r = integrate.ode(vdp1).set_integrator("dopri5")  # choice of method
    # r = integrate.complex_ode(particle_ode).set_integrator("dopri5")
    # r.set_initial_value(y0, t0)  # initial values

    ####################################################################################################################
    # class myfuncs(object):
    #     def __init__(self, f, fargs=[]):
    #         self._f = f
    #         self.fargs = fargs
    #
    #     def f(self, t, y):
    #         return self._f(t, y, *self.fargs)

    # def f(t, y, Omega, A, B):
    #     return -1j * (A + np.cos(Omega * t) * B).dot(y)

    # A = np.random.ranf((N, N))
    # A = (A + A.T) / 2.0
    #
    # B = np.random.ranf((N, N))
    # B = (B + B.T) / 2.0
    #
    # v0 = np.zeros((N,), dtype=np.float64)
    # v0[0] = 1.0
    #
    # t0 = 0

    case = myfuncs(particle_ode, fargs=[N, theta_d, K, boundary, p])
    solver = integrate.complex_ode(case.f)
    solver.set_initial_value(y0, t0)
    solver.integrate(t[1])
    ####################################################################################################################


    # EVERYTHING SEEMS GOOD TO HERE AT THE FOR LOOP------------------------------------------------------
    for i in range(1, t.size):         # we start at index 1 because we already input the intial value of y0 at index 0
       y[i, :] = r.integrate(t[i]) # get one more value, add it to the array
       if not r.successful():
           raise RuntimeError("Could not integrate")

    print("t type: %s" % str(type(t)))
    print("t size: %s" % str(t.size))
    print("t: %s" % str(t))
    print("y shape: %s" % str(y.shape))
    # print("y: \n%s" % str(y))




def particle_ode( t, y, N, theta_d, K, boundary, p ):
    r = y[0:N]
    theta = y[ N: (2*N) ]

    f = get_beta(r, boundary, p)

    eith = np.exp( t * theta )  # ***

    y_dot = eith + f
    y_dot = K * (theta_d - theta)

    return y_dot


def get_beta( r, boundary, p ):
    '''
    Gets Beta
    :param r: The current position of the particle in a complex number form?
    :param boundary: The boundary of the windfield in complex number form?
    :param p: The parameters of the whole run
    :return: The estimated beta in terms of a numpy array of 2 values and those values are in complex number form?
    '''
    return np.asarray( [ get_estimated_beta( r, p['a_r'], boundary) + get_estimated_beta(r, p['a_i'], boundary) * 1j ] )


def get_estimated_beta( r, a, boundary ):
    '''
        Gets Estimated beta Beta
        :param r: The current position of the particle in a complex number form?
        :param boundary: The boundary of the windfield in complex number form?
        :param p: The parameters of the whole run
        :return: The estimated beta in terms of a numpy array of 2 values and those values are in complex number form?
    '''
    s = np.asarray( [ a.shape[0], 1 ] )
    len_ = a.shape[0]
    b2 = np.zeros( r.shape )

    max = 0
    r_count = 0
    i_count = 0
    counting_i = False
    total = 0

    while total < len_:
        b2 = b2 + a[total] * get_flow_field_basis( r, boundary, r_count, i_count )
        total = total + 1

        if counting_i and i_count == max:
            counting_i = False
            r_count = 0
        elif i_count == max and r_count >= (max - 1):
            max += 1
            r_count = max
            i_count = 0
            counting_i = True
        elif counting_i:
            i_count += 1
        else:
            r_count += 1

    return b2

def get_flow_field_basis( r, boundary, r_count, i_count ):
    factor_r = math.pi / boundary.real
    factor_i = math.pi / boundary.imag
    bs = np.cos( factor_i * i_count * r.imag ) * np.cos( factor_r * r_count * r.real )
    return bs