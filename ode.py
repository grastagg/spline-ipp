import math
import numpy as np
from scipy import integrate



class myfuncs(object):
    '''
        This is an extra wrapper class for integrate, it allows us to do ode45 for complex numbers
        :param f: descr
        :param fargs: descr
    '''
    def __init__(self, f, fargs=[]):
        self._f = f
        self.fargs = fargs

    def f(self, t, y):
        return self._f(t, y, *self.fargs)


def calc_ode45( step_size, theta_in,velocity_in, p):
    '''
        Descr
        :param step_size: Also known as tspan, this is the total time span we cover for this whole ode45
        :param p: Global Parameters for this run
        :return t:
        :return y:
    '''
    # print("theta_in",theta_in)
    # print(colored("---Top of calc_ode45---", 'blue'))
    if p['ode_function'] == 'particle_ode':
        f = particle_ode
    else:
        raise Warning("No ode45 function assigned")

    # print("Params for the ode45 method:")
    # print("Function name: %s" % str(p['ode_function']))
    # print("Timestep: %s" % str(step_size))
    # print("y_0: %s" % str(p['y_0']))
    # print("N: %s" % str(p['num_part']))
    # print("Theta d: %s" % str(p['theta_d']))
    # print("K: %s" % str(p['K']))
    # print("Boundary: %s" % str(p['boundary']))

    return ode45(f, step_size, theta_in,velocity_in, p )


def ode45( f, step_size, theta_in,velocity_in, p ):
    '''
        Descr
        :param f: The function that will be used during the integration process
        :param step_size: Also known as tspan, this is the total time span we cover for this whole ode45
        :param p: Global Parameters for this run
        :return t:
        :return y:
    '''
    y0 = p['y_0']
    # print("y0",y0)
    # print("Y0",y0)
    y_temp = []
    if isinstance(y0[0],tuple):
        for ele in y0:
            for e in ele:
                y_temp.append(e)
        # y0 = [list(ele) for ele in y0]
        y0 = y_temp
    N = p['num_part']
    theta_d = theta_in
    K = p['K']
    # boundary = p['boundary']
    boundary = p['dim_sizes'][0]
    t0, t1 = step_size[0], step_size[1]                # start and end
    t = np.linspace(t0, t1, p['point_evaluation'])  # the points of evaluation of solution
    # print("t",t)

    # y = np.zeros((len(t), len(y0)))#, dtype=complex)   # array for solution
    # y[0, :] = y0

    # y = np.zeros((len(t),len(y0)))   # array for solution
    # print("y",y)
    # y[0, :] = y0

    case = myfuncs(particle_ode, fargs=[N, theta_d,velocity_in, K, boundary, p])

    return actual_ode(case, y0, t0, t)


def actual_ode( case, y0, t0, t ):
    # print("Y0",y0)
    # print("t0",t0)
    solver = integrate.ode(case.f)

    solver.set_initial_value(y0, [t0])

    t_, y_ = [], []
    t_.append(t0)
    y_.append(y0)
    for i in range(1, t.size):  # we start at index 1 because we already input the initial value of y0 at index 0
        solver.integrate(t[i])
        y_.append(solver.y)
        t_.append(solver.t)

    y = np.asarray(y_)
    t = np.asarray(t_)
    # print("y_ode_func",y.shape)
    # print("t type: %s" % str(type(t)))
    # print("t size: %s" % str(t.size))
    # print("t: %s" % str(t))
    # print("y type: %s" % str(type(y)))
    # print("y shape: %s" % str(y.shape))
    # print("y: %s" % str(y))
    return t, y

def particle_ode( t, y, N, theta_d, velocity_in, K, boundary, p ):
    '''
        Descr
        :param t: descr
        :param y: descr
        :param N: descr
        :param theta_d: descr
        :param K: descr
        :param boundary: descr
        :param p: Global Parameters for this run
        :return: y_dot,
    '''
    r = y[0:(N*p["num_spatial_dims"])]
    # print("r",r)
    # print("r",r)
    theta = y[ (N*p["num_spatial_dims"]): ]
    # print("theta", theta)
    # print("theta",theta)

    # ------ REPLACES GET BETA ------
    # adjust r to come in according to the correct column form [[x1, y1, z1], [x2, y2, z2], ... ]
    # nsd = p['num_spatial_dims']
    # column_dims = np.stack( [ r[ i*nsd : ((i*nsd) + nsd)] for i in range( int(r.shape[0]/nsd) )] )
    # f_field = get_beta(column_dims, boundary, p)
    # f = f_field.flatten().reshape(1, -1)
    f = get_beta_wrapper(r, boundary, p)
    # f = get_beta(r, boundary, p)
    # ------ REPLACES GET BETA ------
    # f = get_beta(r, boundary, p)  # OLD GET_BETA

    # eith = np.asarray( [ np.exp(t) * complex(np.cos(theta[iter].real), np.sin(theta[iter].real)) for iter in range(theta.shape[0]) ] )
    speed = velocity_in
    eith = np.zeros(r.shape)
    ind = 0
    # print("eith", eith)
    if p['num_spatial_dims'] == 3:
        for i in range(len(theta)):
            if i % 2 == 0:
                alpha = theta[i]
                beta = theta[i+1]

                temp = speed * [np.sin(beta)*np.cos(alpha), np.sin(beta)*np.sin(alpha),np.cos(beta)]
                for i in range(3):
                    eith[ind] = temp[i]
                    ind += 1
        y_dot = eith  # + f
        # print("f",f)

        tmp_dot = K * (theta_d.reshape((p['num_spatial_dims'] - 1) * p['num_part']) - theta)
        # print("tmp_dot", tmp_dot)
        y_dot = np.concatenate((y_dot.flatten(), tmp_dot), axis=0)
        # print("y_dot",y_dot)

    else:
        eith = np.asarray([[ speed[iter] * np.cos(theta[iter]), speed[iter] * np.sin(theta[iter] )] for iter in range(theta.shape[0])])
        y_dot = eith  # + f
        # print("theta_d",theta_d)
        if p['lawn_mower']:
            tmp_dot = K * (theta_d.flatten() - theta)
        else:
            tmp_dot = theta_d.flatten()#K * (theta_d.flatten() - theta)
        y_dot = np.concatenate((y_dot.flatten(), tmp_dot), axis=0)
        # print("y_dot",y_dot)
    return y_dot

# ------ REPLACES GET BETA ------
def get_beta_wrapper(r, boundary, p, flatten=True):
    '''
        This is a wrapper for the legacy code pieces that need to turn the r data into the correct format
        Not all the methods need to use this method, they can access get_beta directly, this is for the
        methods that have r in the format of [x, y, x,y, x,y] etc. this will return the f field in the
        correct format as well which is the same format as r...the other method returns everything in
        terms of columns which makes more sense, but we don't want to re-write all the code so we
        wrap it for legacy
    '''
    nsd = p['num_spatial_dims']
    column_dims = np.stack([r[i * nsd: ((i * nsd) + nsd)] for i in range(int(r.shape[0] / nsd))])
    f = get_beta(column_dims, boundary, p)
    if flatten:
        f = f.flatten().reshape(-1, 1)
    return f

def get_beta(r, boundary, p):
    '''
        r comes in where the number of columns is the number of dimensions
        example: [ [x1, y1, z1], [x2, y2, z2] ... ]
    '''

    nsd = p['num_spatial_dims']
    # stacked_r = np.stack([r[i * nsd:i * nsd + nsd] for i in range(p['num_part'])])
    # ^^ stacks r such that it is in the form of columns of [[x, y], [x, y], ..., [x,y]]
    r_vector = [r[:, i] for i in range(r.shape[1])]
    # ^^ turns the stacks into array of arrays with form [ array[x,y], array[x,y], ..., ] don't ask why
    f_field = p['wind_generator'].sample_field(r_vector, test_points_bool=False)
    # this var comes back and shows the wind-field in each corresponding column of input
    return f_field
# ------ REPLACES GET BETA ------

# def get_beta( r, boundary, p ):
#     '''
#         Gets Beta
#         :param r: The current position of the particle in a complex number form?
#         :param boundary: The boundary of the windfield in complex number form?
#         :param p: The parameters of the whole run
#         :return: The estimated beta in terms of a numpy array of 2 values and those values are in complex number form?
#     '''
#     # print("test",get_estimated_beta( r, p['a_r'], boundary))
#     return np.asarray( [ get_estimated_beta( r, p['a_r'], boundary)])#, get_estimated_beta(r, p['a_i'], boundary), get_estimated_beta( r, p['a_r'], boundary)] )


def get_estimated_beta( r, a, boundary ):
    '''
        Gets Estimated beta Beta
        :param r: The current position of the particle in a complex number form
        :param boundary: The boundary of the windfield in complex number form
        :param p: The parameters of the whole run
        :return: The estimated beta in terms of a numpy array of 2 values and those values are in complex number form?
    '''
    s = np.asarray( [ a.shape[0], 1 ] )
    len_ = a.shape[0]
    b2 = np.zeros( r.shape )

    max_, r_count, i_count, total = 0, 0, 0, 0
    counting_i = False

    while total < len_:
        b2 = b2 + a[total] * get_flow_field_basis( r, boundary, r_count, i_count )
        total = total + 1

        max_, i_count, r_count, counting_i = real_imag_conditional(max_, i_count, r_count, counting_i)
    return b2

def get_flow_field_basis( r, boundary, r_count, i_count ):
    '''
        Descr
        :param r: descr
        :param boundary: descr
        :param r_count: descr
        :param i_count: descr
        :return bs:
    '''
    factor_r = math.pi / boundary
    factor_i = math.pi / boundary
    bs = np.cos( factor_i * i_count * r.imag ) * np.cos( factor_r * r_count * r.real )
    return bs


def real_imag_conditional( max_, i_count, r_count, counting_i ):
    '''
        Descr
        :param max_: descr
        :param i_count: descr
        :param r_count: descr
        :param counting_i: descr
        :return all of them ^ updated:
    '''
    if counting_i and i_count == max_:
        counting_i = False
        r_count = 0
    elif i_count == max_ and r_count >= (max_ - 1):
        max_ += 1
        r_count = max_
        i_count = 0
        counting_i = True
    elif counting_i:
        i_count += 1
    else:
        r_count += 1
    return max_, i_count, r_count, counting_i