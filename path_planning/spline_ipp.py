import numpy as np
import matplotlib.pyplot as plt
from scipy import interpolate

from pyoptsparse import Optimization, OPT, IPOPT
import copy

from ortools.constraint_solver import routing_enums_pb2
from ortools.constraint_solver import pywrapcp
from scipy.spatial import distance_matrix

from autograd import grad
import scipy

import os
os.environ['NUMPY_EXPERIMENTAL_ARRAY_FUNCTION'] = '0'
import numpy as np

class Spline_Ipp:
    def __init__(self,waypoints,P,i):
        #this is a list of waypoints for the path planner to follow
        self.waypoints = waypoints

        #index of path planner to know which agent it corresponds to
        self.agent_index = i

        #number of control points for spline segments
        self.num_cont_points = 7

        #lower and upper bounds for position of control points
        self.lb = -10
        self.ub = 60

        #how much longer should spline path be than strait line path
        self.max_dist_mult = 1.3

        #uppder and lower turn rate limits
        self.u_lower_limit = -5
        self.u_upper_limit = 5

        #upper and lower velocity limits
        self.v_lower_limit = 5
        self.v_upper_limit = 10

        #upper limit for final time of spline
        self.tf_upper = 100

        #number of discrete samples for integral and other calculations
        self.num_samples = 40

        #maximum angle between end of current spline and next waypoint
        self.max_angle = .5

        self.current_waypoint = 0

        self.p = P
        
        #
        self.spline = None

        #time since last trajectory planned
        self.path_planner_t0 = 1000
        self.spline_tf = 1

        self.other_agent_splines = {}
        self.other_agent_paths = {}

        self.Lambda = None
        self.other_agent_lambda = {}
        self.other_agent_ind_points = {}
        self.path_planning_inducing_points = None

        self.sampling_frequency = .3


    def update_other_agent_path(self,agent_id,spline,other_lambda,other_inducing_points):
        self.other_agent_lambda[agent_id] = other_lambda
        self.other_agent_ind_points[agent_id] = other_inducing_points
        self.other_agent_splines[agent_id] = spline

    def get_u(self):

        out_d1 = self.spline.derivative(1)(self.path_planner_t0)
        out_d2 = self.spline.derivative(2)(self.path_planner_t0)
        x1_dot = out_d1[0]
        x2_dot = out_d1[1]
        x1_ddot = out_d2[0]
        x2_ddot = out_d2[1]

        u = (np.multiply(x1_dot, x2_ddot) - np.multiply(x2_dot, x1_ddot)) / (np.square(x1_dot) + np.square(x2_dot))
        ##print("u",u)
        v = np.sqrt(np.square(x1_dot) + np.square(x2_dot))
        ##print("v",v)
        self.path_planner_t0 += self.p['time_step_ode']

        ##print("TEST")
        ##print("TEST")
        ##print("TEST")
        ##print("I am agent:", self.agent_index)
        ##print("my current path is", self.spline.c)
        ##print("i have:")
        # for key in self.other_agent_splines:
        #    #print("agent", key, "s path")
        #    #print(self.other_agent_splines[key].c)
        #    #print("inducing points",self.other_agent_ind_points[key])
        #    #print("lambda", self.other_agent_lambda[key])

        return u,v
    
    def get_current_trajectory(self,p0,initial_heading,sparse_model,tf,agent):
        '''
        p0: starting position for the trajectory (maybe current position of the agent)
        '''
       #print("initial heading",initial_heading)
       #print("p0",p0)
        pf = self.waypoints[self.current_waypoint]
        print(self.waypoints)
        max_dist = self.max_dist_mult * np.sqrt((p0[0]-pf[0])**2+(p0[1]-pf[1])**2)

        #starting time of spline (we assume each segment starts at t=0
        t0 = 0
        tf_initial = 1

        next_wp = self.waypoints[self.current_waypoint + 1]
        self.path_planner_t0 = 0

        #if this is the first spline segment
        if self.spline == None:
            # step = 1000
            # step_x = -np.cos(initial_heading)*step
            # step_y = -np.sin(initial_heading) * step
            ##print("p0",p0)
            # previous_control_point = np.zeros(p0.shape)
            # previous_control_point[0] = p0[0] + step_x
            # previous_control_point[1] = p0[1] + step_y
            v0 = self.v_lower_limit #initial velocity
            ##print(self.waypoints)
        else:
            ##print("previous control points",self.spline.c)
            # previous_control_point = self.spline.c[-2]
            ##print("previous control point",previous_control_point)
            tf = self.spline.t[-1]
            v0 = np.linalg.norm(self.spline.derivative(1)(tf))

        spl = self.mini_func_w_in_sat_py_opt(p0, pf, self.num_cont_points, self.lb, self.ub, max_dist, self.u_lower_limit, self.u_upper_limit, self.v_lower_limit,
                                  self.v_upper_limit,t0,tf_initial,self.tf_upper,self.num_samples,next_wp,self.max_angle,sparse_model,v0,initial_heading,agent)
        #if this is not the first spline segment
        # else:

        self.spline = spl
        print("new spline",self.spline.c)
        # self.current_waypoint += 1
        self.spline_tf = spl.t[-1]
        self.compute_path_planning_lamda(sparse_model)
       #print(self.Lambda)
        return spl

    # def spline_seg(self,control_points,t0,tf):
    #     '''
    #     Wrapper function for scipy bspline class, this creates a uniform bpline with control points and start and stop time specified by parameters
    #     params:
    #         control_points: control points of the spline
    #         t0: intial time of the spline (usually 0)
    #         tf: final time of the spline (this is changed by the optimizer
    #     returns:
    #         scipy bspline class
    #     '''
    #     x = control_points[:, 0]
    #     l = len(x)
    #     t = np.linspace(t0, tf, l - 2, endpoint=True)
    #
    #     t = np.append([t0, t0, t0], t)
    #     t = np.append(t, [tf, tf, tf])
    #
    #     spline = interpolate.BSpline(t, control_points, 3)
    #
    #     return spline


    def integrate_uncertainty(self,spline,num_points,sparse_model,inv_K_uu,z_comb,lambda_all,agent):
        '''
        find the path integral of the uncertainty, Should fix this one to work faster with GP
        params:
            spline: scipy bspline class to integrate over
            num_points: how many discrete points to approximate the integral over
        returns:
            sum_u: approximate path integral of the uncertainty
            totol_dist: the approximate lenght of the spline
        '''
        dt = self.sampling_frequency

        t0 = spline.t[0]
        tf = spline.t[-1]

        # num_points = int(tf/dt)
        # print(num_points)
        t = np.linspace(t0, tf, num_points, endpoint=True)
        # x = spline(t)[:,0]
        # y = spline(t)[:,1]

        spl_d = spline.derivative(1)

        sum_u = 0
        total_dist = 0
        dt = t[1]-t[0]
        uncertainties = np.zeros(num_points-1)
        ksu_all = []
        p_dot_int_all = np.zeros((2,num_points-1))
        norm_p_dot_all_int = np.zeros(num_points-1)
        for i in range(num_points - 1):
            # dist = np.sqrt((x[i] - x[i + 1]) ** 2 + (y[i] - y[i + 1]) ** 2)
            t_temp = (t[i] + t[i + 1]) / 2
            p_dot_int_all[:,i] = spl_d(t_temp)
            p_dot = p_dot_int_all[:,i]
            norm_p_dot_all_int[i] = np.linalg.norm(p_dot)
            dist = norm_p_dot_all_int[i]*dt
            # print("i",i)
            # print("t[i]", t[i])
            # print("spl_d(t[i])",spl_d(t[i]))
            # print("dist",dist)
            # X = np.array([[(x[i] + x[i + 1]) / 2,  (y[i] + y[i + 1]) / 2]])
            # print("np.array([[(x[i] + x[i + 1]) / 2,  (y[i] + y[i + 1]) / 2]])",X)

            X = np.array([[spline(t_temp)[0], spline(t_temp)[1]]])
            # print("np.array([spline(t_temp)[0], spline(t_temp)[1]])",X)
            uncertainties[i],K_su = self.get_uncertainty(X,sparse_model,inv_K_uu,z_comb,lambda_all,agent)
            ksu_all.append(K_su)
            sum_u +=  uncertainties[i] * dist
            # sum_u += self.get_uncertainty(X, sparse_model, inv_K_uu,
            #                               agent)
            total_dist += dist
        # print(sum_u)

        # X_temp = np.zeros((len(x),2))
        # X_temp[:,0] = x
        # X_temp[:,1] = y
        #
        # tmp_unc = self.get_uncertainty(X_temp,sparse_model,inv_K_uu,agent)
        # sum_u = np.sum(tmp_unc.diagonal()[:-1])
        return sum_u, total_dist,uncertainties, ksu_all, norm_p_dot_all_int,p_dot_int_all


    def get_uncertainty(self,X,sparse_model,inv_K_uu,z_comb,lambda_all,agent,test_points = False):
        if test_points:
            X = self.p['want']
        # else:
        #     X = np.array([[x,y]])
        # print(np.array([[x,y]]).shape)
        cov,Ksu = sparse_model.prediction_no_update(inv_K_uu,X,agent,z_comb,lambda_all)
        # return cov
        return cov,Ksu

    def plot_uncertainty(self,lb,ub,n_2,fig,ax):
        x = np.linspace(lb, ub, n_2)
        y = np.linspace(lb, ub, n_2)

        [X, Y] = np.meshgrid(x, y)

        uncertainty = np.zeros(X.shape)
        for i in range(len(x)):
            for j in range(len(y)):
                uncertainty[i][j] = self.get_uncertainty(X[i][j], Y[i][j])
        ax.set_aspect('equal', adjustable='box')
        c = plt.pcolor(X, Y, uncertainty)
        plt.colorbar(c)


    def plot_spline(self,spl,num_points,spline_color,control_color):
        t0 = spl.t[0]
        tf = spl.t[-1]
        t = np.linspace(t0, tf, num_points, endpoint=True)
        x = spl(t)[:,0]
        y = spl(t)[:,1]
        plt.plot(x,y,c = spline_color)
        plt.scatter(x,y,c = spline_color)
        control_points = spl.c
        plt.plot(control_points[:, 0], control_points[:, 1], 'k--', label='Control polygon', marker='o',
                 markerfacecolor=control_color)

    def  compute_path_planning_lamda(self,sparse_model):
        print("updateing agent", self.agent_index,"ind points")

        #compute future points that I will sample
        num_samples = int(self.spline.t[-1] / self.p['time_step_measurment'])
        num_inducing_points = int(num_samples/2)
        tf = self.spline.t[-1]
        t = np.linspace(0,tf,num_inducing_points)
        #future inducing points
        fut_ind = self.spline(t)[1:]

        t = np.linspace(0,tf,num_samples)
        #future measurments
        fut_meas = self.spline(t)[1:]


       #print("current inducing points",sparse_model.inducing_points)
       #print("future inducing points",fut_ind)

        X_u_comb = np.concatenate([sparse_model.inducing_points,fut_ind])
       #print("combined",X_u_comb)

        X_comb = np.concatenate([sparse_model.X,fut_meas])
        print("sparse model inducing points",sparse_model.inducing_points)
        print("future inducing points",fut_ind)
        ''' ---- Build K_uu ---- '''
        K_uu = sparse_model.create_diff_list_and_K(X_u_comb, X_u_comb)

        ''' ---- Build K_mn ---- '''
        K_fu = sparse_model.create_diff_list_and_K(X_u_comb, X_comb, jitter=False)
        K_uf = K_fu.T


        Sigma = np.linalg.inv( K_uu + ((K_uf @ K_fu) / sparse_model.wind_sensor_error) )
        self.Lambda = K_uu @ Sigma @ K_uu
        self.path_planning_inducing_points = X_u_comb
       #print("current inducing points", sparse_model.inducing_points)
       #print("TEST")
        print("ind points", self.path_planning_inducing_points)



    def spline_fun(self,x, p0, p1, num_cont_points,num_sampling_points,t0,tf,sparse_model,inv_K_uu,z_comb,lambda_all,v0,initial_heading,agent):
        #    #print("x",x)
        # x = x.reshape(num_cont_points - 2, 2)
        # control_points = np.zeros((len(x) + 2, 2))
        #
        # control_points[0, :] = p0
        #
        # control_points[1:-1, :] = x
        #
        # control_points[-1, :] = p1
        ##print("x.shape",x.shape)
        x = x.reshape(num_cont_points - 3, 2)
        control_points = np.zeros((len(x) + 3, 2))

        # dx = p0[0] - previous_control_point[0]
        # dy = p0[1] - previous_control_point[1]
        #
        # new_cp = [p0[0] + dx, p0[1] + dy]

        k = 3 #order of the spline (make this a variable)
        t = np.linspace(t0, tf, num_cont_points - 2, endpoint=True)

        t = np.append([t0, t0, t0], t)
        t = np.append(t, [tf, tf, tf])

        new_cp = np.zeros(p0.shape)

        new_cp[0] = np.cos(initial_heading) * v0 * t[k + 1] / k + p0[0]
        new_cp[1] = np.sin(initial_heading) * v0 * t[k + 1] / k + p0[1]

        control_points[0, :] = p0
        control_points[1, :] = new_cp

        control_points[2:-1, :] = x

        control_points[-1, :] = p1

        spl = self.spline_seg(control_points,t0,tf)
        integral, dist,uncertianties, ksu_all, norm_p_dot_all_int,p_dot_obj_all = self.integrate_uncertainty(spl,num_sampling_points,sparse_model,inv_K_uu,z_comb,lambda_all,agent)

        return integral, dist, spl,uncertianties, ksu_all, norm_p_dot_all_int,p_dot_obj_all

    def compute_inv_K_uu(self, agent,sparse_model,path_planning_other_Z,path_planning_other_Lambda):
        Z_dict = copy.deepcopy(agent.other_Z)

        for key in Z_dict:
            if key in self.other_agent_ind_points:
                Z_dict[key] = copy.deepcopy(self.other_agent_ind_points[key])

        for key in agent.other_Lambda:
            # print("key",key)
            # print()
            if not key in path_planning_other_Z:
                path_planning_other_Lambda[key] = copy.deepcopy(agent.other_Lambda[key])
                path_planning_other_Z[key] = copy.deepcopy(agent.other_Z[key])

        Lambda_dict = copy.deepcopy(path_planning_other_Lambda)
        Z_dict = copy.deepcopy(path_planning_other_Z)
        ##print("path planning lambda",Lambda_dict)
        ##print("real lambda", agent.other_Lambda)

        keys = list(Z_dict.keys())
        Z_comb = sparse_model.combine_dicts_with_self(Z_dict, sparse_model.inducing_points, keys)

        if sparse_model.Lambda.shape[0] != sparse_model.inducing_points.shape[0]:
            K_uu = sparse_model.create_diff_list_and_K(sparse_model.inducing_points, sparse_model.inducing_points)
            K_fu = sparse_model.create_diff_list_and_K(sparse_model.inducing_points, sparse_model.X, jitter=False)
            K_uf = K_fu.T
            Sigma = np.linalg.inv(K_uu + ((K_uf @ K_fu) / sparse_model.wind_sensor_error))
            sparse_model.Lambda = K_uu @ Sigma @ K_uu

        lambda_temp = scipy.linalg.block_diag(sparse_model.Lambda)
        for key in keys:
            lambda_temp = scipy.linalg.block_diag(lambda_temp,Lambda_dict[key])

        K_uu = sparse_model.create_diff_list_and_K(Z_comb, Z_comb)
        inv_K_uu = np.linalg.inv(K_uu)
        # print("lambda_temp",lambda_temp)
        return inv_K_uu, Z_comb, lambda_temp


    def compute_other_agent_splines(self,num_sampeles):

        for key in self.other_agent_splines:
            tf = self.other_agent_splines[key].t[-1]
            t = np.linspace(0,tf,num_sampeles)
            self.other_agent_paths[key] = self.other_agent_splines[key](t)


    def jac_objectiv_control_points(self, lambda_all, inv_Kuu,sparse_model, spl,inducing_points_all,t,agent,x,num_points):
        '''
        lambda_all: diagonal stacked lambdas from all agents
        inv_kuu: precomputed inverse of kernal matrix of all agents inducing points
        spl: the planned spline path
        inducing_points_all: All of the inducing points from all the agents
        t: a vector of times were the spline was sampled at
        '''

        dt = self.sampling_frequency

        t0 = spl.t[0]
        tf = spl.t[-1]

        # num_points = int(tf/dt)
        # print(num_points)
        t = np.linspace(t0, tf, num_points, endpoint=True)

        control_points = spl.c

        num_x_control_points = len(control_points)-3

        dobj_dc = np.zeros((1,2*num_x_control_points))

        ddist_dc = np.zeros((1,2*num_x_control_points))

        spl_d = spl.derivative(1)

        dt = t[1] - t[0]

        for i in range(len(t) - 1):
            t_temp = (t[i] + t[i+1])/2
            count = 0
            # print(spl(t[i]))
            # print(inducing_points_all)

            p_dot = spl_d(t_temp)
            norm_p_dot = np.linalg.norm(p_dot)
            # print("i",i)
            # print("t[i]",t[i])
            # print("p_dot",p_dot)
            # print("norm_p_dot",norm_p_dot*dt)
            X = np.array([[spl(t_temp)[0], spl(t_temp)[1]]])
            K_su = sparse_model.create_diff_list_and_K(inducing_points_all, X, jitter=False)

            U_pi = self.get_uncertainty(X, sparse_model, inv_Kuu, inducing_points_all, lambda_all,
                                        agent)  # K_su @ lambda_all @ K_su.T + self.p['sigma_f'] - K_su @ inv_Kuu @ K_su.T

            dcjdK_su = np.zeros((len(inducing_points_all), 2 * num_x_control_points))
            d_norm_p_dot_dc = np.zeros((1,2*num_x_control_points))
            for j in range(2*num_x_control_points):
                tmp_control_points = np.zeros(control_points.shape)

                # tmp_control_points[j+1, :] = np.array([1, 1])
                if j % 2 == 0:
                    tmp_control_points[count + 2, :] = np.array([1, 0])
                else:
                    tmp_control_points[count + 2, :] = np.array([0, 1])
                    count += 1
                # print("j",j)
                # print("tmp_control_points",tmp_control_points)
                phi = self.spline_seg(tmp_control_points,spl.t[0],spl.t[-1])(t_temp)
                phi_dot = self.spline_seg(tmp_control_points, spl.t[0], spl.t[-1]).derivative(1)(t_temp)




                d_norm_p_dot_dc[0,j] = (p_dot @ phi_dot.T) / np.linalg.norm(p_dot)
                # print("U_pi",U_pi)
                # print(self.get_uncertainty(np.array([spl(t[i])]),sparse_model,inv_Kuu,inducing_points_all,lambda_all,agent))



                for k in range(len(inducing_points_all)):
                    dcjdK_su[k,j] = -self.p['sigma_f']*self.p['length_scale'] * np.exp(-self.p['length_scale'] * np.linalg.norm(spl(t_temp) - inducing_points_all[k])) * (phi[j%2] * (spl(t_temp)- inducing_points_all[k])[j%2]) / (np.linalg.norm(spl(t_temp) - inducing_points_all[k]))

            du_dc = (2 * K_su @ inv_Kuu @ lambda_all @ inv_Kuu  @ dcjdK_su - 2 * K_su @ inv_Kuu @ dcjdK_su)

            dobj_dc += (du_dc * norm_p_dot + U_pi * d_norm_p_dot_dc)[0] * dt
            ddist_dc += d_norm_p_dot_dc * dt

        return -dobj_dc, ddist_dc

    def get_u_jac(self,spl, t):
        control_points = spl.c
        num_x_control_points = len(control_points) - 3
        out_d1 = spl.derivative(1)(t)
        out_d2 = spl.derivative(2)(t)


        u_jac = np.zeros((len(out_d1), 2 * num_x_control_points))
        v_jac = np.zeros((len(out_d1), 2 * num_x_control_points))

        psi_jac = np.zeros((1,2 * num_x_control_points))

        pos_jac = np.zeros((len(out_d1)*2, 2 * num_x_control_points))

        for i in range(len(out_d1)):

            count = 0
            for j in range(2 * num_x_control_points):
                x1_dot = out_d1[i][0]
                x2_dot = out_d1[i][1]
                x1_ddot = out_d2[i][0]
                x2_ddot = out_d2[i][1]
                p_dot = np.array([x1_dot, x2_dot])
                p_ddot = np.array([x1_ddot, x2_ddot])
                f = np.cross(p_dot, p_ddot)
                g = np.linalg.norm(p_dot) ** 2

                tmp_control_points = np.zeros(control_points.shape)

                if j % 2 == 0:
                    tmp_control_points[count + 2, :] = np.array([1, 0])
                else:
                    tmp_control_points[count + 2, :] = np.array([0, 1])
                    count += 1

                phi = self.spline_seg(tmp_control_points,spl.t[0],spl.t[-1])(t[i])
                phi_dot = self.spline_seg(tmp_control_points, spl.t[0], spl.t[-1]).derivative(1)(t[i])
                phi_ddot = self.spline_seg(tmp_control_points, spl.t[0], spl.t[-1]).derivative(2)(t[i])

                g_prime = 2 * p_dot @ phi_dot.T
                f_prime = np.cross(phi_dot, p_ddot) + np.cross(p_dot, phi_ddot)
                d = (g * f_prime - f * g_prime) / (g ** 2)
                u_jac[i][j] = d

                v_jac[i][j] = (p_dot@phi_dot) / np.linalg.norm(p_dot)

                pos_jac[2*i][j] = phi[0]
                pos_jac[2 * i + 1][j] = phi[1]
                if i == len(out_d1) - 1:
                    psi_jac[0,j] = -(1/(1+(x2_dot/x1_dot)**2)) * ((x1_dot * phi_dot[1] - x2_dot*phi_dot[0])/ (x1_dot ** 2))

        return u_jac,v_jac,psi_jac,pos_jac

    def get_gradient_finite_differencing(self,f, x):
        fx = f(x)
        grad = np.zeros((len(fx), len(x)))
        for i in range(len(x)):
            # the next three lines creates a step vector where all elements are zeros except for the current step direction
            epsilon = np.zeros(len(x))
            h = 1e-5
            step = h * (1 + abs(x[i]))
            epsilon[i] = step

            # add the step to the x vector
            xi = x + epsilon
            # print("(f(xi) - fx) / step",(f(xi) - fx) / step)
            # print()
            grad[:, i] = (f(xi) - fx) / step
            # print("grad[:,i]",grad[:,i])

        return grad

        # For the derivative to be the same the second control point of the second spline
    # needs to the same distance from the first control point of the second spline
    # as the second to last control point of the first spline is from the last control
    # point of the first spline and on the same line
    def mini_func_w_in_sat_py_opt(self,p0, p1, num_cont_points, lb, ub, max_dist, u_lower_limit, u_upper_limit, v_lower_limit,
                                  v_upper_limit,t0,tf_initial,tf_upper,num_samples,next_wp,max_angle,sparse_model,v0, initial_heading,agent):
        """
        p0: starting waypoint
        p1: ending waypoint
        cp: second to last control point of previous spline
        num_cont_points: number of control points for spline
        lb: lower bound on where control points can be located
        ub: upper bound on where control points can be located
        max_dist: max distance for spline length

        """
        next_wp_angle = np.arctan2(next_wp[1] - p1[1], next_wp[0] - p1[0])


        inv_K_uu,z_comb,lambda_all = self.compute_inv_K_uu(agent,sparse_model,self.other_agent_ind_points,self.other_agent_lambda)

        count = 0
        phi_list = []
        # phi_i_j = np.zeros()
        phi_dot_list = []
        phi_ddot_list = []
        tf = max_dist / v_upper_limit
        print("tf",tf)
        for j in range(2 * (num_cont_points-3)):
            tmp_control_points = np.zeros((num_cont_points,2))

            # tmp_control_points[j+1, :] = np.array([1, 1])
            if j % 2 == 0:
                tmp_control_points[count + 2, :] = np.array([1, 0])
            else:
                tmp_control_points[count + 2, :] = np.array([0, 1])
                count += 1
            # print("j",j)
            # print("tmp_control_points",tmp_control_points)

            phi_list.append(self.spline_seg(tmp_control_points, 0, tf))
            phi_dot_list.append(self.spline_seg(tmp_control_points, 0, tf).derivative(1))
            phi_ddot_list.append(self.spline_seg(tmp_control_points,  0, tf).derivative(2))



        ##print("previous_control_point",previous_control_point)
        def objfunc(xdict):
            #        #print("TEST")
            nonlocal p0, p1, num_cont_points, num_samples,t0,next_wp_angle,sparse_model,inv_K_uu,v0,initial_heading,z_comb,lambda_all

            x = xdict["control points"]
            # tf = xdict["tf"][0]
            tf = max_dist/v_upper_limit
            integral, dist, spl,uncertainties,Ksu_all,norm_p_dot_all_int,p_dot_obj_all = self.spline_fun(x, p0, p1, num_cont_points,num_samples,t0,tf,sparse_model,inv_K_uu,z_comb,lambda_all,v0,initial_heading,agent)

            # print("spline",type(spl))

            funcs = {}


            t = np.linspace(t0, tf, num_samples, endpoint=True)
            # spl = self.spline_seg(control_points,t0,tf)

            out_d1 = spl.derivative(1)(t)
            out_d2 = spl.derivative(2)(t)
            x1_dot = out_d1[:,0]
            x2_dot = out_d1[:,1]
            x1_ddot = out_d2[:,0]
            x2_ddot = out_d2[:,1]
            f_num = (np.multiply(x1_dot, x2_ddot) - np.multiply(x2_dot, x1_ddot))
            g_den = (np.square(x1_dot) + np.square(x2_dot))
            u = f_num / g_den

            v = np.sqrt(np.square(x1_dot) + np.square(x2_dot))

            pos = spl(t)

            #        #print("v",v)

            f = -integral
            ##print("f",f)

            # first_angle = np.arctan2(x2_dot[0],x1_dot[0])

            #final angle of current segment
            final_angle = np.arctan2(x2_dot[-1],x1_dot[-1])

            #objects to pass to sens function
            funcs['spl'] = spl
            funcs['spl_d'] = out_d1
            funcs['t'] = t
            funcs['x1_dot'] = x1_dot
            funcs['x2_dot'] = x2_dot
            funcs['x1_ddot'] = x1_ddot
            funcs['x2_ddot'] = x2_ddot
            funcs['f_num'] = f_num
            funcs['g_den'] = g_den
            funcs['uncertainties'] = uncertainties
            funcs['Ksu_all'] = Ksu_all
            funcs['norm_p_dot_all_int'] = norm_p_dot_all_int
            funcs['p_dot_obj_all'] = p_dot_obj_all

            funcs["obj"] = f
            funcs["dist"] = dist
            funcs["u"] = u
            funcs['v'] = v
            funcs['final_angle'] = next_wp_angle - final_angle
            funcs["pos"] = pos.flatten()
            funcs['tf'] = tf

            fail = False

            return funcs, fail

        def sens(xdict, funcs):

            # nonlocal inducing_points_all,inv_K_uu
            nonlocal num_samples,t0
            #from objfun:
            t = funcs['t']
            spl = funcs['spl'].item(0)
            spl_d = funcs['spl_d'].item(0)
            x1_dot = funcs['x1_dot']
            x2_dot = funcs['x2_dot']
            x1_ddot = funcs['x1_ddot']
            x2_ddot = funcs['x2_ddot']
            f_num = funcs['f_num']
            g_den = funcs["g_den"]
            norm_p_dot_all = funcs['v']
            uncertainties = funcs['uncertainties']
            Ksu_all = funcs['Ksu_all']
            norm_p_dot_all_int = funcs['norm_p_dot_all_int']
            p_dot_obj_all = funcs['p_dot_obj_all']

            control_points = spl.c
            num_x_control_points = len(control_points) - 3
            # out_d1 = spl.derivative(1)(t)

            u_jac = np.zeros((len(x1_dot), 2 * num_x_control_points))
            v_jac = np.zeros((len(x1_dot), 2 * num_x_control_points))

            psi_jac = np.zeros((1, 2 * num_x_control_points))

            pos_jac = np.zeros((len(x1_dot) * 2, 2 * num_x_control_points))

            dobj_dc = np.zeros((1, 2 * num_x_control_points))

            ddist_dc = np.zeros((1, 2 * num_x_control_points))

            dt = t[1] - t[0]

            phi_list_t = np.zeros((2 * num_x_control_points, num_samples,2))
            phi_dot_list_t = np.zeros((2 * num_x_control_points, num_samples,2))
            phi_ddot_list_t = np.zeros((2 * num_x_control_points, num_samples,2))

            for j in range(2 * num_x_control_points):
                phi_list_t[j,:,:] = phi_list[j](t)
                phi_dot_list_t[j,:,:] = phi_dot_list[j](t)
                phi_ddot_list_t[j,:,:] = phi_ddot_list[j](t)

            for i in range(len(x1_dot)):
                if i < len(x1_dot) - 1:
                    t_temp = (t[i] + t[i + 1]) / 2
                    p_dot_obj = p_dot_obj_all[:,i]
                    norm_p_dot = norm_p_dot_all_int[i]
                    # X = np.array([[spl(t_temp)[0], spl(t_temp)[1]]])
                    K_su = Ksu_all[i]

                    U_pi = uncertainties[i] # K_su @ lambda_all @ K_su.T + self.p['sigma_f'] - K_su @ inv_Kuu @ K_su.T

                    dcjdK_su = np.zeros((len(z_comb), 2 * num_x_control_points))
                    d_norm_p_dot_dc = np.zeros((1, 2 * num_x_control_points))
                p_dot = np.array([x1_dot[i], x2_dot[i]])
                p_ddot = np.array([x1_ddot[i], x2_ddot[i]])
                f = f_num[i]
                g = g_den[i]
                for j in range(2 * num_x_control_points):
                    phi = phi_list_t[j][i]
                    phi_dot = phi_dot_list_t[j][i]
                    phi_ddot = phi_ddot_list_t[j][i]

                    g_prime = 2 * p_dot @ phi_dot.T
                    # f_prime = np.cross(phi_dot, p_ddot) + np.cross(p_dot, phi_ddot)
                    f_prime =
                    d = (g * f_prime - f * g_prime) / (g ** 2)
                    u_jac[i][j] = d

                    v_jac[i][j] = (p_dot @ phi_dot) / norm_p_dot_all[i]

                    pos_jac[2 * i][j] = phi[0]
                    pos_jac[2 * i + 1][j] = phi[1]

                    if i == len(x1_dot) - 1:
                        psi_jac[0, j] = -(1 / (1 + (x2_dot[i] / x1_dot[i]) ** 2)) * (
                                (x1_dot[i] * phi_dot[1] - x2_dot[i] * phi_dot[0]) / (x1_dot[i] ** 2))
                    if i < len(x1_dot) - 1:
                        phi = phi_list[j](t_temp)
                        phi_dot = phi_dot_list[j](t_temp)
                        d_norm_p_dot_dc[0, j] = (p_dot_obj @ phi_dot.T) / np.linalg.norm(p_dot_obj)
                        for k in range(len(z_comb)):
                            dcjdK_su[k, j] = -self.p['sigma_f'] * self.p['length_scale'] * np.exp(
                                -self.p['length_scale'] * np.linalg.norm(spl(t_temp) - z_comb[k])) * (
                                                     phi[j % 2] * (spl(t_temp) - z_comb[k])[j % 2]) / (
                                                 np.linalg.norm(spl(t_temp) - z_comb[k]))

                if i < len(x1_dot) - 1:
                    du_dc = (2 * K_su @ inv_K_uu @ lambda_all @ inv_K_uu @ dcjdK_su - 2 * K_su @ inv_K_uu @ dcjdK_su)
                    dobj_dc += (du_dc * norm_p_dot + U_pi * d_norm_p_dot_dc)[0] * dt
                    ddist_dc += d_norm_p_dot_dc * dt

            funcsSens = {}
            funcsSens["obj"] = {
                "control points": -dobj_dc
            }
            funcsSens["dist"] = {
                "control points": ddist_dc
            }
            funcsSens["u"] = {
                "control points": u_jac
            }
            funcsSens["v"] = {
                "control points": v_jac
            }
            funcsSens["final_angle"] = {
                "control points": psi_jac
            }
            funcsSens["pos"] = {
                "control points": pos_jac
            }
            return funcsSens

        #
        # x0 = np.zeros(2 * (num_cont_points - 2))
        #
        # dx = (p1[0] - p0[0]) / (num_cont_points - 1)
        # dy = (p1[1] - p0[1]) / (num_cont_points - 1)
        #
        # x_0 = np.linspace(p0[0] + dx, p1[0] - dx, (num_cont_points - 2))
        # y0 = np.linspace(p0[1] + dy, p1[1] - dy, (num_cont_points - 2))
        x0 = np.zeros(2 * (num_cont_points - 3))
        print("x0.shape",x0.shape)
        # dx = p0[0] - p1[0]
        # dy = p0[1] - p1[1]

        # new_cp = [p0[0] + dx, p0[1] + dy]


        dx = (p1[0] - p0[0]) / (num_cont_points - 1)
        dy = (p1[1] - p0[1]) / (num_cont_points - 1)


        x_0 = np.linspace(p0[0] + dx, p1[0] - dx, (num_cont_points - 3))
        y0 = np.linspace(p0[1] + dy, p1[1] - dy, (num_cont_points - 3))

        ind = 0
        for i in range(len(x_0)):
            x0[ind] = x_0[i]
            ind += 1
            x0[ind] = y0[i]
            ind += 1

       #print("x0", x0)



        # print("x0",x0)

        print("p0",p0)
        print("pf",p1)
        print("max_distance",max_dist)
        print("initial heading",initial_heading)
        print("x0",x0)
        optProb = Optimization("mini_func_w_fixed_control_and_in_sat", objfunc)

       #print(2 * (num_cont_points - 3))

        optProb.addVarGroup(name="control points", nVars=2 * (num_cont_points - 3), varType="c", value=x0, lower=lb,
                            upper=ub)
        # optProb.addVarGroup(name="tf", nVars=1, varType="c", value=tf_initial, lower=max_dist/5,upper=max_dist/v_lower_limit)

        # optProb.addVarGroup(name="tf", nVars=1, varType="c", value=tf_initial, lower=.5,
        #                     upper=100)

        optProb.addConGroup("dist", 1, lower=None, upper=max_dist, scale=1.0 / max_dist)
        optProb.addConGroup("u", num_samples, lower=u_lower_limit, upper=u_upper_limit, scale=1.0 / u_upper_limit)
        optProb.addConGroup("v", num_samples, lower=v_lower_limit, upper=v_upper_limit, scale=1.0 / v_upper_limit)
        optProb.addConGroup("pos", self.p['num_spatial_dims']*num_samples, lower=0, upper=50)

        optProb.addConGroup("final_angle", 1, lower=-max_angle, upper=max_angle)


        optProb.addObj("obj",scale = 3.0)#,scale = 1.0/1000.0)
        # optProb.addObj("tf")  # ,scale = 1.0/1000.0)
        # optProb.addObj("tf")


        opt = OPT("ipopt")
        opt.options['tol'] = 1e-8
        opt.options['print_level'] = 5
        opt.options['derivative_test'] = 'first-order'

        sol = opt(optProb, sens=sens)

        # print(sol)
        # x_star = sol.xStar['control points']
        # x_star8 = np.array([7.29623853, 31.95890744,  9.81462291, 31.50972953, 12.38691588, 30.62568727, 15.03740188, 30.77743358, 18.16982671, 33.01355094])

        ##print("error",np.linalg.norm(x_star-x_star8))

        x_2 = sol.xStar['control points'].reshape(num_cont_points - 3, 2)
        # tf = sol.xStar['tf'][0]
        tf = max_dist/v_upper_limit
        control_points = np.zeros((len(x_2) + 3, 2))
        control_points[0, :] = p0

        x = control_points[:, 0]
        l = len(x)
        k = 3  # order of the spline (make this a variable)
        t = np.linspace(t0, tf, l - 2, endpoint=True)

        t = np.append([t0, t0, t0], t)
        t = np.append(t, [tf, tf, tf])
        new_cp = v0 * t[k + 1] / k + p0

        new_cp = np.zeros(p0.shape)

        new_cp[0] = np.cos(initial_heading) * v0 * t[k + 1] / k + p0[0]
        new_cp[1] = np.sin(initial_heading) * v0 * t[k + 1] / k + p0[1]
       #print("new_cp", new_cp)
        control_points[1, :] = new_cp
        control_points[2:-1, :] = x_2

        control_points[-1, :] = p1
        # tf = sol.xStar["tf"][0]
        spl = self.spline_seg(control_points, t0, tf)

       #print()
       #print("new control points", spl.c)

        #FIXME reset path planning stuff
        # self.other_agent_lambda = {}
        # self.other_agent_ind_points = {}

        return spl

    def plot_u_and_v(self,spl,num_samples,u_lower_limit,u_upper_limit,v_lower_limit,v_upper_limit,title = ""):
        t0 = spl.t[0]
        tf = spl.t[-1]

        t = np.linspace(t0, tf, num_samples, endpoint=True)
        out_d1 = spl.derivative(1)
        out_d2 = spl.derivative(2)
        x1_dot = out_d1(t)[:, 0]
        x2_dot = out_d1(t)[:, 1]
        x1_ddot = out_d2(t)[:, 0]
        x2_ddot = out_d2(t)[:, 1]

        u = (np.multiply(x1_dot, x2_ddot) - np.multiply(x2_dot, x1_ddot)) / ((np.square(x1_dot) + np.square(x2_dot)))

        v = np.sqrt(np.square(x1_dot) + np.square(x2_dot))
        fig, axs = plt.subplots(2)
        plt.suptitle(title)
        axs[0].plot(t,v,c='b')
        axs[0].plot(t, v_lower_limit*np.ones(len(t)),c='r')
        axs[0].plot(t, v_upper_limit * np.ones(len(t)),c='r')
        axs[0].title.set_text("Velocity")
        axs[1].plot(t, u,c='b')
        axs[1].plot(t, u_lower_limit*np.ones(len(t)),c='r')
        axs[1].plot(t, u_upper_limit * np.ones(len(t)),c='r')
        axs[1].title.set_text("Turn Rate")
        plt.tight_layout()
        plt.show()


        return

###The next three functions are for the vehichle routing problem
def create_data_model(sampling_locations, num_vehicles, depot_indx, dist_mat_in=False, dist_matrix=None):
    data = {}
    if dist_mat_in:
        data['distance_matrix'] = dist_matrix

    else:
        data['distance_matrix'] = distance_matrix(sampling_locations, sampling_locations)
    #     data['distance_matrix'] = distance_matrix(sampling_locations.real, sampling_locations.imag)
    #     print("sampling_locations",sampling_locations)
    #     print("distance matrix",data['distance_matrix'])
    data['num_vehicles'] = num_vehicles
    data['depot'] = depot_indx
    return data

def get_routes(data, manager, routing, solution):
    routes = []
    for vehicle_id in range(data['num_vehicles']):
        tmp = []
        index = routing.Start(vehicle_id)
        while not routing.IsEnd(index):
            tmp.append(index)
            index = solution.Value(routing.NextVar(index))
        routes.append(tmp)
    return routes

def get_vehicle_routes(sampling_locations, num_vehicles, depot_index, dist_mat_in=False, dist_matrix=None):

    data = create_data_model(sampling_locations, num_vehicles, depot_index, dist_mat_in, dist_matrix)
    manager = pywrapcp.RoutingIndexManager(len(data['distance_matrix']), data['num_vehicles'], data['depot'])
    routing = pywrapcp.RoutingModel(manager)

    def distance_callback(from_index, to_index):
        """Returns the distance between the two nodes."""
        # Convert from routing variable Index to distance matrix NodeIndex.
        from_node = manager.IndexToNode(from_index)
        to_node = manager.IndexToNode(to_index)
        #         print(data['distance_matrix'][from_node][to_node])
        return data['distance_matrix'][from_node][to_node]

    transit_callback_index = routing.RegisterTransitCallback(distance_callback)
    routing.SetArcCostEvaluatorOfAllVehicles(transit_callback_index)

    dimension_name = 'Distance'
    routing.AddDimension(
        transit_callback_index,
        0,  # no slack
        3000,  # vehicle maximum travel distance
        True,  # start cumul to zero
        dimension_name)
    distance_dimension = routing.GetDimensionOrDie(dimension_name)
    distance_dimension.SetGlobalSpanCostCoefficient(100)

    # Setting first solution heuristic.
    search_parameters = pywrapcp.DefaultRoutingSearchParameters()
    search_parameters.first_solution_strategy = (
        routing_enums_pb2.FirstSolutionStrategy.PATH_CHEAPEST_ARC)

    # Solve the problem.
    solution = routing.SolveWithParameters(search_parameters)

    return get_routes(data, manager, routing, solution)


if __name__ == '__main__':
    waypoints = np.array([[5, 5], [45, 45], [45, 15],
                          [15, 45], [20, 40], [40, 10], [8, 40], [12, 2]])
    # locations = np.array([[10 + 10j], [85 + 85j], [85 + 15j],
    #                       [15 + 85j], [20 + 60j], [90 + 40j]], dtype=complex)
    #

    #
    routes = get_vehicle_routes(waypoints, 2, 0)
    print(routes)