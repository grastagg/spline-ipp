from cvxpy import upper_tri
import numpy as np
import matplotlib.pyplot as plt
from scipy import interpolate

from pyoptsparse import Optimization, OPT, IPOPT
import copy

from ortools.constraint_solver import routing_enums_pb2
from ortools.constraint_solver import pywrapcp
from scipy.spatial import distance_matrix

import scipy

import os

import numpy as np

from time import time

class Spline_Ipp_with_waypoints:
    def __init__(self,P,i,waypoints = None):
        #parameters of decentralized spgr
        self.p = P

        #index of path planner to know which agent it corresponds to
        self.agent_index = i

        if waypoints is None:
            self.pick_waypoints = True
        else:
            self.pick_waypoints = False
        self.waypoint = None        
        #number of control points for spline segments
        self.num_cont_points = self.p['num_control_points']

        #lower and upper bounds for position of control points
        self.lb = -10
        self.ub = self.p['boundary'] + 10

        #the distance contraint for the path will be the strait line path times this multiplies
        self.dist_mult = 1.3

        #uppder and lower turn rate limits
        self.u_lower_limit = -self.p['max_turn_rate']
        self.u_upper_limit = self.p['max_turn_rate']

        #upper and lower velocity limits
        self.v_lower_limit = self.p['min_velocity']
        self.v_upper_limit = self.p['max_velocity']



        #parameters of decentralized spgr
        self.p = P

        #Store the current planned path
        self.spline = None

        #time since last trajectory planned
        self.path_planner_t0 = 1000
        self.spline_tf = 1

        #keep a list of other agents planned paths
        self.other_agent_splines = {}
        self.other_agent_paths = {}

        #This is Lambda from DSGP including predicted future measurments and future inducing points
        self.Lambda = None

        #Create mean value for "future" measurments for path planning
        self.path_planning_m = None

        #Other agents lambdas for dsgpr calculations
        self.other_agent_lambda = {}

        # Other agents inducing points for dsgpr calculations
        self.other_agent_ind_points = {}

        #other agent inducing points mean value
        self.other_m = {}

        #future predicted inducing points given
        self.path_planning_inducing_points = None

        self.sampling_frequency = self.p['time_step_measurment']

        #number of discrete samples for integral and other calculations
        self.num_samples = self.p['num_samples_spline']

        #how far to look ahead
        self.look_ahead_time = self.p['look_ahead_time']

        #how much of the path to use
        self.replan_time = self.p['replan_time']

        #determines how much to favor covariance over mean value in path planning. 1 means only only covariance will be used and 0 means only mean value will be used
        self.alpha = self.p['alpha']


        self.threshold = 0

    def update_other_agent_path(self,agent_id,spline,other_lambda,other_inducing_points,other_m=None):
        """
        agent_id: id of agent whos path is to be saved
        spline: current planned path of that agent
        other_lambda: path planning lambda matrix of that agent
        other_inducing_points: path planning inducing points of that agent
        """
        self.other_agent_lambda[agent_id] = other_lambda
        self.other_agent_ind_points[agent_id] = other_inducing_points
        self.other_agent_splines[agent_id] = spline
        self.other_m[agent_id] = other_m


    def get_u(self):
        """
        This function returns the commanded velocity and turn rate to follow the spline path at the current time

        There are no inputs but variables used are
        self.path_planner_t0: Keeps track of the time since the trajectory was planned to know where the vehicle is on the spline
        self.spline: The planned trajectory
        """

        #find the first derivative of the spline for the differentailly flat model
        out_d1 = self.spline.derivative(1)(self.path_planner_t0)
        #find the second derivative of the spline
        out_d2 = self.spline.derivative(2)(self.path_planner_t0)

        #pick out the x and y components of the first and second derivative of the spine
        x1_dot = out_d1[0]
        x2_dot = out_d1[1]
        x1_ddot = out_d2[0]
        x2_ddot = out_d2[1]

        #calculate the turn rate to follow the spline
        u = (np.multiply(x1_dot, x2_ddot) - np.multiply(x2_dot, x1_ddot)) / (np.square(x1_dot) + np.square(x2_dot))
        #calculate the velocity to follow the spline
        v = np.sqrt(np.square(x1_dot) + np.square(x2_dot))

        #increment the current time by the simulation time
        self.path_planner_t0 += self.p['time_step_ode']

        return u,v

    def get_best_waypoint(self,sparse_model,agent):
        
        #this crazy line gets all the test points that are not close to the edge (need to fix this)
        X = self.p['want'][~np.any(self.p['want']>self.p['boundary'] -5 ,axis = 1)][~np.any(self.p['want'][~np.any(self.p['want']>self.p['boundary'] -5,axis = 1)]<5,axis = 1)]
        # print(X)
        num_points = int(np.sqrt(len(X)))
        # print(num_points)
        inv_K_uu,z_comb,lambda_all,m_all = self.compute_inv_K_uu(agent,sparse_model,self.other_agent_ind_points,self.other_agent_lambda,self.other_m)
        uncertainties,means,K_su = self.get_uncertainty(X,sparse_model,inv_K_uu,z_comb,lambda_all,m_all,agent)
        var = uncertainties.diagonal().reshape((num_points*num_points,1))
        means = means.reshape((num_points*num_points,1))
        amb = self.get_ambiguity(means,var,self.p['lse_beta'],self.p['lse_threshold'])
        reward = (self.alpha) * var - (1 - self.alpha) * np.square(means - self.threshold)
        index = np.argmax(reward)
        x_opt = X[index,0]
        y_opt = X[index,1]

        # print(reward)
        # print(var.shape)
        # print(means.shape)
        # print(amb)
        # print(np.argmax(amb))
        # print(x_opt,y_opt)
        # print(amb[index])
        # print()
        return [x_opt,y_opt]

        
    def get_current_trajectory(self,p0,pf,initial_heading,sparse_model,agent,bca_bool = False):
        '''
        Compute a new spline trajectory starting at the current position of the vehicle and ending at the current waypoint

        params
        p0: starting position for the trajectory (current position of the vehicle)
        initial heading: The current heading of the vehicle
        sparse_model: The decentralized sgpr model for the agent
        tf: ????
        agent: the agent class corresponding to this path planner
        bca_bool: whether or not to run the block coordinate accent for multiple agents
        '''


        #starting time of spline (we assume each segment starts at t=0
        t0 = 0


        #this resets the current time of the path to zero (assume all splines start at t=0)
        self.path_planner_t0 = 0

        #if this is the first spline segment
        if self.spline == None:
            #if there is no current planned path that means the vehicle is just starting
            v0 = self.v_lower_limit

        #if this is not the first spline path then there is a predfined initial velocity from the previous spline segment
        else:
            tf = self.spline.t[-1]
            v0 = np.linalg.norm(self.spline.derivative(1)(tf))

        #find the optimal spline path
        self.spline = self.mini_func_w_in_sat_py_opt(p0,pf, self.num_cont_points, self.lb, self.ub, self.u_lower_limit, self.u_upper_limit, self.v_lower_limit,
                                  self.v_upper_limit,t0,self.look_ahead_time,self.num_samples,sparse_model,v0,initial_heading,agent,bca_bool)


        self.spline_tf = self.spline.t[-1]

        #compute path planning lambda
        self.compute_path_planning_lamda(sparse_model)

        return self.spline

    def spline_seg(self,control_points,t0,tf):
        '''
        Wrapper function for scipy bspline class, this creates a clamped bpline with evenly spaced knot points (expect for first few and last few which are repeated)
         with control points and start and stop time specified by parameters
        params:
            control_points: control points of the spline
            t0: intial time of the spline (usually 0)
            tf: final time of the spline (this is changed by the optimizer
        returns:
            scipy bspline class
        '''

        #the number of control points
        l = len(control_points)

        #create evenly spaced knot points
        t = np.linspace(t0, tf, l - 2, endpoint=True)

        #add repeated knot points at begining and end
        t = np.append([t0, t0, t0], t)
        t = np.append(t, [tf, tf, tf])

        #create scipy bpline object
        spline = interpolate.BSpline(t, control_points, 3)

        return spline
    def get_ambiguity(self, mean, var, beta, threshold = 0):
        upper = threshold - mean - beta * var
        lower = mean  + beta * var - threshold
        return np.minimum(upper,lower)

    def integrate_uncertainty(self,spline,num_points,sparse_model,inv_K_uu,z_comb,lambda_all,m_all,agent):
        '''
        find the path integral of the uncertainty
        params:
            spline: scipy bspline class to integrate over (this comes from optimizer and is not the current planned path but a potential path to be evaluated)
            num_points: how many discrete points to approximate the integral over
            sparse_model: dsgpr model corresponding to agent
            inv_K_uu: precomputed inv Kuu to speed up dsgpr computations
            z_comb: combined dictionary of all inducing points for all agents
            lambda_all: combined dictionary of all inducing points for all agents
            agent: agent class for agent corresponding to this path planner
        returns:
            sum_u: approximate path integral of the uncertainty
            totol_dist: the approximate length of the spline
            uncertainties: list of dsgpr covariance evaluated at sampling points to speed up jacobian calculations for optimizer
            ksu_all: list of ksu matricies from dsgpr to speed up calculations for optimizer
            norm_p_dot_all_int: list of norm of velocity at sampling locations to speed up jacobian calculations
            p_dot_int_all: list of velocities to speed up jacobian calculations
        '''
        # dt = self.sampling_frequency

        #starting and ending times of the
        t0 = spline.t[0]
        tf = spline.t[-1]

        # num_points = int(tf/dt)

        #create list of times for the spline to be sampled at
        t = np.linspace(t0, tf, num_points, endpoint=True)

        #compute first derivative of the spline
        spl_d = spline.derivative(1)

        #variables to store values
        sum_u = 0
        total_dist = 0
        dt = t[1]-t[0]
        uncertainties = np.zeros(num_points-1)
        means = np.zeros(num_points - 1)
        ksu_all = []
        p_dot_int_all = np.zeros((2,num_points-1))
        norm_p_dot_all_int = np.zeros(num_points-1)
        # print(spline(t))

        #first x,y position of spline
        x_spline = spline(0)[0]
        y_spline = spline(0)[1]
        #loop through all control points
        for i in range(num_points - 1):


            #save time to evaluate uncertainty at
            t_temp = t[i]
            # print(t_temp)
            #next spline x,y locations
            next_x_spline = spline(t[i+1])[0]
            next_y_spline = spline(t[i+1])[1]

            #calculate p_dot
            p_dot_int_all[:,i] = spl_d(t_temp)
            p_dot = p_dot_int_all[:,i]



            #distance is approximatly ||p_dot|| * dt
            # dist = norm_p_dot_all_int[i]*dt
            dist = np.sqrt(np.square(x_spline - next_x_spline) + np.square(y_spline - next_y_spline))
            norm_p_dot_all_int[i] = dist


            #concatinate x and y locations of future sampling point to pass into GP
            X = np.array([[spline(t[i])[0], spline(t[i])[1]]])
            # print(X)

            #use GP to calculate variance at potential sampling locations
            uncertainties[i],means[i],K_su = self.get_uncertainty(X,sparse_model,inv_K_uu,z_comb,lambda_all,m_all,agent)
            
            # ambiguity = self.get_ambiguity(means[i], uncertainties[i], self.p['lse_beta'], self.p['lse_threshold'])

            #store Ksu matrix for jacobian calculations
            ksu_all.append(K_su)

            #sum (integrate) uncertainties using left rectangular approximation
            # sum_u +=  (self.alpha) * uncertainties[i] + (1 - self.alpha) * means[i]
            sum_u +=  (self.alpha) * uncertainties[i] - (1 - self.alpha) * np.square(means[i] - self.threshold)
            # sum_u += ambiguity

            #sum total distance
            total_dist += dist

            #save next spline x,y
            x_spline = next_x_spline
            y_spline = next_y_spline

        return sum_u, total_dist,uncertainties, ksu_all, norm_p_dot_all_int,p_dot_int_all,means


    def get_uncertainty(self,X,sparse_model,inv_K_uu,z_comb,lambda_all,m_all,agent,test_points = False):
        """
        wrapper function for DSGP prediction step

        params:
        X: location to compute variance at
        sparse_model: DSGP model to use to compute variance
        inv_K_uu: precomputed invserse Kuu matrix to speed up computations
        z_comb: list of all inducing points for DSGP
        lambda_all: list of all lambdas for DSGP
        agent: agent class
        test_points: whether or not to use input X locations or the grid of test points

        returns:
        cov: covariance matrix (or variance) of the model at X
        Ksu: Ksu matrix from DSGP for faster jacobians computations
        """

        if test_points:
            X = self.p['want']

        cov,mean,Ksu = sparse_model.prediction_no_update(inv_K_uu,X,agent,z_comb,lambda_all,m_all)
        return cov,mean,Ksu



    def plot_uncertainty(self,lb,ub,n_2,fig,ax):
        '''
        function to plot heatmap of uncertainty at test locations

        params:
        lb: lowerbound of grid to plot uncertainty
        ub: upperbound of grid to plot unceratinty
        n_2: square root of number of points to plot
        ax: matplotlib.pyplot axis class to use for plotting
        '''
        x = np.linspace(lb, ub, n_2)
        y = np.linspace(lb, ub, n_2)

        [X, Y] = np.meshgrid(x, y)

        uncertainty = np.zeros(X.shape)
        mean = np.zeros(X.shape)
        for i in range(len(x)):
            for j in range(len(y)):
                uncertainty[i][j],mean[i][j] = self.get_uncertainty(X[i][j], Y[i][j])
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
        '''
        This function predicts future sampling points, inducing points, and lambd for DSGP so other agents can see how one agents future path will effect the uncertainty

        params:
        sparse_model: current agents DSGP model

        '''

        #compute future points that agent will sample (this is just the planned path sampled at the sampling frequency of the agent)
        num_samples = int(self.spline.t[-1] / self.p['time_step_measurment'])

        #assume that there is half as many inducing points as sampling points
        num_inducing_points = int(num_samples/2)

        tf = self.spline.t[-1]

        #create sampling times for inducing points
        t = np.linspace(0,tf,num_inducing_points)
        #future inducing points
        fut_ind = self.spline(t)[1:]

        #create sampling times for future measurments
        t = np.linspace(0,tf,num_samples)

        #future measurments
        fut_meas_x = self.spline(t)[1:]
        fut_meas_y = np.zeros((num_samples-1,1))

        #combine current inducing points with future inducing points
        X_u_comb = np.concatenate([sparse_model.inducing_points,fut_ind])

        #combine future measurments with current measurments
        X_comb = np.concatenate([sparse_model.X,fut_meas_x])
        # print("sparse_model.y",sparse_model.y)
        # print("fut_meas_y",fut_meas_y)

        Y_comb = np.concatenate([sparse_model.y, fut_meas_y])
        # print(Y_comb)


        #Build K_uu for DSGP model
        K_uu = sparse_model.create_diff_list_and_K(X_u_comb, X_u_comb)

        #build k_fu for DSGP model
        K_fu = sparse_model.create_diff_list_and_K(X_u_comb, X_comb, jitter=False)
        K_uf = K_fu.T

        #calculate future lambda for DSGP model using predicted future measurments and inducing points
        Sigma = np.linalg.inv( K_uu + ((K_uf @ K_fu) / sparse_model.wind_sensor_error) )
        self.Lambda = K_uu @ Sigma @ K_uu
        self.path_planning_inducing_points = X_u_comb

        self.path_planning_m = (K_uu @ Sigma @ K_uf @ Y_comb) / sparse_model.wind_sensor_error

        # print(self.path_planning_m)



    def spline_fun(self,x, p0,pf, num_cont_points,num_sampling_points,t0,tf,sparse_model,inv_K_uu,z_comb,lambda_all,m_all,v0,initial_heading,agent):
        '''
        params:
        x: x-variable from optimizer containing locations of control points for spline
        p0: starting position of spline
        p1: ending position of spline
        num_cont_points: number of control points for spline
        num_sampling_points: number of points to discretly sample spline for objective and contrasints
        t0: starting time of spline (usually 0)
        tf: final time of spine (chosen by optimizer)
        sparse_model: DSGP model
        inv_K_uu: precomputed inverse of Kuu matrix for faster DSGP computation
        z_comb: combined dictionary of inducing points from all agents for DSGP computation
        lambda_all: combined dictionary of lambda matricies from all agents for DSGP computation
        v0: initial velocity of vehicle
        initial_heading: current direction of the vehicle
        agent: agent class

        '''

        #reshape x inducing points to format for spline. There are 3 control points that are not chosen by optimizer and there is an x and y position for each control point
        x = x.reshape(num_cont_points - 3, 2)

        #create variable to store control points for spline
        control_points = np.zeros((num_cont_points, 2))

        # order of the spline
        k = 3

        #create knot points for the spline
        t = np.linspace(t0, tf, num_cont_points - 2, endpoint=True)
        t = np.append([t0, t0, t0], t)
        t = np.append(t, [tf, tf, tf])

        #compute second control point for spline so the new path has the same velocity as the current velocity
        new_cp = np.zeros(p0.shape)
        new_cp[0] = np.cos(initial_heading) * v0 * t[k + 1] / k + p0[0]
        new_cp[1] = np.sin(initial_heading) * v0 * t[k + 1] / k + p0[1]

        #the first control point is the current location of the vehicle
        control_points[0, :] = p0
        #the second control point is determined by the initial velocity of the vehicle
        control_points[1, :] = new_cp

        #the middle control points are chosen by the optimizer
        control_points[2:-1, :] = x
        control_points[-1,:] = pf


        #create a spline using the spline wrapper function
        spl = self.spline_seg(control_points,t0,tf)

        #compute integral and distance using integrate_uncertainty function
        integral, dist,uncertianties, ksu_all, norm_p_dot_all_int,p_dot_obj_all,means = self.integrate_uncertainty(spl,num_sampling_points,sparse_model,inv_K_uu,z_comb,lambda_all,m_all,agent)

        return integral, dist, spl,uncertianties, ksu_all, norm_p_dot_all_int,p_dot_obj_all,means

    def compute_inv_K_uu(self, agent,sparse_model,path_planning_other_Z,path_planning_other_Lambda,path_planning_other_m):
        '''
        This function computes the inv_kuu matrix so it does not have to be recomputed at each iteration of the optimization
        '''
        print("path_planning_other_m",path_planning_other_m)
        Z_dict = copy.deepcopy(agent.other_Z)
        m_dict = copy.deepcopy(agent.other_m)

        for key in Z_dict:
            if key in self.other_agent_ind_points:
                Z_dict[key] = copy.deepcopy(self.other_agent_ind_points[key])

        for key in agent.other_Lambda:
            # ##print"key",key)
            # ##print)
            if not key in path_planning_other_Z:
                path_planning_other_Lambda[key] = copy.deepcopy(agent.other_Lambda[key])
                path_planning_other_Z[key] = copy.deepcopy(agent.other_Z[key])
                path_planning_other_m[key] = copy.deepcopy(agent.other_m[key])

        Lambda_dict = copy.deepcopy(path_planning_other_Lambda)
        Z_dict = copy.deepcopy(path_planning_other_Z)
        m_dict = copy.deepcopy(path_planning_other_m)

        keys = list(Z_dict.keys())
        Z_comb = sparse_model.combine_dicts_with_self(Z_dict, sparse_model.inducing_points, keys)

        if sparse_model.Lambda.shape[0] != sparse_model.inducing_points.shape[0]:
            K_uu = sparse_model.create_diff_list_and_K(sparse_model.inducing_points, sparse_model.inducing_points)
            K_fu = sparse_model.create_diff_list_and_K(sparse_model.inducing_points, sparse_model.X, jitter=False)
            K_uf = K_fu.T
            Sigma = np.linalg.inv(K_uu + ((K_uf @ K_fu) / sparse_model.wind_sensor_error))
            sparse_model.Lambda = K_uu @ Sigma @ K_uu
            sparse_model.all_m = (K_uu @ Sigma @ K_uf @ sparse_model.y) / sparse_model.wind_sensor_error
        m_comb = sparse_model.combine_dicts_with_self(m_dict, sparse_model.all_m, keys)
        lambda_temp = scipy.linalg.block_diag(sparse_model.Lambda)
        for key in keys:
            lambda_temp = scipy.linalg.block_diag(lambda_temp,Lambda_dict[key])

        K_uu = sparse_model.create_diff_list_and_K(Z_comb, Z_comb)
        inv_K_uu = np.linalg.inv(K_uu)
        if inv_K_uu.shape[0] != m_comb.shape[0]:
            print("inv_K_uu.shape[0]",inv_K_uu.shape[0])
            print("m_all.shape[0]",m_comb.shape[0])
            print("TEST")
        return inv_K_uu, Z_comb, lambda_temp,m_comb


    def compute_other_agent_splines(self,num_sampeles):

        for key in self.other_agent_splines:
            tf = self.other_agent_splines[key].t[-1]
            t = np.linspace(0,tf,num_sampeles)
            self.other_agent_paths[key] = self.other_agent_splines[key](t)



    def mini_func_w_in_sat_py_opt(self,p0,pf, num_cont_points, lb, ub, u_lower_limit, u_upper_limit, v_lower_limit,
                                  v_upper_limit,t0,look_ahead_time,num_samples,sparse_model,v0, initial_heading,agent,bca_bool = True):
        """
        p0: starting waypoint
        p1: ending waypoint
        cp: second to last control point of previous spline
        num_cont_points: number of control points for spline
        lb: lower bound on where control points can be located
        ub: upper bound on where control points can be located
        max_dist: max distance for spline length
        u_lower_limit: lower turn rate limit
        u_upper_limit: upper turn rate limit
        v_lower_limit: lower velocity limit
        v_upper_limit: upper velocity limit
        t0: starting time for spline
        tf_upper: upper limit for final time of spline
        num_samples: number of discrte points to sample objective and contraints at
        next_wp: The nbext waypoint for the vehicle to travel to for preturn constraint
        max_angle: maximum angle between final heading and next waypoint
        sparse_model: DSGP model
        v0: initial velocity of vehicle
        initial_heading: initial heading of vehicle
        agent: agent class
        bca_bool: whether or not block coordinate ascent is running for multiple agents
        """
        #
        # print(agent)
        # print(bca_bool)
        # print(v0)

        inv_K_uu,z_comb,lambda_all,m_all = self.compute_inv_K_uu(agent,sparse_model,self.other_agent_ind_points,self.other_agent_lambda,self.other_m)


        count = 0
        max_dist = self.dist_mult * np.linalg.norm(p0-pf)
        print(max_dist)
        tf = max_dist / v_lower_limit
  
        ##print"tf",tf)

        phi_list_t = np.zeros((2 * (num_cont_points-3), num_samples, 2))
        phi_dot_list_t = np.zeros((2 * (num_cont_points-3), num_samples, 2))
        phi_ddot_list_t = np.zeros((2 * (num_cont_points-3), num_samples, 2))

        t = np.linspace(0, tf, num_samples, endpoint=True)




        for j in range(2 * (num_cont_points-3)):
            tmp_control_points = np.zeros((num_cont_points,2))

            # tmp_control_points[j+1, :] = np.array([1, 1])
            if j % 2 == 0:
                tmp_control_points[count + 2, :] = np.array([1, 0])
            else:
                tmp_control_points[count + 2, :] = np.array([0, 1])
                count += 1
            # ##print"j",j)
            # ##print"tmp_control_points",tmp_control_points)

            phi = self.spline_seg(tmp_control_points, 0, tf)
            phi_dot = self.spline_seg(tmp_control_points, 0, tf).derivative(1)
            phi_ddot = self.spline_seg(tmp_control_points,  0, tf).derivative(2)

            phi_list_t[j, :, :] = phi(t)
            phi_dot_list_t[j, :, :] = phi_dot(t)
            phi_ddot_list_t[j, :, :] = phi_ddot(t)



        def objfunc(xdict):

            x = xdict["control points"]
            # tf = xdict["tf"][0]
             
            integral, dist, spl,uncertainties,Ksu_all,norm_p_dot_all_int,p_dot_obj_all,means = self.spline_fun(x, p0,pf, num_cont_points,num_samples,t0,tf,sparse_model,inv_K_uu,z_comb,lambda_all,m_all,v0,initial_heading,agent)

            # ##print"spline",type(spl))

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

            #        ###print"v",v)

            f = -integral
            ####print"f",f)

            # first_angle = np.arctan2(x2_dot[0],x1_dot[0])

            #final angle of current segment
            final_angle = np.arctan2(x2_dot[-1],x1_dot[-1])

            #objects to pass to sens function
            funcs['spl'] = spl(t)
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
            funcs["pos"] = pos.flatten()
            funcs['tf'] = tf

            funcs['means'] = means

            fail = False

            return funcs, fail

        def sens(xdict, funcs):
            start = time()
            # nonlocal inducing_points_all,inv_K_uu
            nonlocal num_samples,t0,num_cont_points
            #from objfun:
            t = funcs['t']
            spl = funcs['spl']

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
            means = funcs['means']

            num_x_control_points = num_cont_points - 3


            u_jac = np.zeros((len(x1_dot), 2 * num_x_control_points))
            v_jac = np.zeros((len(x1_dot), 2 * num_x_control_points))

            psi_jac = np.zeros((1, 2 * num_x_control_points))

            pos_jac = np.zeros((len(x1_dot) * 2, 2 * num_x_control_points))

            dobj_dc = np.zeros((1, 2 * num_x_control_points))

            ddist_dc = np.zeros((1, 2 * num_x_control_points))

            dt = t[1] - t[0]

            for i in range(num_samples):
                if i < num_samples - 1:
                    K_su = Ksu_all[i]
                    dcjdK_su = np.zeros((len(z_comb), 2 * num_x_control_points))
                    d_norm_p_dot_dc = np.zeros((1, 2 * num_x_control_points))
                p = np.array([spl[i,0], spl[i,1]])
                p_dot = np.array([x1_dot[i], x2_dot[i]])
                p_ddot = np.array([x1_ddot[i], x2_ddot[i]])
                f = f_num[i]
                g = g_den[i]
                for j in range(2 * num_x_control_points):
                    phi = phi_list_t[j][i]
                    phi_dot = phi_dot_list_t[j][i]
                    phi_ddot = phi_ddot_list_t[j][i]

                    g_prime = 2 * p_dot @ phi_dot.T
                    f_prime = phi_dot[0] * p_ddot[1] - phi_dot[1] * p_ddot[0] + p_dot[0] * phi_ddot[1] - p_dot[1] * phi_ddot[0]
                    d = (g * f_prime - f * g_prime) / (g ** 2)
                    u_jac[i][j] = d

                    v_jac[i][j] = (p_dot @ phi_dot) / norm_p_dot_all[i]

                    pos_jac[2 * i][j] = phi[0]
                    pos_jac[2 * i + 1][j] = phi[1]
                    if i == num_samples - 1:
                        psi_jac[0, j] = -(1 / (1 + (x2_dot[i] / x1_dot[i]) ** 2)) * ((x1_dot[i] * phi_dot[1] - x2_dot[i] * phi_dot[0]) / (x1_dot[i] ** 2))

                    if i < num_samples - 1:
                        # print([-self.p['length_scale'] * K_su[0][k] * (phi @ (spl[i] - ind)) / (np.linalg.norm(spl[i] - ind)) for k,ind in enumerate(z_comb)])
                        d_norm_p_dot_dc[0, j] = ((p - np.array([spl[i+1,0], spl[i+1,1]]))  @ (phi - phi_list_t[j][i+1]).T) / norm_p_dot_all_int[i]

                        # start = time()
                        dcjdK_su[:, j] = [self.p['length_scale'] * K_su[0][k] * (phi @ (spl[i] - ind)) / (
                                    np.log(np.maximum(0.0,K_su[0][k]/self.p['sigma_f']))/self.p['length_scale'] + 1e-15) for k, ind in enumerate(z_comb)]
                        # end = time()
                        # print("new time:", end - start)
                        # print("-K_su[0][k]/self.p['sigma_f'])",-K_su[0][0]/self.p['sigma_f'])
                        #
                        # print("TEST")
                        # print("faster:",dcjdK_su[:, j])
                        # start = time()
                        # dcjdK_su[:, j] = [-self.p['length_scale'] * K_su[0][k] * (phi @ (spl[i] - ind)) / (np.linalg.norm(spl[i] - ind)+1e-15) for k,ind in enumerate(z_comb)]
                        # end = time()
                        # print("old time:", end - start)
                        # print()
                        # print("slower",dcjdK_su[:, j])
                        # print()

                if i < num_samples - 1:
                    du_dc = (2 * K_su @ inv_K_uu @ lambda_all @ inv_K_uu @ dcjdK_su - 2 * K_su @ inv_K_uu @ dcjdK_su)
                    dm_dc = dcjdK_su.T @ inv_K_uu @ m_all
                    dobj_dc += (self.alpha) * du_dc - 2 * (1-self.alpha) * (means[i] - self.threshold) * dm_dc.T
                    ddist_dc += d_norm_p_dot_dc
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


        if not bca_bool:
            p1_x = v_lower_limit * np.cos(initial_heading) * look_ahead_time + p0[0]
            p1_y = v_lower_limit * np.sin(initial_heading) * look_ahead_time + p0[0]
            p1 = np.array([p1_x,p1_y])
            x0 = np.zeros(2 * (num_cont_points - 3))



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
        else:
            x0 = self.spline.c[2:-1, :].flatten()
        #
        # def get_gradient_finite_diff(f, x, h):
        #     # calculate gradient using finite differencing
        #     print(x)
        #     tmp = f(x)
        #     grad = np.zeros((len(tmp),len(x)))
        #     x = np.array(x)
        #     fun_count = 0
        #     for i in range(len(x)):
        #         epsilon = np.zeros(len(x))
        #         epsilon[i] = h
        #         xi = x + epsilon
        #         grad[:,i] = (f(xi) - f(x)) / h
        #         fun_count += 2
        #     return grad
        #
        # def temp(x):
        #     xdict = {}
        #     xdict["control points"] = x
        #     funcs, fail = objfunc(xdict)
        #     return np.array([funcs['obj']])

        # xdict = {}
        # xdict["control points"] = x0
        # funcs,fail = objfunc(xdict)
        # print(get_gradient_finite_diff(temp,x0,1e-6))
        # sens(xdict,funcs)

        optProb = Optimization("mini_func_w_fixed_control_and_in_sat", objfunc)
        optProb.addVarGroup(name="control points", nVars=2 * (num_cont_points - 3), varType="c", value=x0, lower=lb,
                            upper=ub)
        # optProb.addVarGroup(name="tf", nVars=1, varType="c", value=tf_initial, lower=max_dist/5,upper=max_dist/v_lower_limit)

        # optProb.addVarGroup(name="tf", nVars=1, varType="c", value=tf_initial, lower=.5,
        #                     upper=100)

        optProb.addConGroup("dist", 1, lower=None, upper=max_dist, scale=1.0 / max_dist)
        optProb.addConGroup("u", num_samples, lower=u_lower_limit, upper=u_upper_limit, scale=1.0 / u_upper_limit)
        optProb.addConGroup("v", num_samples, lower=v_lower_limit, upper=v_upper_limit, scale=1.0 / v_upper_limit)
        optProb.addConGroup("pos", self.p['num_spatial_dims']*num_samples, lower=0-5, upper=self.p["boundary"]+5)

        # optProb.addConGroup("final_angle", 1, lower=-max_angle, upper=max_angle)


        optProb.addObj("obj",scale = 3.0)#,scale = 1.0/1000.0)
        # optProb.addObj("tf")  # ,scale = 1.0/1000.0)
        # optProb.addObj("tf")


        opt = OPT("ipopt")
 
        # opt = OPT("ALPSO")
        opt.options['tol'] = 1e-8
        opt.options['print_level'] = 5
        opt.options['max_iter'] = 200

        # opt.options['maxGen'] = 50
        opt.options['derivative_test'] = 'first-order'

        # opt.options['maxOuterIter'] = 100
        # opt.options['printOuterIters'] = 0
        # opt.options['stopCriteria'] = 0

        sol = opt(optProb, sens=sens)
        print(sol)

        x_2 = sol.xStar['control points'].reshape(num_cont_points - 3, 2)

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
       ###print"new_cp", new_cp)
        control_points[1, :] = new_cp
        control_points[2:-1, :] = x_2
        control_points[-1:,:] = pf
        # tf = sol.xStar["tf"][0]
        spl = self.spline_seg(control_points, t0, tf)

       ###print)
       ###print"new control points", spl.c)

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
    #     ##print"sampling_locations",sampling_locations)
    #     ##print"distance matrix",data['distance_matrix'])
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
        #         ##printdata['distance_matrix'][from_node][to_node])
        return data['distance_matrix'][from_node][to_node]

    transit_callback_index = routing.RegisterTransitCallback(distance_callback)
    routing.SetArcCostEvaluatorOfAllVehicles(transit_callback_index)

    dimension_name = 'Distance'
    routing.AddDimension(
        transit_callback_index,
        0,  # no slack
        3000000,  # vehicle maximum travel distance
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
    # print(routing.Start(0))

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