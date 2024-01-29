# from time import time
import os
import time
import numpy as np
import matplotlib.pyplot as plt
from scipy import interpolate
from scipy.integrate import odeint

# from autograd import grad


from pyoptsparse import Optimization, OPT, IPOPT
import copy
# import rospy
# from spline_ipp.msg import SPL
from ortools.constraint_solver import routing_enums_pb2
from ortools.constraint_solver import pywrapcp
from scipy.spatial import distance_matrix

import scipy

import os

import numpy as np

class Spline_Ipp_no_waypoints:
    def __init__(self,P,i):
        #parameters of decentralized spgr
        self.p = P

        #index of path planner to know which agent it corresponds to
        self.agent_index = i

        #number of control points for spline segments
        self.num_cont_points = self.p['num_control_points']

        #lower and upper bounds for position of control points
        boundary_buffer = 10
        self.lb = -boundary_buffer
        self.ub = self.p['boundary'] + boundary_buffer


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

        self.sampling_frequency = self.p['time_step_measurement']

        #number of discrete samples for integral and other calculations
        self.num_samples = self.p['num_samples_spline']

        #how far to look ahead
        self.look_ahead_time = self.p['look_ahead_time']

        #how much of the path to use
        self.replan_time = self.p['replan_time']

        #determines how much to favor covariance over mean value in path planning. 1 means only only covariance will be used and 0 means only mean value will be used
        self.alpha = self.p['alpha']

        self.threshold = 0

        self.spline_start_time = time.time()

        self.max_turn_control_points_right = self.compute_curved_spline_right()
        self.max_turn_control_points_left = self.compute_curved_spline_left()
        # print("max turn right", self.max_turn_control_points_right)
        # print("max turn left", self.max_turn_control_points_left)
        
        self.spline_counter = 0

        self.opt_timing_history = []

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


    def get_u(self,agent, time_since_last_update = 0):
        """
        This function returns the commanded velocity and turn rate to follow the spline path at the current time

        There are no inputs but variables used are
        self.path_planner_t0: Keeps track of the time since the trajectory was planned to know where the vehicle is on the spline
        self.spline: The planned trajectory
        """
        # if np.any(agent.current_position < 0):
        #     K = 100
        #     theta_d = np.arctan2(self.p['boundary']/2 - agent.current_position[1] ,self.p['boundary']/2 - agent.current_position[0] )
        #     u = K * (theta_d - agent.current_heading)
        #     v = self.p['nominal_speed']
        # elif np.any(agent.current_position > self.p['boundary']):
        #     K = 10
        #     # theta_d = np.arctan2(agent.current_position[1] - self.p['boundary'] ,agent.current_position[0] - self.p['boundary'] )
        #     theta_d = np.arctan2(self.p['boundary']/2 - agent.current_position[1] ,self.p['boundary']/2 - agent.current_position[0] )
        #     u = K * (theta_d - agent.current_heading)
        #     v = self.p['nominal_speed']

        # else:
        if True:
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
    
    def get_current_trajectory(self,p0,initial_heading,sparse_model,agent,bca_bool = False):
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
            # print("TEST1 v0",v0)

        #if this is not the first spline path then there is a predfined initial velocity from the previous spline segment
        else:
            tf = self.spline.t[-1]
            # v0 = np.linalg.norm(self.spline.derivative(1)(tf))
            v0 = self.v_lower_limit

        #find the optimal spline path
        self.spline = self.mini_func_w_in_sat_py_opt(p0, self.num_cont_points, self.lb, self.ub, self.u_lower_limit, self.u_upper_limit, self.v_lower_limit,
                                  self.v_upper_limit,t0,self.look_ahead_time,self.num_samples,sparse_model,v0,initial_heading,agent,bca_bool)


        self.spline_tf = self.spline.t[-1]

        #compute path planning lambda
        self.compute_path_planning_lamda(sparse_model)

        self.spline_start_time = time.time()
        # print(self.spline.c)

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



    def plot_uncertainty(self,lb,ub,n_2,fig,ax,sparse_model,inv_K_uu,z_comb,lambda_all,m_all,agent):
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
        cost = np.zeros(X.shape)
        for i in range(len(x)):
            for j in range(len(y)):
                uncertainty[i][j],mean[i][j],_ =  self.get_uncertainty(np.array([X[i][j],Y[i][j]]).reshape((1,2)),sparse_model,inv_K_uu,z_comb,lambda_all,m_all,agent)
                cost[i][j] =  -1 * ((self.alpha) * uncertainty[i][j] - (1 - self.alpha) * np.square(mean[i][j] - self.threshold))
        ax.set_aspect('equal', adjustable='box')
        c = plt.pcolor(X, Y, cost,cmap='plasma')
        plt.colorbar(c)


    def plot_spline(self,fig,ax,spl,num_points,spline_color,control_color):
        t0 = spl.t[0]
        tf = spl.t[-1]
        t = np.linspace(t0, tf, num_points, endpoint=True)
        x = spl(t)[:,0]
        y = spl(t)[:,1]
        ax.plot(x,y,c = spline_color)
        # plt.scatter(x,y,c = spline_color)
        control_points = spl.c
        # ax.plot(control_points[:, 0], control_points[:, 1], 'k--', label='Control polygon', marker='o',
        #          markerfacecolor=control_color)
        plt.show()

    def  compute_path_planning_lamda(self,sparse_model):
        '''
        This function predicts future sampling points, inducing points, and lambd for DSGP so other agents can see how one agents future path will effect the uncertainty

        params:
        sparse_model: current agents DSGP model

        '''

        #compute future points that agent will sample (this is just the planned path sampled at the sampling frequency of the agent)
        num_samples = int(self.spline.t[-1] / self.p['time_step_measurement'])

        #assume that there is half as many inducing points as sampling points
        num_inducing_points = int(num_samples/3)

        tf = self.spline.t[-1]

        #create sampling times for inducing points
        t = np.linspace(0,tf,num_inducing_points)
        #future inducing points
        fut_ind = self.spline(t)[1:]

        #create sampling times for future measurments
        t = np.linspace(0,tf,num_samples)

        #future measurments
        fut_meas_x = self.spline(t)[1:]
        #WORK ON THIS!!!!!!!!!
        fut_meas_y = -100 * np.ones((num_samples-1,1))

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
        Sigma = np.linalg.inv( K_uu + ((K_uf @ K_fu) / sparse_model.sensor_error) )
        self.Lambda = K_uu @ Sigma @ K_uu
        self.path_planning_inducing_points = X_u_comb

        self.path_planning_m = (K_uu @ Sigma @ K_uf @ Y_comb) / sparse_model.sensor_error

        # print(self.path_planning_m)



    def spline_fun(self,x, p0, num_cont_points,num_sampling_points,t0,tf,sparse_model,inv_K_uu,z_comb,lambda_all,m_all,v0,initial_heading,agent):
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
        x = x.reshape(num_cont_points - 2, 2)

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
        control_points[2:, :] = x


        #create a spline using the spline wrapper function
        spl = self.spline_seg(control_points,t0,tf)

        #compute integral and distance using integrate_uncertainty function
        integral, dist,uncertianties, ksu_all, norm_p_dot_all_int,p_dot_obj_all,means = self.integrate_uncertainty(spl,num_sampling_points,sparse_model,inv_K_uu,z_comb,lambda_all,m_all,agent)

        return integral, dist, spl,uncertianties, ksu_all, norm_p_dot_all_int,p_dot_obj_all,means

    def compute_inv_K_uu(self, agent,sparse_model,path_planning_other_Z,path_planning_other_Lambda,path_planning_other_m):
        '''
        This function computes the inv_kuu matrix so it does not have to be recomputed at each iteration of the optimization
        '''
        # print("path_planning_other_m",path_planning_other_m)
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
            Sigma = np.linalg.inv(K_uu + ((K_uf @ K_fu) / sparse_model.sensor_error))
            sparse_model.Lambda = K_uu @ Sigma @ K_uu
            sparse_model.all_m = (K_uu @ Sigma @ K_uf @ sparse_model.y) / sparse_model.sensor_error
        m_comb = sparse_model.combine_dicts_with_self(m_dict, sparse_model.all_m, keys)
        lambda_temp = scipy.linalg.block_diag(sparse_model.Lambda)
        for key in keys:
            lambda_temp = scipy.linalg.block_diag(lambda_temp,Lambda_dict[key])

        K_uu = sparse_model.create_diff_list_and_K(Z_comb, Z_comb)
        inv_K_uu = np.linalg.inv(K_uu)
        # if inv_K_uu.shape[0] != m_comb.shape[0]:
            # print("inv_K_uu.shape[0]",inv_K_uu.shape[0])
            # print("m_all.shape[0]",m_comb.shape[0])
            # print("TEST")
        return inv_K_uu, Z_comb, lambda_temp,m_comb


    def compute_other_agent_splines(self,num_sampeles):

        for key in self.other_agent_splines:
            tf = self.other_agent_splines[key].t[-1]
            t = np.linspace(0,tf,num_sampeles)
            self.other_agent_paths[key] = self.other_agent_splines[key](t)


    def compute_spline_constraints(self, spl):
        t = np.linspace(0,self.replan_time,20)
        out_d1 = spl.derivative(1)(t)
        out_d2 = spl.derivative(2)(t)
        x1_dot = out_d1[:,0]
        x2_dot = out_d1[:,1]
        x1_ddot = out_d2[:,0]
        x2_ddot = out_d2[:,1]
        f_num = (np.multiply(x1_dot, x2_ddot) - np.multiply(x2_dot, x1_ddot))
        g_den = (np.square(x1_dot) + np.square(x2_dot))
        # print("g_den",g_den)
        u = f_num / g_den

        v = np.sqrt(np.square(x1_dot) + np.square(x2_dot))

        pos = spl(t)

        return u,v,pos

    def save_constraints_to_file(self):
        u,v,pos = self.compute_spline_constraints(self.spline)
        # folder_name = self.p['run_directory_name'] + '/hardware/agent_' + str(self.agent_index) + '/constraints/spline_'+str(self.spline_counter) + '/'
        # try:
        #     os.mkdir(folder_name)
        # except:
        #     pass
        fileName = self.p['runs_dir'] + self.p['run_directory_name'] + '/hardware/agent_' + str(self.agent_index) + '/constraints/pos/' + str(self.spline_counter)+ '.txt'
        np.savetxt(fileName, pos)
        fileName = self.p['runs_dir'] + self.p['run_directory_name'] + '/hardware/agent_' + str(self.agent_index) + '/constraints/u/' + str(self.spline_counter)+ '.txt'
        np.savetxt(fileName, u)
        fileName = self.p['runs_dir'] + self.p['run_directory_name'] + '/hardware/agent_' + str(self.agent_index) + '/constraints/v/' + str(self.spline_counter)+ '.txt'
        np.savetxt(fileName, v)


        self.spline_counter += 1

    def mini_func_w_in_sat_py_opt(self,p0, num_cont_points, lb, ub, u_lower_limit, u_upper_limit, v_lower_limit,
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
        # print("other inducing points",self.other_agent_ind_points)

        inv_K_uu,z_comb,lambda_all,m_all = self.compute_inv_K_uu(agent,sparse_model,self.other_agent_ind_points,self.other_agent_lambda,self.other_m)
        # print("initial velocity", v0)


        count = 0

        tf = look_ahead_time
        ##print"tf",tf)

        phi_list_t = np.zeros((2 * (num_cont_points-2), num_samples, 2))
        phi_dot_list_t = np.zeros((2 * (num_cont_points-2), num_samples, 2))
        phi_ddot_list_t = np.zeros((2 * (num_cont_points-2), num_samples, 2))

        t = np.linspace(0, tf, num_samples, endpoint=True)




        for j in range(2 * (num_cont_points-2)):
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
            tf = look_ahead_time
            integral, dist, spl,uncertainties,Ksu_all,norm_p_dot_all_int,p_dot_obj_all,means = self.spline_fun(x, p0, num_cont_points,num_samples,t0,tf,sparse_model,inv_K_uu,z_comb,lambda_all,m_all,v0,initial_heading,agent)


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
            # print("g_den",g_den)
            u = f_num / g_den

            v = np.sqrt(np.square(x1_dot) + np.square(x2_dot))

            pos = spl(t)


            f = -integral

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
            start = time.time()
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

            num_x_control_points = num_cont_points - 2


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
                        d_norm_p_dot_dc[0, j] = ((p - np.array([spl[i+1,0], spl[i+1,1]]))  @ (phi - phi_list_t[j][i+1]).T) / norm_p_dot_all_int[i]

                        # start = time()
                        dcjdK_su[:, j] = [self.p['length_scale'] * K_su[0][k] * (phi @ (spl[i] - ind)) / (
                                    np.log(np.maximum(0.0,K_su[0][k]/self.p['sigma_f']))/self.p['length_scale'] + 1e-15) for k, ind in enumerate(z_comb)]
                        # end = time()
                        #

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

        check_both_directions_in_corner = False
        if not bca_bool:
            x0 = np.random.uniform(lb,ub,2 * (num_cont_points - 2))
            p1_x = v_lower_limit * np.cos(initial_heading) * look_ahead_time + p0[0]
            p1_y = v_lower_limit * np.sin(initial_heading) * look_ahead_time + p0[1]
            p1 = np.array([p1_x,p1_y])
            x0 = np.zeros(2 * (num_cont_points - 2))



            dx = (p1[0] - p0[0]) / (num_cont_points - 1)
            dy = (p1[1] - p0[1]) / (num_cont_points - 1)


            x_0 = np.linspace(p0[0] + dx, p1[0] - dx, (num_cont_points - 2))
            y0 = np.linspace(p0[1] + dy, p1[1] - dy, (num_cont_points - 2))

            ind = 0
            previous_x = -11111
            previous_y = -11111
            y_step = .01
            for i in range(len(x_0)):
                if x_0[i] > ub:
                    x_0[i] = ub
                if x_0[i] < lb:
                    x_0[i] = lb
                if y0[i] > ub:
                    y0[i] = ub
                if y0[i] < lb:
                    y0[i] = lb
                if previous_x == x_0[i] and previous_y == y0[i]:
                    check_both_directions_in_corner = True
                    # print("Using curved initial spline")
                    break
                    # previous_x = x_0[i]
                    # previous_y = y0[i]
                #     if x_0[i] == lb:
                #         if y0[i] == ub:
                #             y0[i] -= y_step
                #         else:
                #             y0[i] += y_step
                #         y_step += 0.01
                #     elif x_0[i] == ub:
                #         if y0[i] == ub:
                #             y0[i] -= y_step
                #         else:
                #             y0[i] += y_step
                #         y_step += 0.01
                else:
                    previous_x = x_0[i]
                    previous_y = y0[i]
                    
                x0[ind] = x_0[i]
                ind += 1
                x0[ind] = y0[i]
                ind += 1
        # print("x_0",x_0)
        # print("y0",y0)
            
        else:
            x0 = self.spline.c[2:, :].flatten()
        
        # print("p0",p0)
        # print("initial heading", initial_heading)
        if not check_both_directions_in_corner:
            # print("strait initial spline", x0)
            sol = self.run_optimization(objfunc, sens, num_cont_points, x0, lb, ub, num_samples, u_lower_limit, u_upper_limit, v_lower_limit, v_upper_limit)
            # print("strait optimal val:", sol_strait.fStar)
            # print("left initial spline", self.rotate_translate_spline(self.max_turn_control_points_left, p0, initial_heading)[2:,:])
            # sol_left = self.run_optimization(objfunc, sens, num_cont_points, self.rotate_translate_spline(self.max_turn_control_points_left, p0, initial_heading)[2:,:].flatten(), lb, ub, num_samples, u_lower_limit, u_upper_limit, v_lower_limit, v_upper_limit)
            # print("left optimal val:", sol_left.fStar)
            # print("right initial spline", self.rotate_translate_spline(self.max_turn_control_points_right, p0, initial_heading)[2:,:])
            # sol_right = self.run_optimization(objfunc, sens, num_cont_points, self.rotate_translate_spline(self.max_turn_control_points_right, p0, initial_heading)[2:,:].flatten(), lb, ub, num_samples, u_lower_limit, u_upper_limit, v_lower_limit, v_upper_limit)
            # print("right optimal val:", sol_right.fStar)
            # if sol_strait.fStar < sol_left.fStar and sol_strait.fStar < sol_right.fStar:
            #     print("using strait spline")
            #     sol = sol_strait
            # elif sol_left.fStar < sol_right.fStar:
            #     print("using left spline")
            #     sol = sol_left
            # else:
            #     print("using right spline")
            #     sol = sol_right
                
        else:
            # print("left initial spline", self.rotate_translate_spline(self.max_turn_control_points_left, p0, initial_heading)[2:,:])
            sol_left = self.run_optimization(objfunc, sens, num_cont_points, self.rotate_translate_spline(self.max_turn_control_points_left, p0, initial_heading)[2:,:].flatten(), lb, ub, num_samples, u_lower_limit, u_upper_limit, v_lower_limit, v_upper_limit)
            # print("left optimal val:", sol_left.fStar)
            # print("right initial spline", self.rotate_translate_spline(self.max_turn_control_points_right, p0, initial_heading)[2:,:])
            sol_right = self.run_optimization(objfunc, sens, num_cont_points, self.rotate_translate_spline(self.max_turn_control_points_right, p0, initial_heading)[2:,:].flatten(), lb, ub, num_samples, u_lower_limit, u_upper_limit, v_lower_limit, v_upper_limit)
            # print("right optimal val:", sol_right.fStar)
            if sol_left.optInform['value'] == 0 and sol_right.optInform['value'] == 0:
                if sol_left.fStar > sol_right.fStar:
                    # print("using the right solution")
                    sol = sol_right
                else:
                    # print("using the left solution")
                    sol = sol_left
            elif sol_left.optInform['value'] == 0 and sol_right.optInform['value'] != 0:
                # print("right solution not feasible, choosing left")
                sol = sol_left
            elif sol_right.optInform['value'] == 0:
                # print("left solution not feasible, choosing right")
                sol = sol_right
            else:
                # print("niether solution feasible")
                # print("left",sol_left.optInform )
                # print("right",sol_right.optInform)
                if sol_left.optInform['value'] != -13:
                    sol = sol_left
                else:
                    sol = sol_right

        # print(sol)
        # print(sol.optInform)
        # print("optimized control points", sol.xStar)
        x_2 = sol.xStar['control points'].reshape(num_cont_points - 2, 2)

        control_points = np.zeros((len(x_2) + 2, 2))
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
        control_points[2:, :] = x_2

        control_points[control_points > ub] = ub
        control_points[control_points < lb] = lb

        # tf = sol.xStar["tf"][0]
        spl = self.spline_seg(control_points, t0, tf)
        # fig,ax = plt.subplots()
        # self.plot_uncertainty(0,4,100,fig,ax,sparse_model,inv_K_uu,z_comb,lambda_all,m_all,agent)
        # self.plot_spline(fig,ax,spl,40,'red','green')

       ###print)
       ###print"new control points", spl.c)

        #FIXME reset path planning stuff
        # self.other_agent_lambda = {}
        # self.other_agent_ind_points = {}

        return spl
    def run_optimization(self, objfunc, sens, num_cont_points, x0, lb, ub, num_samples, u_lower_limit, u_upper_limit, v_lower_limit, v_upper_limit):
        optProb = Optimization("mini_func_w_fixed_control_and_in_sat", objfunc)
        optProb.addVarGroup(name="control points", nVars=2 * (num_cont_points - 2), varType="c", value=x0, lower=lb,
                            upper=ub)
        optProb.addConGroup("u", num_samples, lower=u_lower_limit, upper=u_upper_limit, scale=1.0 / u_upper_limit)
        optProb.addConGroup("v", num_samples, lower=v_lower_limit, upper=v_upper_limit, scale=1.0 / v_upper_limit)
        optProb.addConGroup("pos", self.p['num_spatial_dims']*num_samples, lower=0, upper=self.p["boundary"], scale= 1.0/self.p['boundary'])
        optProb.addObj("obj",scale = 3.0)#,scale = 1.0/1000.0)
        # optProb.addObj("obj",scale = 1.0/1000.0)
        opt = OPT("ipopt")
        opt.options['tol'] = 1e-3
        opt.options['print_level'] = 5
        opt.options['max_iter'] = 200
#        opt.options['hsllib'] = '/usr/local/lib/libcoinhsl.so'
        opt.options['hsllib'] = '/home/ggs24/packages/ThirdParty-HSL/.libs/libcoinhsl.so'
        opt.options['linear_solver'] = 'ma97'
        # opt.options['derivative_test'] = 'first-order'
        start = time.time()
        sol = opt(optProb, sens=sens)
        # print(sol)
        # print("time", time.time()-start)
        self.opt_timing_history.append(time.time()-start)
        return sol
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

    def f(self,state,t,omega):
        v = self.p['min_velocity']
        # omega = .1
        theta = state[2]
        x_dot = v * np.cos(theta)
        y_dot = v * np.sin(theta)
        theta_dot = omega
        return [x_dot,y_dot,theta_dot]

    def compute_curved_spline_right(self):
        t0 = 0
        tf = self.p['look_ahead_time']
        num_cont_points = self.p['num_control_points'] 

        t = np.linspace(0,tf,100)
        x_initial = [0,0,0]


        #create knot points for the spline
        knot_points = np.linspace(t0, tf, num_cont_points - 2, endpoint=True)
        knot_points = np.append([t0, t0, t0], knot_points)
        knot_points = np.append(knot_points, [tf, tf, tf])
        # print("knot points",knot_points)


        fp = 1000
        tolerance = 1e-9
        omega = self.p['max_turn_rate']
        omega_decrament = 0.01
        while fp > tolerance:
            x_out = odeint(self.f, x_initial, t,args = (omega,))
            tck_u,fp,ier,msg= interpolate.splprep([x_out[:,0],x_out[:,1]],u = t, k = 3,t = knot_points,task=-1,full_output=1)
            # print("fp",fp)
            # print("omega", omega)
            omega -= omega_decrament
        # t = interpolate.splprep([x_out[:,0],x_out[:,1]],u = t, k = 3,t = knot_points,task=-1,full_output=1)
        # print(out)

        # print(tck)
        tck,u = tck_u
        t_knot,c,k = tck
        c = np.array(c).T
        # print("control points",c.shape)
        # print(t_knot)
        return c

    def compute_curved_spline_left(self):
        t0 = 0
        tf = self.p['look_ahead_time']
        num_cont_points = self.p['num_control_points'] 

        t = np.linspace(0,tf,100)
        x_initial = [0,0,0]


        #create knot points for the spline
        knot_points = np.linspace(t0, tf, num_cont_points - 2, endpoint=True)
        knot_points = np.append([t0, t0, t0], knot_points)
        knot_points = np.append(knot_points, [tf, tf, tf])
        # print("knot points",knot_points)


        fp = 1000
        tolerance = 1e-9
        omega = -self.p['max_turn_rate']
        omega_decrament = 0.01
        while fp > tolerance:
            x_out = odeint(self.f, x_initial, t,args = (omega,))
            tck_u,fp,ier,msg= interpolate.splprep([x_out[:,0],x_out[:,1]],u = t, k = 3,t = knot_points,task=-1,full_output=1)
            # print("fp",fp)
            # print("omega", omega)
            omega += omega_decrament
        # t = interpolate.splprep([x_out[:,0],x_out[:,1]],u = t, k = 3,t = knot_points,task=-1,full_output=1)
        # print(out)

        # print(tck)
        tck,u = tck_u
        t_knot,c,k = tck
        c = np.array(c).T
        # print("control poitns",c.shape)
        # print(t_knot)
        return c

    def rotate_translate_spline(self, control_points, p0, theta):
        homogenous_tranform = np.array([[np.cos(theta), -np.sin(theta), p0[0]],[np.sin(theta), np.cos(theta), p0[1]],[0,0,1]])

        new_control_points = np.zeros_like(control_points)
        for i,point in enumerate(control_points):
            homgenous_point = np.ones((3,1))
            homgenous_point[0:2,0] = point
            transformed_control_point = homogenous_tranform @ homgenous_point
            new_control_points[i,:] = transformed_control_point[0:2,0]
        return new_control_points
