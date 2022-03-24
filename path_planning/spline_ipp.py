import numpy as np
import matplotlib.pyplot as plt
from scipy import interpolate

from pyoptsparse import Optimization, OPT, IPOPT
import copy

from ortools.constraint_solver import routing_enums_pb2
from ortools.constraint_solver import pywrapcp
from scipy.spatial import distance_matrix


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
        self.max_angle = 1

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
        self.current_waypoint += 1
        self.spline_tf = spl.t[-1]
        self.compute_path_planning_lamda(sparse_model)
       #print(self.Lambda)
        return spl

    def spline_seg(self,control_points,t0,tf):
        '''
        Wrapper function for scipy bspline class, this creates a uniform bpline with control points and start and stop time specified by parameters
        params:
            control_points: control points of the spline
            t0: intial time of the spline (usually 0)
            tf: final time of the spline (this is changed by the optimizer
        returns:
            scipy bspline class
        '''
        x = control_points[:, 0]
        l = len(x)
        t = np.linspace(t0, tf, l - 2, endpoint=True)

        t = np.append([t0, t0, t0], t)
        t = np.append(t, [tf, tf, tf])

        spline = interpolate.BSpline(t, control_points, 3)

        return spline


    def integrate_uncertainty(self,spline,num_points,sparse_model,inv_K_uu,agent):
        '''
        find the path integral of the uncertainty, Should fix this one to work faster with GP
        params:
            spline: scipy bspline class to integrate over
            num_points: how many discrete points to approximate the integral over
        returns:
            sum_u: approximate path integral of the uncertainty
            totol_dist: the approximate lenght of the spline
        '''
        dt = .3

        t0 = spline.t[0]
        tf = spline.t[-1]

        num_points = int(tf/dt)
        # print(num_points)
        t = np.linspace(t0, tf, num_points, endpoint=True)
        x = spline(t)[:,0]
        y = spline(t)[:,1]

        sum_u = 0
        total_dist = 0
        for i in range(len(x) - 1):
            dist = np.sqrt((x[i] - x[i + 1]) ** 2 + (y[i] - y[i + 1]) ** 2)
            X = np.array([[(x[i] + x[i + 1]) / 2,  (y[i] + y[i + 1]) / 2]])
            sum_u += self.get_uncertainty(X,sparse_model,inv_K_uu,agent) * dist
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
        return sum_u, total_dist


    def get_uncertainty(self,X,sparse_model,inv_K_uu,agent,test_points = False):
        if test_points:
            X = self.p['want']
        # else:
        #     X = np.array([[x,y]])
        # print(np.array([[x,y]]).shape)
        cov = sparse_model.prediction_no_update(inv_K_uu,X,agent,self.other_agent_ind_points,self.other_agent_lambda)
        # return cov
        return cov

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

    def compute_path_planning_lamda(self,sparse_model):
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



    def spline_fun(self,x, p0, p1, num_cont_points,num_sampling_points,t0,tf,sparse_model,inv_K_uu,v0,initial_heading,agent):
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
        f, g = self.integrate_uncertainty(spl,num_sampling_points,sparse_model,inv_K_uu,agent)

        return f, g, spl

    def compute_inv_K_uu(self, agent,sparse_model):
        Z_dict = copy.deepcopy(agent.other_Z)

        for key in Z_dict:
            if key in self.other_agent_ind_points:
                Z_dict[key] = copy.deepcopy(self.other_agent_ind_points[key])



        keys = list(Z_dict.keys())

        Z_comb = sparse_model.combine_dicts_with_self(Z_dict, sparse_model.inducing_points, keys)
        K_uu = sparse_model.create_diff_list_and_K(Z_comb, Z_comb)
        inv_K_uu = np.linalg.inv(K_uu)
        return inv_K_uu


    def compute_other_agent_splines(self,num_sampeles):

        for key in self.other_agent_splines:
            tf = self.other_agent_splines[key].t[-1]
            t = np.linspace(0,tf,num_sampeles)
            self.other_agent_paths[key] = self.other_agent_splines[key](t)
            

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
       #print("starting path planning")
       #print("i am agent" ,self.agent_index)
       #print("my inducing points",sparse_model.inducing_points)
       #print("other agent inducing points",self.other_agent_ind_points)
       #print("otheer agents lambda",self.other_agent_lambda)

        # angle between last waypoint of this segment and last waypoint of next segment
        next_wp_angle = np.arctan2(next_wp[1] - p1[1], next_wp[0] - p1[0])




        # X_u_comb = sparse_model.inducing_points
        # K_uu = sparse_model.create_diff_list_and_K(X_u_comb, X_u_comb)
        #
        # inv_K_uu = np.linalg.inv(K_uu)
        inv_K_uu = self.compute_inv_K_uu(agent,sparse_model)



        ##print("previous_control_point",previous_control_point)
        def objfunc(xdict):
            #        #print("TEST")
            nonlocal p0, p1, num_cont_points, num_samples,t0,next_wp_angle,sparse_model,inv_K_uu,v0,initial_heading

            x = xdict["control points"]
            tf = xdict["tf"][0]
            ##print("tf",tf)
            ##print("tf",tf)
            integral, dist, spl = self.spline_fun(x, p0, p1, num_cont_points,num_samples,t0,tf,sparse_model,inv_K_uu,v0,initial_heading,agent)
            ##print("integral",integral)


            funcs = {}

            # x = x.reshape(num_cont_points - 2, 2)
            #
            # control_points = np.zeros((len(x) + 2, 2))
            #
            # control_points[0, :] = p0
            #
            # control_points[1:-1, :] = x
            #
            # control_points[-1, :] = p1

            t = np.linspace(t0, tf, num_samples, endpoint=True)
            # spl = self.spline_seg(control_points,t0,tf)
            out_d1 = spl.derivative(1)
            out_d2 = spl.derivative(2)
            x1_dot = out_d1(t)[:,0]
            x2_dot = out_d1(t)[:,1]
            x1_ddot = out_d2(t)[:,0]
            x2_ddot = out_d2(t)[:,1]

            u = (np.multiply(x1_dot, x2_ddot) - np.multiply(x2_dot, x1_ddot)) / (np.square(x1_dot) + np.square(x2_dot))

            v = np.sqrt(np.square(x1_dot) + np.square(x2_dot))

            pos = spl(t)

            #        #print("v",v)

            f = -integral
            ##print("f",f)

            # first_angle = np.arctan2(x2_dot[0],x1_dot[0])

            #final angle of current segment
            final_angle = np.arctan2(x2_dot[-1],x1_dot[-1])

            ##print("F",f)
            funcs["obj"] = f
            funcs["dist"] = dist
            funcs["u"] = u
            funcs['v'] = v
            funcs['final_angle'] = next_wp_angle - final_angle
            funcs["pos"] = pos.flatten()
            ##print(pos.flatten())
            # funcs['first_angle'] = first_angle
            ##print(tf)
            funcs['tf'] = tf

            fail = False
            # print("f",f)

            return funcs, fail

        #
        # x0 = np.zeros(2 * (num_cont_points - 2))
        #
        # dx = (p1[0] - p0[0]) / (num_cont_points - 1)
        # dy = (p1[1] - p0[1]) / (num_cont_points - 1)
        #
        # x_0 = np.linspace(p0[0] + dx, p1[0] - dx, (num_cont_points - 2))
        # y0 = np.linspace(p0[1] + dy, p1[1] - dy, (num_cont_points - 2))
        x0 = np.zeros(2 * (num_cont_points - 3))
        ##print("x0.shape",x0.shape)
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

        optProb.addVarGroup(name="tf", nVars=1, varType="c", value=tf_initial, lower=.5,
                            upper=100)

        optProb.addConGroup("dist", 1, lower=None, upper=max_dist, scale=1.0 / max_dist)
        optProb.addConGroup("u", num_samples, lower=u_lower_limit, upper=u_upper_limit, scale=1.0 / u_upper_limit)
        optProb.addConGroup("v", num_samples, lower=v_lower_limit, upper=v_upper_limit, scale=1.0 / v_upper_limit)
        optProb.addConGroup("pos", self.p['num_spatial_dims']*num_samples, lower=0, upper=50)

        optProb.addConGroup("final_angle", 1, lower=-100, upper=100)
        # optProb.addConGroup("first_angle",1,lower = initial_heading,upper = initial_heading)


        optProb.addObj("obj",scale = 3.0)#,scale = 1.0/1000.0)
        # optProb.addObj("tf")  # ,scale = 1.0/1000.0)
        # optProb.addObj("tf")


        opt = OPT("ipopt")
        opt.options['tol'] = 1e-4
        opt.options['print_level'] = 4

        sol = opt(optProb, sens="FD")

        # print(sol)
        # x_star = sol.xStar['control points']
        # x_star8 = np.array([7.29623853, 31.95890744,  9.81462291, 31.50972953, 12.38691588, 30.62568727, 15.03740188, 30.77743358, 18.16982671, 33.01355094])

        ##print("error",np.linalg.norm(x_star-x_star8))

        x_2 = sol.xStar['control points'].reshape(num_cont_points - 3, 2)
        tf = sol.xStar['tf'][0]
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
        tf = sol.xStar["tf"][0]
        spl = self.spline_seg(control_points, t0, tf)

       #print()
       #print("new control points", spl.c)

        #FIXME reset path planning stuff
        self.other_agent_lambda = {}
        self.other_agent_ind_points = {}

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
    def create_data_model(self,sampling_locations, num_vehicles, depot_indx):

        data = {}
        data['distance_matrix'] = distance_matrix(sampling_locations, sampling_locations)
        print(data['distance_matrix'])
        data['num_vehicles'] = num_vehicles
        data['depot'] = depot_indx
        return data

    def get_routes(self, data, manager, routing, solution):
        routes = []
        for vehicle_id in range(data['num_vehicles']):
            tmp = []
            index = routing.Start(vehicle_id)
            while not routing.IsEnd(index):
                tmp.append(index)
                index = solution.Value(routing.NextVar(index))
            routes.append(tmp)
        return routes



    def get_vehicle_routes(self, sampling_locations, num_vehicles, depot_index):


        data = self.create_data_model(sampling_locations, num_vehicles, depot_index)
        manager = pywrapcp.RoutingIndexManager(len(data['distance_matrix']), data['num_vehicles'], data['depot'])
        routing = pywrapcp.RoutingModel(manager)
        def distance_callback(from_index, to_index):
            """Returns the distance between the two nodes."""
            # Convert from routing variable Index to distance matrix NodeIndex.
            from_node = manager.IndexToNode(from_index)
            to_node = manager.IndexToNode(to_index)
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

        return self.get_routes(data, manager, routing, solution)
