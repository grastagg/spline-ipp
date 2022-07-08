import numpy as np


class BCA_with_waypoints:
    def __init__(self,path_planners,P,iterations):
        self.path_planners = path_planners
        self.p = P
        self.iterations = iterations
        self.replan_trigger = True


    def update_replan_trigger(self):
        for g, spline_path_plan in enumerate(self.path_planners):
            if spline_path_plan.path_planner_t0 >= spline_path_plan.replan_time:
                self.replan_trigger = True
            if np.linalg.norm(spline_path_plan.spline(spline_path_plan.path_planner_t0) - spline_path_plan.waypoint) <= 2:
                self.replan_trigger = True

    def compute_control_from_splines(self):
        theta_in = np.zeros(self.p["num_part"])
        velocity_in = np.ones(self.p["num_part"])
        for g, spline_path_plan in enumerate(self.path_planners):
            theta_in[g], velocity_in[g] = spline_path_plan.get_u()

        return theta_in,velocity_in

    def reset_future_lambdas(self):
        for g, spline_path_plan in enumerate(self.path_planners):
            spline_path_plan.other_agent_lambda = {}
            spline_path_plan.other_agent_ind_points = {}
            spline_path_plan.other_m = {}


    def update_spline_paths(self,sparse_models,agents):
        # print(agents)
        for bca_i in range(self.iterations):
            # print("bca_i", bca_i)
            for g, spline_path_plan in enumerate(self.path_planners):
                # print("bca_i", bca_i)
                # print("planning agent", g, "path")
                # print("using", spline_path_plan.other_agent_ind_points)
                waypoint = spline_path_plan.get_best_waypoint(sparse_models[g],agents[g])
                spline_path_plan.waypoint = waypoint
                bca_bool = bca_i > 1
                spl = spline_path_plan.spline
                # print(agents[g])
                spl = spline_path_plan.get_current_trajectory(self.p['y_0'][2 * g:2 * g + self.p["num_spatial_dims"]],waypoint,
                                                                  self.p['y_0'][len(self.p['y_0']) - self.p["num_part"] + g],
                                                                  sparse_models[g], agents[g], bca_bool)

                for k, spline_path_plan_2 in enumerate(self.path_planners):
                    if g != k:
                        self.path_planners[k].update_other_agent_path(g, spl, spline_path_plan.Lambda,
                                                                      spline_path_plan.path_planning_inducing_points,spline_path_plan.path_planning_m)

    def get_control(self,sparse_models,agents):

        if self.replan_trigger:
            self.update_spline_paths(sparse_models,agents)
            theta_in, velocity_in = self.compute_control_from_splines()
            # reset agents future lambdas
            self.reset_future_lambdas()
            self.replan_trigger = False
        else:
            theta_in,velocity_in = self.compute_control_from_splines()
        self.update_replan_trigger()

        return theta_in,velocity_in
