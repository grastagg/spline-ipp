import numpy as np
import time


class BCA_no_waypoints:
    def __init__(self,path_planners,P,iterations):
        self.path_planners = path_planners
        self.p = P
        self.iterations = iterations
        self.replan_trigger = True
        


    def update_replan_trigger(self):
        if self.p['is_hardware_test']:
            self.replan_trigger = True
        else:
            for g, spline_path_plan in enumerate(self.path_planners):
                if spline_path_plan.path_planner_t0 >= spline_path_plan.replan_time:
                    self.replan_trigger = True

    def compute_control_from_splines(self,agents):
        theta_in = np.zeros(self.p["num_part"])
        velocity_in = np.ones(self.p["num_part"])
        for g, spline_path_plan in enumerate(self.path_planners):
            theta_in[g], velocity_in[g] = spline_path_plan.get_u(agents[g])

        return theta_in,velocity_in

    def reset_future_lambdas(self):
        for g, spline_path_plan in enumerate(self.path_planners):
            spline_path_plan.other_agent_lambda = {}
            spline_path_plan.other_agent_ind_points = {}
            spline_path_plan.other_m = {}


    def update_spline_paths(self,sparse_models,agents):
        # print(agents)
        for bca_i in range(self.iterations):
            print("bca_i", bca_i)
            for g, spline_path_plan in enumerate(self.path_planners):
                # print("bca_i", bca_i)
                # print("planning agent", g, "path")
                # print("using", spline_path_plan.other_agent_ind_points)
                bca_bool = bca_i >= 1
                spl = spline_path_plan.spline
                # print(agents[g])
                # print("TEST initial position", self.p['y_0'][2 * g:2 * g + self.p["num_spatial_dims"]])
                # print("TEST initial heading", self.p['y_0'][len(self.p['y_0']) - self.p["num_part"] + g])
                # print("Test initial position", self.p['y_0'][2 * g:2 * g + self.p["num_spatial_dims"]])
                print("BCA bool", bca_bool)
                spl = spline_path_plan.get_current_trajectory(self.p['y_0'][2 * g:2 * g + self.p["num_spatial_dims"]],
                                                                  self.p['y_0'][len(self.p['y_0']) - self.p["num_part"] + g],
                                                                  sparse_models[g], agents[g], bca_bool)

                for k, spline_path_plan_2 in enumerate(self.path_planners):
                    if g != k:
                        # print("sending spline in BCA", spline_path_plan.path_planning_m)
                        self.path_planners[k].update_other_agent_path(g, spl, spline_path_plan.Lambda,
                                                                      spline_path_plan.path_planning_inducing_points,spline_path_plan.path_planning_m)

        if (self.p['is_hardware_test']):
            for path, agent in zip(self.path_planners, agents):
                #publish each spline control points to correct agent... we must test this to ensure we know that these are indeed the spline points
                agent.spline_msg.spline_x = path.spline.c[:, 0]
                agent.spline_msg.spline_y = path.spline.c[:, 1]
                agent.spline_publisher.publish(agent.spline_msg)
                path.save_constraints_to_file()
                # write code in the Spline_IPP_No_Waypoint planners that makes them a NODE for hardware... that way we can update THEIR path planners for each agent...
                # this brings up the issue: we will need a robust node for each agent we want to make

    def get_control(self,sparse_models,agents):

        if self.replan_trigger:
            self.update_spline_paths(sparse_models,agents)
            


            theta_in, velocity_in = self.compute_control_from_splines(agents)
            # reset agents future lambdas
            self.reset_future_lambdas()
            self.replan_trigger = False
        else:
            theta_in,velocity_in = self.compute_control_from_splines(agents)
        self.update_replan_trigger()

        return theta_in,velocity_in
