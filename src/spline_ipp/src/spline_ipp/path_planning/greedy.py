from matplotlib import  pyplot as plt
import numpy as np
import math


class greedy:
    def __init__(self, p, agent_id):
        self.p = p
        self.agent_id = agent_id

        self.kp = .5  # Proportional Gain
        self.kd = .2  # Derivative Gain
        self.ki = 0   # Integral Gain
        self.prev_error = 0
        self. pre_integral = 0
        self.past_alpha_angles = []
        self.past_beta_angles = []
        self.past_angles = []
        self.alpha = p['alpha']
        self.radius =20

        self.waypoint = None
        if self.p['is_hardware_test']:
            import rospy
            from spline_ipp.msg import WAY
            self.waypoint_publisher = rospy.Publisher("waypoint_robot_" + str(self.agent_id ), WAY, queue_size=1)
            self.waypoint_msg = WAY()


    def get_distance_coords(self, p1, p2):
        return math.sqrt((p1[0]-p2[0])**2+(p1[1]-p2[1])**2)

    def get_distance(self, p1, p2):
        temp = 0
        for i in range(len(p1)):
            temp += (p1[i]-p2[i])**2
        return math.sqrt(temp)

    def check_reached_targ(self, current_pos,sparse_model,p, other_waypoints):
        # print(self.waypoint)
        if self.waypoint is None:
            self.waypoint = self.get_waypoint(sparse_model,p, other_waypoints)

        elif self.get_distance(self.waypoint, current_pos) < 1:
            # print("reached waypoint")
            self.waypoint = self.get_waypoint(sparse_model,p, other_waypoints)
    
    def get_waypoint(self, sparse_model,p,other_waypoints):
        X = p['want']
        len_x = len(X) 
        mask = np.ones(len(X), dtype=bool)
        buffer = .2
        # print(other_waypoints)
        for i in range(len(X)):
            # print(X[i])l
            if X[i][0] > p['boundary'] - buffer or X[i][0] < buffer or X[i][1] > p['boundary'] - buffer or X[i][1] < buffer:
                mask[i] = False
            for j in range(len(other_waypoints)):
                if other_waypoints[j] is not None:
                    if self.get_distance(X[i],other_waypoints[j]) < self.radius:
                        mask[i] = False
        # print(mask)
        X = X[mask]
        # print(mask)
        # print(X)
        # print(X.shape)
        
        means = np.array(sparse_model.dec_means).reshape((len_x,1))[mask]
        vars = np.array(sparse_model.dec_cov.diagonal()).reshape((len_x,1))[mask]
        # print(means.shape)
        # print(vars.shape)
        # amb = self.get_ambiguity(means,vars, p['lse_beta'], p['lse_threshold'])
        reward = self.get_reward(means,vars,self.alpha)

        # print(reward.shape)
        index = np.argmax(reward)
        x_opt = X[index,0]
        y_opt = X[index,1]
        
        # print(x_opt,y_opt)

        if self.p['is_hardware_test']:
            self.waypoint_msg.waypoint_x = x_opt
            self.waypoint_msg.waypoint_y = y_opt
            print("Publishing waypoint",self.waypoint_msg)
            self.waypoint_publisher.publish(self.waypoint_msg)
        
        return [x_opt,y_opt]

    def get_ambiguity(self, mean, var, beta, threshold = 0):
        upper = threshold - mean - beta * var
        lower = mean  + beta * var - threshold
        return np.minimum(upper,lower)

    def get_reward(self, mean, var, alpha, threshold = 0):
        reward = (alpha) * var - (1 - alpha) * np.square(mean - threshold)
        return reward


    def calculate_desired_heading_coords(self, current_pos):
        return math.atan2((self.waypoints[self.current_waypoint][1] - current_pos[1]), (self.waypoints[self.current_waypoint][0] - current_pos[0]))

    def calculate_desired_heading3d(self,current_pos):
        alpha = math.atan2((self.waypoints[self.current_waypoint][1] - current_pos[1]), (self.waypoints[self.current_waypoint][0] - current_pos[0]))
        temp_dist = math.sqrt(((self.waypoints[self.current_waypoint][1] - current_pos[1])**2+(self.waypoints[self.current_waypoint][0] - current_pos[0])**2))
        beta = math.atan2(temp_dist,(self.waypoints[self.current_waypoint][2] - current_pos[2]))
        return alpha,beta


    def calculate_desired_heading(self, current_pos):
        return math.atan2((self.waypoint[1] - current_pos[1]), (self.waypoint[0] - current_pos[0]))
        # return math.atan2((self.waypoints[self.current_waypoint].imag - current_pos.imag), (self.waypoints[self.current_waypoint].real - current_pos.real))
        # return math.atan2((self.waypoints[self.current_waypoint].real - current_pos.real), (self.waypoints[self.current_waypoint].imag - current_pos.imag))

    def get_u(self, current_position, sparse_model,p, other_waypoints):  # TODO Maybe delete some parts of the list self.past_angles if too big
        # print("path",self.waypoints[self.current_waypoint])
        self.check_reached_targ(current_position,sparse_model,p, other_waypoints)

        # # theta_desired = self.calculate_desired_heading(current_position)
        # theta_desired = self.calculate_desired_heading_coords(current_position)
        # self.past_angles.append(theta_desired)
        # unwrapped = np.unwrap( self.past_angles )
        # latest = unwrapped[-1]

        if self.p['num_spatial_dims'] == 3:
            alpha_desired,beta_desired = self.calculate_desired_heading3d(current_position)
            self.past_alpha_angles.append(alpha_desired)
            self.past_beta_angles.append(beta_desired)
            unwrapped_alpha = np.unwrap( self.past_alpha_angles )
            unwrapped_beta = np.unwrap(self.past_beta_angles)
            latest = [unwrapped_alpha[-1],unwrapped_beta[-1]]
        elif self.p['num_spatial_dims'] == 2:
            theta_desired = self.calculate_desired_heading(current_position)
            self.past_angles.append(theta_desired)
            unwrapped = np.unwrap( self.past_angles )
            latest = unwrapped[-1]
        return latest
