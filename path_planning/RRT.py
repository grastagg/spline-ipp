import sys
import math
import random
import numpy as np
from termcolor import colored
from treelib import Node, Tree
import matplotlib.pyplot as plt
from utils import get_spaced_X_Y
from numpy.linalg import det, norm
from matplotlib.patches import Rectangle
from numpy import arccos, array, dot, pi, cross
from plot_code.visualize import find_index_of_closest_square

class RRT_Class:
    def __init__(self, p, agent_id, obstacles_=None, obs_radii=None):
        self.p = p
        self.agent_id = agent_id
        self.bound = self.p['boundary']
        self.goal_radius = self.p['goal_radius']
        self.x_bound = self.bound.real
        self.y_bound = self.bound.imag
        self.branch_step = int(self.x_bound / 5)
        self.random_float_round = 2
        self.obstacles = obstacles_
        self.obstacle_radius = obs_radii
        # self.obstacles = [(35,30),(20,20),(10,40),(40,10),(25,25),(30,30),(30,20),(25,30),(35,20),(40,22),(25,20),(20,30),(30,15),(30,25),(35,25)]
        # self.obstacle_radius = [3 for _ in self.obstacles]
        self.xy_pos, self.xy_goal, self.root_node, self.seed_point = None, None, None, None
        self.tree = Tree()
        self.node_counter = 1
        self.exploring_factor = 0.7
        self.use_seed_point = True
        self.show_RRT_plot = False
        self.save_RRT_plot = False

    def plan_path(self, xy_pos, xy_goal):
        '''
        xy_pos: comes in as (x,y) tuple of position of where agent is currently at
        xy_goal: comes in as (x,y) tuple representing position of where agent's goal is
        return path: list of (x,y) tuples that represent the 'nodes' that the agent will pass through to reach goal
        '''
        self.set_pos_and_goal(xy_pos, xy_goal)
        self.root_node = self.create_root_node()
        self.goal_reached = False
        self.end_node = None
        self.counter = 0
        if self.is_unreachable():
            return []
        if self.use_seed_point: # this would be to ensure that our first node will be towards the goal if there are no obs in way
            self.seed_point = self.xy_goal
        while not(self.goal_reached):
            random_xy = self.generate_random_point(seeded_point=self.seed_point)
            if self.is_point_in_boundary(random_xy):
                if self.is_point_free(random_xy):
                    closest_node_id = self.find_closest_node(random_xy)
                    if self.no_obstacle_in_way(closest_node_id, random_xy):
                        short_node_xy = self.determine_new_node_xy(closest_node_id, random_xy)
                        self.add_node(short_node_xy, closest_node_id)
                        self.goal_reached = self.check_if_goal(short_node_xy)
                        if self.goal_reached:
                            self.end_node = self.get_node( self.node_counter - 1 )
                        if self.use_seed_point:
                            self.check_for_line_of_sight(short_node_xy)
            self.counter += 1
            if self.counter > 8000: # using this has a way to say it is unreachable...consider making more advanced
                return []
        # self.tree.show(line_type="ascii-em")
        # print("End node: %s" % str(self.end_node))
        print("Path Found using %s nodes" % str(len(self.tree.all_nodes())))
        path_to_end_node = self.calc_path_end_node() # returns list of node ids
        self.plot_tree(final_path=path_to_end_node, show_plot=self.show_RRT_plot, save_plot=self.save_RRT_plot)
        coord_lst = [self.get_node(id).data for id in path_to_end_node]
        coord_lst[-1] = xy_goal
        return coord_lst # returns list of (x,y) coordinates

    # -------------------------------------------------- Tree Operations -----------------------------------------------
    def create_root_node(self):
        self.tree.create_node(str(self.node_counter), self.node_counter, data=self.xy_pos)
        self.node_counter += 1
    def add_node(self, node_xy, parent_=None):
        self.tree.create_node(str(self.node_counter), self.node_counter, parent=parent_, data=node_xy)
        self.node_counter += 1
    def get_node(self, node_id):
        return self.tree.get_node(node_id)
    def remove_node(self, node_num):
        self.tree.remove_node(node_num)
    def find_closest_node(self, xy_tup):
        shortest_dist = math.inf
        shortest_node_id = None
        nodes = self.tree.all_nodes()
        for node in nodes:
            # print("Node: \n%s" % str(node))
            # print("Node data: %s" % str(node.data))
            # print("Node id: %s" % str(node.identifier))
            xy_node = node.data
            dist = self.get_distance(xy_tup, xy_node)
            if dist < shortest_dist:
                shortest_dist = dist
                shortest_node_id = node.identifier
        return shortest_node_id
    def check_if_goal(self, xy_tup):
        dist = self.get_distance(self.xy_goal, xy_tup)
        if dist <= self.goal_radius:
            return True
        return False
    def determine_new_node_xy(self, node_id, xy_tup):
        '''
        node_id: comes in as integer representing the chosen node id
        xy_tup: comes in as (x,y) tuple that shows the point we are connecting towards
        returns new_xy_tup: return (x,y) tuple representing the shortened point we connect to the tree
        '''
        node_xy = self.get_node(node_id).data
        dist = self.get_distance(node_xy, xy_tup)
        if dist > self.branch_step: # meaning the distance between them is larger than we want to step right now
            new_xy_tup = self.calc_shortened_xy(node_xy, xy_tup, self.branch_step)
            return new_xy_tup
        else:
            return xy_tup
    def calc_path_end_node(self):
        '''
        return path: returns a list of node_ids that shows the order of the path to the end node
        '''
        paths_to_leaves = self.tree.paths_to_leaves()
        for path in paths_to_leaves:
            if path[-1] == self.end_node.identifier:
                return path
    # -------------------------------------------------- Check Points --------------------------------------------------
    def is_point_in_boundary(self, xy_tup):
        x, y = xy_tup
        if x > self.x_bound or y > self.y_bound:
            return False
        return True
    def is_point_free(self, xy_tup):
        for obs, rad in zip(self.obstacles, self.obstacle_radius):
            dist = self.get_distance(xy_tup, obs)
            if dist <= rad:
                return False
        return True

    # -------------------------------------------------- Obstacles -----------------------------------------------------
    def is_unreachable(self):
        '''
        Goal could be unreachable given a few conditions:
            1. An obstacle's goal radius encompasses the whole goal and no node placement can ever reach global goal
            2. The goal could be surrounded by solid wall of obstacles and no possible path in 2D space is available
        '''
        # Check for condition 1
        for obs, rad in zip(self.obstacles, self.obstacle_radius): # determine if any obstacle envelopes goal location
            dist = self.get_distance( obs, self.xy_goal)
            if dist <= rad: # meaning: distance between obstacle center & goal center is less than total obstacle radius
                return True
        # Check for condition 2
        # TODO: Code up condition 2 if possible and not too long
        return False


    def add_obstacle(self, xy_tup, radius=1):
        self.obstacles.append(xy_tup)
        self.obstacle_radius.append(radius)
    def no_obstacle_in_way(self, node_id, xy_tup):
        node_xy = self.get_node( node_id ).data
        for obs, rad in zip(self.obstacles, self.obstacle_radius):
            dist = self.dist_between_point_and_line(xy_tup, node_xy, obs)
            if dist <= rad: # meaning the obstacle's radius will push it onto the line
                return False
        return True
    def coords_no_obstacle_in_way(self, node_xy, xy_tup):
        for obs, rad in zip(self.obstacles, self.obstacle_radius):
            dist = self.dist_between_point_and_line(xy_tup, node_xy, obs)
            if dist <= rad: # meaning the obstacle's radius will push it onto the line
                return False
        return True

    # ------------------------------------------------- Utils ----------------------------------------------------------
    def get_distance(self, p1, p2):
        '''
        p1: comes in as (x,y) tuple
        p2: comes in as (x,y) tuple
        return dist: returns the Euclidean distance between the two points
        '''
        return ((p1[0] - p2[0])**2 + (p1[1] - p2[1])**2)**(1 / 2)
    def calc_shortened_xy(self, base_xy, long_xy, dist_d):
        ''' base_xy and long_xy are (x,y) tuples and dist_d is an integer '''
        base_x, base_y = base_xy
        long_x, long_y = long_xy
        x_diff = long_x - base_x    # x2 - x1
        y_diff = long_y - base_y    # y2 - y1
        dist_between_points = self.get_distance(base_xy, long_xy)
        short_x = base_x + ( (dist_d / dist_between_points) * x_diff )
        short_y = base_y + ( (dist_d / dist_between_points) * y_diff )
        return (short_x, short_y)
    def dist_between_point_and_line(self, line_1_tup, line_2_tup, point_tup):
        '''
        point_tup: comes in as (x,y) tuple that represents xy point of the point we are trying to find perp dist from line
        line_1_tup: comes in as (x,y) tuple and this is simply one of the end points of the line
        line_2_tup: comes in as (x,y) tuple and is simply the other end point of the line
        return dist: returns the perpendicular distance (shortest distance) between the point_tup and the given line
        '''
        line_1_arr = np.asarray(list(line_1_tup))
        line_2_arr = np.asarray(list(line_2_tup))
        point_arr = np.asarray(list(point_tup))
        return self.distance_numpy(line_1_arr, line_2_arr, point_arr)
    def distance_numpy(self, A, B, P):
        '''
        segment line AB, point P, where each one is an array([x, y])
        from: https://gist.github.com/nim65s/5e9902cd67f094ce65b0
        '''
        import warnings
        try:
            if all(A == P) or all(B == P) or all(A == B): # this is to avoid dividing by 0
                return 0
            if arccos(dot((P - A) / norm(P - A), (B - A) / norm(B - A))) > pi / 2:
                return norm(P - A)
            if arccos(dot((P - B) / norm(P - B), (A - B) / norm(A - B))) > pi / 2:
                return norm(P - B)
        except Warning as w:
            print("MY WARNING: %s" % str(w))
            print("A: \n%s" % str(A))
            print("B: \n%s" % str(B))
            print("P: \n%s" % str(P))
            import sys
            sys.exit(1)
        return norm(cross(A - B, A - P)) / norm(B - A)
    def generate_random_point(self, seeded_point=None):
        '''
        return (x, y): random x and random y inside the boundary space
        '''
        if seeded_point is None:
            random_prob = random.random()
            if random_prob <= self.exploring_factor:
                x = round(random.uniform(0.0, self.x_bound), self.random_float_round)
                y = round(random.uniform(0.0, self.y_bound), self.random_float_round)
            else:                                   # biased towards the goal random points
                dist = self.get_distance(self.xy_pos, self.xy_goal)
                rand_num = random.randrange( 0, int(dist) )
                x, y = self.calc_shortened_xy(self.xy_pos, self.xy_goal, rand_num)
                # ^^ this will get me xy coords for a point between position and goal with a rand dist between the two
            return (x, y)
        else:
            self.seed_point = None
            return seeded_point
    def check_for_line_of_sight(self, xy_tup):
        '''
        xy_tup: comes in as (x,y) tuple, we are going to check to see if this point has a direct line of sight to goal
        action: if there is a clear line of sight to goal then set seeded point to goal xy coords
        no return
        '''
        if self.coords_no_obstacle_in_way(xy_tup, self.xy_goal): # means there is direct line of sight from this node to goal
            self.seed_point = self.xy_goal
        else:
            return

    # -------------------------------------------------- Setters -------------------------------------------------------
    def set_pos_and_goal(self, xy_pos, xy_goal):
        self.xy_pos = xy_pos
        self.xy_goal = xy_goal

    # -------------------------------------------------- Plots ---------------------------------------------------------
    def plot_tree(self, final_path=None, show_plot=False, save_plot=False):
        '''
        path: when it comes in as a param it is a list of node ids representing the ordered path to the end node
        '''
        if show_plot is False and save_plot is False:
            return
        agent_colors = ['crimson', 'cyan']
        fig, ax = plt.subplots()
        title_ = "RRT Path Planning Agent " + str(self.agent_id) + " Iter: " + str(self.p['counter_'])
        plt.title(title_)
        plt.xlabel('East (m)')
        plt.ylabel('North (m)')

        # Actual plotting
        [X, Y] = get_spaced_X_Y(self.p)
        plt.scatter(X, Y, s=10, linewidths=0.5, color='silver')
        pos_x, pos_y = self.xy_pos
        plt.plot(pos_x, pos_y, color='none', marker='o', markeredgecolor=agent_colors[0], markeredgewidth=2, markersize=12)
        # plot obstacles
        for obs, rad in zip(self.obstacles, self.obstacle_radius):
            plt.plot(obs[0], obs[1], color='black', marker='o', markeredgewidth=2, markersize=12)
        # plot nodes
        for n in self.tree.all_nodes():
            n_id = n.identifier
            nx, ny = n.data
            if nx == pos_x and ny == pos_y:
                continue
            if n_id in final_path: # meaning this node is on the path to the end node
                plt.plot(nx, ny, color='green', marker='o', markeredgewidth=2, markersize=10)
            else:
                plt.plot(nx, ny, color='red', marker='o', markeredgewidth=1, markersize=5)

        # plot all paths to leaves
        paths_to_leaves = self.tree.paths_to_leaves()
        for path in paths_to_leaves:
            if path == final_path:
                continue
            for i, node in enumerate(path):
                if i == (len(path) - 1):
                    break # this prevents us from overstepping the list
                f_x, f_y = self.get_node(path[i]).data
                s_x, s_y = self.get_node(path[i + 1]).data
                plt.plot([f_x, s_x], [f_y, s_y], color='cyan', linewidth='0.5')
        # special final path plot
        for i, node in enumerate(final_path):
            if i == (len(final_path) - 1):
                break  # this prevents us from overstepping the list
            f_x, f_y = self.get_node(final_path[i]).data
            s_x, s_y = self.get_node(final_path[i + 1]).data
            plt.plot([f_x, s_x], [f_y, s_y], color='blue', linewidth='1.5')

        # Rectangle Portion
        x_row = X[0]
        x_half = x_row[1] / 2
        w, h = X[0][1], X[0][1]
        rects = [Rectangle((x, y), width=w, height=h, edgecolor='black', facecolor='none', fill=False) for x, y in
                 zip(X.flatten() - x_half, Y.flatten() - x_half)]
        points_and_rects = []
        for rect, x, y in zip(rects, X.flatten(), Y.flatten()):
            points_and_rects.append([(x, y), rect])
        goal_point = self.xy_goal
        goal_index = find_index_of_closest_square(goal_point, points_and_rects)
        points_and_rects[goal_index][1].fill = True
        points_and_rects[goal_index][1].set_fc('navajowhite')
        rects = [points_and_rects[jj][1] for jj in range(len(points_and_rects))]
        for rect in rects:
            ax.add_patch(rect)
        ax.margins(0.01)

        # Viewing the plots
        if save_plot:
            name_ = self.p['runs_dir'] + self.p['run_name'] + '/Agent_' + str(self.agent_id) + '/RRT/' + str(self.p['counter_']) + '.png'
            plt.savefig(name_)
        if show_plot:
            plt.show()
        plt.clf()