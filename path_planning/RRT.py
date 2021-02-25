import math
import random
from termcolor import colored
from treelib import Node, Tree

class RRT_Class:
    def __init__(self, p):
        self.p = p
        self.bound = self.p['boundary']
        self.x_bound = self.bound.real
        self.y_bound = self.bound.imag
        self.branch_step = int(self.x_bound / 10)
        self.random_float_round = 2
        self.obstacles = []                                             # will be filled with (x,y) tuples
        self.obstacle_radius = []                                       # corresponds with ^^ filled with floats
        self.xy_pos, self.xy_goal, self.root_node = None, None, None
        self.tree = Tree()
        self.node_counter = 1

    def plan_path(self, xy_pos, xy_goal):
        '''
        xy_pos: comes in as (x,y) tuple of position of where agent is currently at
        xy_goal: comes in as (x,y) tuple representing position of where agent's goal is
        return path: list of (x,y) tuples that represent the 'nodes' that the agent will pass through to reach goal
        '''
        self.set_pos_and_goal(xy_pos, xy_goal)
        self.root_node = self.create_root_node()
        self.goal_not_reached = True
        counter = 0
        while self.goal_not_reached:
            print("Loop counter: %s" % str(counter))
            random_xy = self.generate_random_point()
            print("Random point to try: %s" % str(random_xy))
            if self.is_point_in_boundary(random_xy):
                print("The point is in the boundary")
                if self.is_point_free(random_xy):
                    print("The point is not in an obstacle")
                    closest_node_id = self.find_closest_node(random_xy)
                    # TODO: Find if there is any obstacles on path between closest_node and random_xy
                    # TODO: Shorten random_xy to be within our branch_step value...meaning distance between them can only be branch_step value

                    self.add_node(random_xy, parent_=closest_node_id)
        self.tree.show(line_type="ascii-em")

        path = [ (25,25), (35,35) ] # temp
        return path

    # Tree Operations
    def create_root_node(self):
        self.tree.create_node(str(self.node_counter), self.node_counter, data=self.xy_pos)
        self.node_counter += 1
    def add_node(self, node_xy, parent_=None):
        self.tree.create_node(str(self.node_counter), self.node_counter, parent=parent_, data=node_xy)
        self.node_counter += 1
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
    # Check Points
    def is_point_in_boundary(self, xy_tup):
        x, y = xy_tup
        if x >= self.x_bound or y >= self.y_bound:
            return False
        return True
    def is_point_free(self, xy_tup):
        print("Is point %s free?" % str(xy_tup))
        for obs, rad in zip(self.obstacles, self.obstacle_radius):
            print("Obstacle points: %s" % str(obs))
            print("Obstacle radius: %s" % str(rad))
            dist = self.get_distance(xy_tup, obs)
            print("Distance from obstacle: %s" % str(dist))
            if dist <= rad:
                return False
        return True

    # Obstacles
    def add_obstacle(self, xy_tup, radius=1):
        self.obstacles.append(xy_tup)
        self.obstacle_radius.append(radius)

    # Utils
    def get_distance(self, p1, p2):
        '''
        p1: comes in as (x,y) tuple
        p2: comes in as (x,y) tuple
        return dist: returns the Euclidean distance between the two points
        '''
        return ((p1[0] - p2[0])**2 + (p1[1] - p2[1])**2)**(1 / 2)
    def generate_random_point(self):
        '''
        return (x, y): random x and random y inside the boundary space
        '''
        x = round(random.uniform(0.0, self.x_bound), self.random_float_round)
        y = round(random.uniform(0.0, self.y_bound), self.random_float_round)
        return (x, y)

    # Setters
    def set_pos_and_goal(self, xy_pos, xy_goal):
        self.xy_pos = xy_pos
        self.xy_goal = xy_goal
