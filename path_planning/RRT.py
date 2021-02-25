import random
from termcolor import colored
from anytree import Node, RenderTree

class RRT_Class:
    def __init__(self, p):
        self.p = p
        self.bound = self.p['boundary']
        self.x_bound = self.bound.real
        self.y_bound = self.bound.imag
        self.branch_step = int(self.x_bound / 10)
        self.random_float_round = 2
        self.obstacles = []                                 # will be filled with (x,y) tuples
        self.obstacle_radius = []                           # corresponds with ^^ filled with floats
        self.xy_pos, self.xy_goal = None, None

    def plan_path(self, xy_pos, xy_goal):
        '''
        xy_pos: comes in as (x,y) tuple of position of where agent is currently at
        xy_goal: comes in as (x,y) tuple representing position of where agent's goal is
        return path: list of (x,y) tuples that represent the 'nodes' that the agent will pass through to reach goal
        '''
        self.set_pos_and_goal(xy_pos, xy_goal)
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


        path = [ (25,25), (35,35) ] # temp
        return path


    def generate_random_point(self):
        return round(random.uniform(self.x_bound, self.y_bound), self.random_float_round)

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

    # Setters
    def set_pos_and_goal(self, xy_pos, xy_goal):
        self.xy_pos = xy_pos
        self.xy_goal = xy_goal
