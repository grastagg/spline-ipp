import sys
import time
from termcolor import colored
from path_planning.RRT import RRT_Class

def path_main( agent, p ):
    print(colored("\n--- Finding Path ---", 'blue'))
    cur_position = agent.get_current_position()
    goal_position = agent.get_goal_position()
    x_y_position = (cur_position.real, cur_position.imag)
    x_y_goal = (goal_position.real, goal_position.imag)
    if p['which_path'] == "RRT":
        path_planner = RRT_Class( p, agent.get_id(), obstacles_=agent.get_known_obstacles(), obs_radii=agent.get_obstacle_radii() )
    else:
        raise Warning("No path planning algorithm defined!")
    start = time.time()
    path_coords = path_planner.plan_path(x_y_position, x_y_goal)
    print("Path Planning for agent %s took %s seconds" % (str(agent.get_id()), str(time.time()-start)))
    return path_coords