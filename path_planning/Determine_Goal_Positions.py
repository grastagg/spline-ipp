import numpy as np
from termcolor import colored
from path_planning.Main_Path import path_main
from plot_code.visualize import plot_n_2_space

def determine_goal_position( agents, p ):
    print(colored("\n--- Determining Goals ---", 'blue'))

    for i, agent in enumerate(agents):
        dist = agent.get_distance_to_goal()
        pos = str(agent.get_current_position())
        goal_p = str(agent.get_goal_position())
        print("Agent %s at position %s has a distance of %s from goal position %s" % (str(i), pos, str(dist), goal_p))
        if dist < p['goal_radius']:
            print(colored("Goal has been reached", 'green'))
            agent = determine_goal_position(agent, p)
            p['goal_positions'][agent.get_id()] = agent.get_goal_position()

    return [ agent.get_goal_position() for agent in agents ], agents

def determine_new_goal( agent, p ):
    points_and_rects, goal_point_complex = plot_n_2_space( agent, "Grid Space", p )
    # points and rects is a list of the 400 'want' points, each element is a tuple of (x,y) point and rect matplot object
    # goal_point_complex is the closest highest uncertainty complex point in our boundary space
    agent.set_goal_position(goal_point_complex)
    path = path_main( agent, points_and_rects, p )
    return agent

