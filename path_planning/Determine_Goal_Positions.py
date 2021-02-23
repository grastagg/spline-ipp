import numpy as np
from termcolor import colored
from plot_code.visualize import plot_n_2_space

def determine_goal_position( agents, p ):
    print(colored("\n--- Determining Goals ---", 'blue'))

    for i, agent in enumerate(agents):
        dist = agent.get_distance_to_goal()
        print("Agent %s at position %s has a distance of %s from goal position %s" % (str(i),
                                        str(agent.get_current_position()), str(dist), str(agent.get_goal_position())))
        if dist < p['goal_radius']:
            print(colored("Goal has been reached", 'green'))
            agent.set_goal_position( determine_new_goal( agent, p ) )
            p['goal_positions'][agent.get_id()] = agent.get_goal_position()

    return [ agent.get_goal_position() for agent in agents ], agents

def determine_new_goal( agent, p ):
    print("Determine a new goal")
    # print("Shape of want matrix: %s" % str(p['want'].shape))
    points_and_rects, goal_point_complex = plot_n_2_space( agent, "Grid Space", p )
    # points and rects is a list of the 400 'want' points, each element is a tuple of (x,y) point and rect matplot object
    # goal_point_complex is the closest highest uncertainty complex point in our boundary space
    # return p['2nd_goal_positions'][agent.get_id()]
    return goal_point_complex

