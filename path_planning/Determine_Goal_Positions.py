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

    return [ agent.get_goal_position() for agent in agents ], agents

def determine_new_goal( agent, p ):
    print("Determine a new goal")
    # print("Shape of want matrix: %s" % str(p['want'].shape))
    plot_n_2_space( agent, "Grid Space", p )
    return p['2nd_goal_positions'][agent.get_id()]

