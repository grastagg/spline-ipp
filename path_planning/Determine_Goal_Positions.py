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
            if (len(agent.get_path_coords()) == 0) or (agent.get_goal_position_as_xy() == agent.get_path_coords()[-1]):
                print(colored("Goal has been reached", 'green'))
                agent = determine_new_goal(agent, p)
            else: # we are still working through local goals
                agent = update_agent_goal(agent) # sets agents goal position var
            p['goal_positions'][agent.get_id()] = agent.get_goal_position()
    return [ agent.get_goal_position() for agent in agents ], agents

def determine_new_goal( agent, p ):
    points_and_rects, goal_point_complex = plot_n_2_space( agent, "Grid Space", p )
    # points and rects is a list of the 400 'want' points, each element is a tuple of (x,y) point and rect matplot object
    # goal_point_complex is the closest highest uncertainty complex point in our boundary space
    agent.set_goal_position(goal_point_complex)
    path_coords = path_main( agent, p )
    agent.set_path_coords(path_coords)
    agent.set_goal_position_from_xy_tup( path_coords[1] ) # index 0 is it's own position so we set it to the first node position
    return agent

def update_agent_goal(agent):
    g_p_xy = agent.get_goal_position_as_xy()
    next_is_goal = False
    for coords in agent.get_path_coords():
        if next_is_goal:
            agent.set_goal_position_from_xy_tup(coords)
            return agent
        if coords == g_p_xy:
            next_is_goal = True
    return agent

