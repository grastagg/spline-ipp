
from termcolor import colored
from path_planning.RRT import RRT_Class

def path_main( agent, points_and_rects, p ):
    print(colored("\n--- Finding Path ---", 'blue'))
    cur_position = agent.get_current_position()
    goal_position = agent.get_goal_position()
    x_y_position = (cur_position.real, cur_position.imag)
    x_y_goal = (goal_position.real, goal_position.imag)
    if p['which_path'] == "RRT":
        path_planner = RRT_Class( p, agent.get_id() )
    else:
        raise Warning("No path planning algorithm defined!")

    path = path_planner.plan_path(x_y_position, x_y_goal)