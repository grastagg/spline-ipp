import math
import numpy as np
import matplotlib.pyplot as plt
from termcolor import colored
from utils import get_spaced_X_Y
from path_planning.Main_Path import path_main
from plot_code.visualize import plot_n_2_space

def determine_goal_position( agents, p ):
    # print(colored("\n--- Determining Goals ---", 'blue'))
    goals = []
    for i, agent in enumerate(agents):
        # dist = agent.get_distance_to_goal()
        final_dist = agent.get_final_distance_to_goal()
        pos = str(agent.get_current_position())
        # goal_p = str(agent.get_goal_position())
        final_goal_p = agent.get_final_goal_position_as_xy()
        if len(agent.path_coords) == 0:
            agent.path_coords.append( agent.get_current_position_as_xy() )
            agent.path_coords.append( agent.get_local_goal_position_as_xy() ) # get local goal
            agent.path_coords.append( agent.get_final_goal_position_as_xy() ) # get final goal
        else:
            agent.path_coords[0] = agent.get_current_position_as_xy()
            # ^^ Update coord path every time step, index[0] is cur pos and index[1] is next goal
        # print("Agent %s at position %s has a distance of %s from final goal position %s" % (str(i), pos, str(final_dist), final_goal_p))

        if p['counter_'] > 2:
            p['save_plots'] = False

            if p['greedy_path_planning']:
                agent = greedy_goals(agent, p)
            elif p['random_path_planning']:
                agent = random_goals(agent, p)
            else:
                agent = determine_new_goal(agent, final_dist, p)

            p['save_plots'] = False
        p['local_goal_positions'][agent.id] = agent.local_goal_position
        p['final_goals'][agent.id] = agent.final_goal_position
        # if dist < p['goal_radius']:
        #     if (len(agent.get_path_coords()) == 0) or (agent.get_goal_position_as_xy() == agent.get_path_coords()[-1]):
        #         print(colored("Goal has been reached", 'green'))
        #         agent = determine_new_goal(agent, p)
        #     else: # we are still working through local goals
        #         agent = update_agent_goal(agent) # sets agents goal position var
        #     p['goal_positions'][agent.get_id()] = agent.get_goal_position()

    return [agent.local_goal_position for agent in agents], [agent.final_goal_position for agent in agents], agents
    # return [ agent.get_goal_position() for agent in agents ], agents

def random_goals( agent, p ):
    [X, Y] = get_spaced_X_Y(p)
    want_points_xy = []
    for x, y in zip(X.flatten(), Y.flatten()):
        want_points_xy.append((x, y))

    agent_pos = agent.get_current_position_as_xy()

    closest_square = find_index_of_closest_square(agent_pos, want_points_xy)
    neighbor_squares = find_neighbor_squares(closest_square, want_points_xy, p)
    # check if any agents in my greedy radius, if so choose neighbor square that maximizes distance between us
    positions_to_avoid = find_positions_to_avoid(agent, agent_pos, p)  # list of all agents inside our greedy radius

    if len(positions_to_avoid) > 0:  # meaning there are other agents in our greedy circle # COLLISION AVOIDANCE # IMPORTANT: need to add obstacles to this if statement not just other agents
        # max distance between my position and all positions in this list
        all_dist_tups = get_all_distance_index_tuples(positions_to_avoid, want_points_xy, neighbor_squares)

        # descending order ... sorted by farthest first
        sorted_inds = [ sorted(dist_ind, key=lambda tup: tup[0], reverse=True) for dist_ind in all_dist_tups ]
        sorted_inds = [ [tup[1] for tup in m] for m in sorted_inds ]

        chosen_ind = find_sq_index_farthest_from_all_agents(sorted_inds)
        goal_xy = want_points_xy[neighbor_squares[chosen_ind]]

    else:
        if agent.goal_counter < 2:
            goal_xy = agent.get_local_goal_position_as_xy()
            agent.goal_counter += 1
        else:
            lower = 1.5
            look_ahead = 10
            br = p['boundary'].real - lower
            bi = p['boundary'].imag - lower
            r = agent.current_position
            head = agent.current_heading.real
            x_end = r.real + look_ahead * np.cos(head)
            y_end = r.imag + look_ahead * np.sin(head)
            # if x_end > br or x_end < lower or y_end > bi or y_end < lower:  # close to any edge
            if r.real > br or r.real < lower or r.imag > bi or r.imag < lower:  # close to any edge
                goal_xy = [p['boundary'].real // 2, p['boundary'].imag // 2]
            else:
                goal_xy = [x_end, y_end]
            agent.goal_counter = 0

    goal_complex = goal_xy[0] + 1j * goal_xy[1]
    agent.final_goal_position = goal_complex
    path = [agent.get_current_position_as_xy(), goal_xy]
    agent.set_path_coords(path)
    agent.set_local_goal_position_from_xy_tup(path[1])
    return agent

def greedy_goals( agent, p ):
    [X, Y] = get_spaced_X_Y(p)
    want_points_xy = []
    for x, y in zip(X.flatten(), Y.flatten()):
        want_points_xy.append((x, y))

    diag = agent.semi_gp_covariance.diagonal()

    agent_pos = agent.get_current_position_as_xy()

    closest_square = find_index_of_closest_square(agent_pos, want_points_xy)
    neighbor_squares = find_neighbor_squares(closest_square, want_points_xy, p)

    # check if any agents in my greedy radius, if so choose neighbor square that maximizes distance between us
    positions_to_avoid = find_positions_to_avoid(agent, agent_pos, p)  # list of all agents inside our greedy radius

    if len(positions_to_avoid) > 0:  # meaning there are other agents in our greedy circle # COLLISION AVOIDANCE # IMPORTANT: need to add obstacles to this if statement not just other agents
        # max distance between my position and all positions in this list
        all_dist_tups = get_all_distance_index_tuples(positions_to_avoid, want_points_xy, neighbor_squares)

        # descending order ... sorted by farthest first
        sorted_inds = [ sorted(dist_ind, key=lambda tup: tup[0], reverse=True) for dist_ind in all_dist_tups ]
        sorted_inds = [ [tup[1] for tup in m] for m in sorted_inds ]

        chosen_ind = find_sq_index_farthest_from_all_agents(sorted_inds)
        goal_xy = want_points_xy[neighbor_squares[chosen_ind]]


    else:  # otherwise we just find the neighbor square with the highest uncertainty and make that our global goal
        highest_val = -math.inf
        highest_ind = None
        all_unc = []
        for i, n in enumerate(neighbor_squares):
            n_unc = diag[n]
            all_unc.append(n_unc)
            if n_unc > highest_val: # chooses square with highest uncertainty
                highest_val = n_unc
                highest_ind = i
                # if square_empty( agent, neighbor_squares[i], want_points_xy ): # if not empty choose another square
                #     highest_val = n_unc
                #     highest_ind = i
                # else:
                #     pass

        if highest_ind is None: # meaning all surrounding squares are full of other agents
            goal_xy = want_points_xy[closest_square]  # just return my own location
        elif sum(all_unc) == 0:  # this is the zero case, meaning the agent is surrounded by squares that are 0 uncertainty
            # we need to pick the closest non-zero square and go to it, if there are no non-zero squares choose closest_square i.e. my current location
            # get list of all non-zero uncertainty squares
            non_zero_squares = get_nonzero_squares( diag )
            if len(non_zero_squares) == 0:  # all squares in boundary space have 0 uncertainty (should never happen in practice)
                goal_xy = want_points_xy[closest_square]
            else:
                close_ind = find_closest_index(agent_pos, non_zero_squares, want_points_xy)  # find closest index in terms of distance
                goal_xy = want_points_xy[close_ind]
        else:
            goal_xy = want_points_xy[ neighbor_squares[highest_ind] ] # gets xy location of sq with highest uncertainty

    goal_complex = goal_xy[0] + 1j * goal_xy[1]
    agent.final_goal_position = goal_complex
    path = [agent.get_current_position_as_xy(), goal_xy]
    agent.set_path_coords(path)
    agent.set_local_goal_position_from_xy_tup(path[1])
    return agent

def get_nonzero_squares(diag):
    all_indices = []
    for i, d in enumerate(diag):
        if d > 0:  # meaning the uncertainty is not 0
            all_indices.append(i)
    return all_indices

def find_sq_index_farthest_from_all_agents(sorted_inds):
    banks = [[] for _ in sorted_inds]  # this gives us a bank of indices we've seen
    chosen_ind = None
    # we need the first re-occurring indice for all agents so we can choose the square furthest away from all agents
    for iter in range(len(sorted_inds[0])):  # loop through all indices at the same time
        # add to the banks
        for jiter, b in enumerate(banks):
            b.append(sorted_inds[jiter][iter])
        # now check if there is a common indice in all of them
        elements_in_all = list(set.intersection(*map(set, banks)))
        if len(elements_in_all) == 1:
            return elements_in_all[0]
        if len(elements_in_all) > 1:
            # case where multiple squares are somewhat equi-distant from each agent
            # we choose the square that has the lowest overall index occurance i.e. the sq farthest from all agents
            low_sum = math.inf
            summ_ind = None
            for iter, element in enumerate(elements_in_all):
                summ = sum( [s_inds.index(element) for s_inds in sorted_inds] )
                if summ < low_sum:
                    low_sum = summ
                    summ_ind = iter
            return elements_in_all[summ_ind]

    return chosen_ind

def get_all_distance_index_tuples(positions_to_avoid, want_points_xy, neighbor_squares):
    all_dist_tups = []
    for pos in positions_to_avoid:  # finding distance from agents in my radius and each of my surround neighbors
        dist_tups = [(get_distance_to_goal(pos, want_points_xy[square]), iter) for iter, square in enumerate(neighbor_squares)]
        all_dist_tups.append(dist_tups)
    return all_dist_tups

def find_positions_to_avoid(agent, agent_pos, p):
    positions_to_avoid = []
    for key in agent.curr_rec_paths:  # loop through list of current received paths to see if any fall in greedy radius
        other_pos = agent.curr_rec_paths[key][0]  # get other agent's positions
        if agent_in_greedy_radius( agent_pos, other_pos, p ):
            positions_to_avoid.append(other_pos)  # max distance between us and them
    return positions_to_avoid

def agent_in_greedy_radius( agent_pos, other_pos, p ):
    dist = get_distance_to_goal( agent_pos, other_pos )
    if dist <= p['greedy_radius']:  # meaning they fall within the greedy circle for this agent
        return True
    else:
        return False


def square_empty( agent, index_in_question, want_points_xy ):
    rec_paths = agent.curr_rec_paths
    for key in rec_paths:
        closest_sq = find_index_of_closest_square( rec_paths[key][0], want_points_xy )
        if closest_sq == index_in_question:
            return False
    return True

def find_neighbor_squares( sq, want_points_xy, p ):
    neighbor_inds = []
    h, w = p['n_2'], p['n_2']
    want_matrix = np.empty((h, w), dtype=object) # square matrix of our want points
    for iter, want in enumerate(want_points_xy):
        i = iter // h
        j = iter - (i * h)
        want_matrix[i][j] = want
    # now we have those points in square format...those points are the
    # centers of the squares...so the ij index still represents a square
    s_row = sq // h
    s_col = sq - (s_row * h)
    # up down left right
    if s_row > 0:  # means I can get the index underneath
        neighbor_inds.append( (s_row - 1, s_col) )
    if s_row < (h - 1):  # means I can grab the index above
        neighbor_inds.append( (s_row + 1, s_col) )
    if s_col > 0:  # means I can grab to the left
        neighbor_inds.append( (s_row, s_col - 1) )
    if s_col < (w - 1):  # means I can always grab to the right
        neighbor_inds.append( (s_row, s_col + 1) )
    # corners
    if s_row < (h - 1) and s_col < (w - 1):  # means I can grab top right corner
        neighbor_inds.append( (s_row + 1, s_col + 1) )
    if s_row < (h - 1) and s_col > 0:  # means I can grab top left corner
        neighbor_inds.append( (s_row + 1, s_col - 1) )
    if s_row > 0 and s_col < (w - 1):  # means I can grab bottom right corner
        neighbor_inds.append( (s_row - 1, s_col + 1) )
    if s_row > 0 and s_col > 0:  # means I can grab bottom left corner
        neighbor_inds.append( (s_row - 1, s_col - 1) )

    flattened_indices = [(tup[0] * h + tup[1]) for tup in neighbor_inds]

    return flattened_indices


def determine_new_goal( agent, dist_to_final_goal, p ):
    # we should re-select K each time, and remove points that have been "visited" (reduced under uncertainty threshold)
    # choose the K_i closest point to me as global goal, RRT on that global goal until point is considered "visited"
    # functions:
        # Select K points
    path_coords = []
    if p['K_point_path_planning']:
        path_not_found = True
        while_counter = 0
        while path_not_found:
            if while_counter >= p['K_points'] * 3:
                raise Exception("*!*!* AN INFINITE LOOP IN PATH PLANNING HAS OCCURRED at time step: %s *!*!*" % str(p['counter_']))
            agent = choose_filter_K_points(agent, p)
            goal_point_complex = (agent.K_xy_points[0][0] + 1j * agent.K_xy_points[0][1])
            agent.final_goal_position = goal_point_complex

            path_coords = path_main(agent, p)
            if len(path_coords) > 0:
                path_not_found = False  # meaning we found a path
            else:
                agent.K_xy_points.pop(0) # remove the first point and try again
            while_counter += 1


    else:
        goal_point_complex, data_tup, changed = calc_goal_through_uncertainty(agent, dist_to_final_goal, False, p)
        # ^^ find a new final goal according to closest square with top num_potential_goals highest uncertainty
        if p['show_plots'] is True or p['save_plots'] is True:
            plot_n_2_space( agent, data_tup, "RRT Grid Space", p )
            # points and rects is a list of the 400 'want' points, each element is a tuple of (x,y) point and rect
            # matplot object goal_point_complex is the closest highest uncertainty complex point in our boundary space

        if changed: # meaning the global goal has changed
            agent.final_goal_position = goal_point_complex

        path_coords = path_main( agent, p ) # calc new path each timestep

        if len(path_coords) == 0: # meaning the old goal was unreachable, time to calculate a new goal
            goal_point_complex, data_tup, changed = calc_goal_through_uncertainty(agent, 0, True, p) # this forces it to choose new
            agent.final_goal_position = goal_point_complex
            path_coords = path_main(agent, p)

    agent.set_path_coords(path_coords)
    agent.set_local_goal_position_from_xy_tup( path_coords[1] )
    # ^^ index 0 is it's own position so we set it to the first node position
    return agent

def choose_filter_K_points(agent, p):
    '''
        Choose and filter K points by highest uncertainty and shortest distance, return K points
    '''
    [X, Y] = get_spaced_X_Y(p)
    want_points_xy = []
    for x, y in zip(X.flatten(), Y.flatten()):
        want_points_xy.append((x, y))

    diag = agent.semi_gp_covariance.diagonal()

    if all_points_visited(agent.K_xy_points, diag, want_points_xy, agent.visited_threshold, p):
        if all_points_visited(want_points_xy, diag, want_points_xy, agent.visited_threshold, p):
            agent.visited_threshold = agent.visited_threshold / 2  # reduces threshold because every point has been visited
        agent.K_xy_points = []  # resets so it can choose new points

    if len(agent.K_xy_points) == 0:
        # choose K most uncertain points in wind-field
        k_points = choose_K_points(agent, diag, want_points_xy, p)
    else:
        k_points = filter_out_visited_points(agent.K_xy_points, diag, want_points_xy, agent.visited_threshold, p)

    agent.K_xy_points = k_points
    return agent


def choose_K_points(agent, diag, want_points_xy, p):
    agent_pos = agent.get_current_position_as_xy()
    s_args = np.argsort(diag)  # ascending order
    s_args = np.flip(s_args)  # now descending order
    k_args = s_args[:p['K_points']]
    dist_ind = [ ( get_distance_to_goal(agent_pos, want_points_xy[k]), k, ) for k in k_args ]
    sorted_by_dist = sorted(dist_ind, key=lambda tup: tup[0])  # ascending order ... sorted by closeness
    points = [want_points_xy[tup[1]] for tup in sorted_by_dist]
    return points
    # ^ points is list of k most uncertain points sorted in order of closest to farthest distance from agent


def filter_out_visited_points(points, variance, want_points_xy, visited_threshold, p):
    points_to_keep = []
    for i, point in enumerate(points):
        ind = find_index_of_closest_square(point, want_points_xy)
        var = variance[ind]
        if var >= visited_threshold:  # means it has NOT been visited
            points_to_keep.append(point)
    return points_to_keep  # order should stay the same in that closest points are first


def all_points_visited(points, variance, want_points_xy, visited_threshold, p):
    if len(points) == 0:
        return False
    for point in points:
        ind = find_index_of_closest_square(point, want_points_xy)
        var = variance[ind]
        if var >= visited_threshold:
            return False
    return True


def update_agent_goal(agent):
    new_path_coords = []
    for i, coord in enumerate(agent.get_path_coords()):
        if i != 1:  # meaning we skip the old local goal
            new_path_coords.append(coord)
    agent.set_path_coords(new_path_coords)
    agent.set_goal_position_from_xy_tup( new_path_coords[1] )  # set new agent goal to local goal
    return agent

# def update_agent_goal(agent):
#     g_p_xy = agent.get_goal_position_as_xy()
#     next_is_goal = False
#     for coords in agent.get_path_coords():
#         if next_is_goal:
#             agent.set_goal_position_from_xy_tup(coords)
#             return agent
#         if coords == g_p_xy:
#             next_is_goal = True
#     return agent


def quadrants_by_uncertainty(agent, p):
    diag = agent.semi_gp_covariance.diagonal()
    [X, Y] = get_spaced_X_Y(p)
    diag = diag.reshape(X.shape)
    b_1 = int(diag.shape[0] / 2)
    quad_1, quad_2, quad_3, quad_4 = [], [], [], [] # quad index lists
    for i, di in enumerate(diag):
        for j, ag in enumerate(di):
            if i < b_1 and j < b_1:
                quad_1.append( (i*diag.shape[0] + j) )
            elif i < b_1 and j >= b_1:
                quad_2.append( (i*diag.shape[0] + j) )
            elif i >= b_1 and j < b_1:
                quad_3.append( (i*diag.shape[0] + j) )
            else:
                quad_4.append( (i*diag.shape[0] + j) )
    quads = [quad_1, quad_2, quad_3, quad_4]
    q_tups = []
    diag = diag.flatten()
    for i, q in enumerate(quads):
        summed = sum( diag[q] )
        q_tups.append( (summed, i) )
    sorted_by_sum = sorted(q_tups, key=lambda tup: tup[0], reverse=True)
    s_quads = [quads[t[1]] for t in sorted_by_sum]
    # s_quads.reverse() # this puts it highest sum to lowest
    print("Quads Sortec by Sum: %s" % str(sorted_by_sum))
    return s_quads

def calc_goal_through_uncertainty(agent, dist_to_final_goal, second_time, p):
    [X, Y] = get_spaced_X_Y(p)
    x_row = X[0]
    x_half = x_row[1] / 2
    w, h = X[0][1], X[0][1]
    rect_x = [x for x in (X.flatten() - x_half)]
    rect_y = [y for y in (Y.flatten() - x_half)]

    want_points_xy = []
    for x, y in zip(X.flatten(), Y.flatten()):
        want_points_xy.append( (x, y) )

    # highlight old goal and corresponding square
    # goal_xy = agent.get_goal_position_as_xy() get_final_goal_position_as_xy
    goal_xy = agent.get_final_goal_position_as_xy()

    old_goal_index = find_index_of_closest_square(goal_xy, want_points_xy)

    if p['ranked_path_planning']:
        goal_point, index = rank_points( want_points_xy, agent, p )
        goal_complex = (goal_point[0] + 1j * goal_point[1])
        if index == old_goal_index:
            changed = False
        else:
            changed = True
        return goal_complex, None, changed

    # Find potential new goals i.e. squares with highest uncertainty (squares is list of indices)
    quads = quadrants_by_uncertainty(agent, p)

    if second_time:
        if old_goal_index in quads[0]:
            high_q_diag = agent.semi_gp_covariance.diagonal()[quads[1]] # choose second highest quad uncertainty
            chosen_quad = quads[1]
        else:
            high_q_diag = agent.semi_gp_covariance.diagonal()[quads[0]]
            chosen_quad = quads[0]
    else:
        high_q_diag = agent.semi_gp_covariance.diagonal()[quads[0]] # gets the highest quad diags
        chosen_quad = quads[0]
    squares = find_potential_goals(agent, high_q_diag, p)
    squares = [chosen_quad[s] for s in squares] # convert potential indices back to full indices

    if old_goal_index not in quads[-1] and dist_to_final_goal > p['goal_radius']:
        # ^^ the goal is not in the lowest uncertainty quadrant and we haven't reached it
        closest_index = old_goal_index
        changed = False
    else:
        closest_index = find_closest_index(agent.get_current_position_as_xy(), squares, want_points_xy)
        changed = True
    goal_point_xy = want_points_xy[closest_index]  # gets xy point of closest high uncertainty index to agent's cur pos
    goal_point_complex = (goal_point_xy[0] + 1j * goal_point_xy[1])
    return goal_point_complex, (w, h, rect_x, rect_y, old_goal_index, squares, closest_index, quads), changed

def rank_points( points, agent, p ):
    diag = agent.semi_gp_covariance.diagonal()
    # y = np.arange(400)
    # plt.scatter(y, diag, color='red')
    # plt.title("Variances")
    # plt.show()
    agent_pos = agent.get_current_position_as_xy()
    rec_paths = agent.curr_rec_paths # I think the first value of each of these lists is the other agent's positions
    all_o_dists = []
    # can't do this because they're moving too..........# FIXME: i have no idea how to do this with moving agents
    for key in rec_paths:
        all_o_dists.append([(get_distance_to_goal(rec_paths[key][0], point), jk) for jk, point in enumerate(points)])
        sorted_dists = sorted(all_o_dists[-1], key=lambda tup: tup[0], reverse=True) # sort largest dist first
        all_o_dists[-1] = sorted_dists


    dists = [get_distance_to_goal(agent_pos, point) for point in points] # all dists

    # normalize
    amin, amax = min(dists), max(dists)
    for i, val in enumerate(dists):
        dists[i] = (val - amin) / (amax - amin)

    ranks = []
    for i, point in enumerate(points):
        point_var = diag[i] # find variance of selected point.
        my_dist = dists[i]
        other_dists = [ get_distance_to_goal(rec_paths[o_pos][0], point) for o_pos in rec_paths]
        ranks.append(point_var)# + (1-my_dist)/4 )
    ranks = np.asarray(ranks)

    p['show_plots'] = False
    agent.cov_heatmap( ranks, ' Ranks ', False)
    goal_point = points[np.argmax(ranks)]
    print("RANKED GOAL POINT IS: %s" % str(goal_point))
    return goal_point, np.argmax(ranks)

def find_potential_goals( agent, diag, p ):
    '''
    return: list of indices that represent want points of highest uncertainty
    '''
    # TODO: Add time since visited factor onto each uncertainty anchor, un-visited anchors could have a maxed out
    # TODO: time factor added on, we can determine an anchor visited if it falls within range of some agent radius
    # diag = agent.gp_covariance.diagonal()
    # diag = agent.semi_gp_covariance.diagonal()
    potentials = np.argpartition(diag, p['num_potential_goals'])[:p['num_potential_goals']]
    potential_ind = np.argsort( diag )[diag.shape[0]-p['num_potential_goals']:].tolist() # gets indices for N largest values
    potential_ind.reverse() # puts the largest one first
    uncertain_values = diag[potential_ind]
    return potential_ind

def find_closest_index( pos_xy, squares, all_points):
    '''
    pos_xy: comes in as (x,y) tuple of agent's current position
    squares: comes in as a list of potential goal indices i.e. indices of most uncertain want points
    all_points: comes in as list of (x,y) points that represents all want points
    '''
    dists = []
    for i, sq in enumerate(squares):
        sq_point = all_points[sq] # access (x,y) point of the corresponding square
        dists.append( get_distance_to_goal(pos_xy, sq_point) )
    min_dist_arg = dists.index(min(dists))
    return squares[min_dist_arg]

def find_index_of_closest_square( chosen_point, points_xy ):
    # chosen point comes in as (x,y) tuple
    min_dist = math.inf
    index = None
    for jk, p_xy in enumerate(points_xy):
        dist = get_distance_to_goal(p_xy, chosen_point)
        if dist < min_dist:
            min_dist = dist
            index = jk
    return index

def get_distance_to_goal(p1, p2):
    return ( (p1[0] - p2[0])**2 + (p1[1] - p2[1])**2 )**(1 / 2)