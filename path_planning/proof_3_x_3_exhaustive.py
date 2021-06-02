import copy
import numpy as np

# def check_for_double_moves( curr_sq, last_square ):
#     '''
#          _________
#         |0   1   2|
#         |3   4   5|
#         |6   7   8|
#          ---------
#     '''
#     if curr_sq == 0:
#         check_list = [2, 5, 6, 7, 8]
#         if last_square in check_list:
#             return -1
#     elif curr_sq == 1:
#         check_list = [6, 7, 8]
#         if last_square in check_list:
#             return -1
#     elif curr_sq == 2:
#         check_list = [0, 3, 6, 7, 8]
#         if last_square in check_list:
#             return -1
#     elif curr_sq == 3:
#         check_list = [2, 5, 8]
#         if last_square in check_list:
#             return -1
#     elif curr_sq == 5: # skipped 4 because it is one away from all squares
#         check_list = [0, 3, 6]
#         if last_square in check_list:
#             return -1
#     elif curr_sq == 6:
#         check_list = [0, 1, 2, 5, 8]
#         if last_square in check_list:
#             return -1
#     elif curr_sq == 7:
#         check_list = [0, 1, 2]
#         if last_square in check_list:
#             return -1
#     elif curr_sq == 8:
#         check_list = [0, 1, 2, 3, 6]
#         if last_square in check_list:
#             return -1
#     else:
#         return None

def check_for_double_moves( curr_sq, last_square, square_size ):
    cs_row = curr_sq // square_size
    cs_col = curr_sq - (cs_row * square_size)

    ls_row = last_square // square_size
    ls_col = last_square - (ls_row * square_size)

    row_diff = np.abs( cs_row - ls_row)
    col_diff = np.abs( cs_col - ls_col)
    diffs = [row_diff, col_diff]
    max_val = max(diffs)
    return max_val


def find_all_unvisited_adjacent_squares(sq, hw_size, visited_list):
    neighbor_inds = []
    h, w = hw_size, hw_size

    s_row = sq // h
    s_col = sq - (s_row * h)
    # up down left right
    if s_row > 0:  # means I can get the index underneath
        neighbor_inds.append((s_row - 1, s_col))
    if s_row < (h - 1):  # means I can grab the index above
        neighbor_inds.append((s_row + 1, s_col))
    if s_col > 0:  # means I can grab to the left
        neighbor_inds.append((s_row, s_col - 1))
    if s_col < (w - 1):  # means I can always grab to the right
        neighbor_inds.append((s_row, s_col + 1))
    # corners
    if s_row < (h - 1) and s_col < (w - 1):  # means I can grab top right corner
        neighbor_inds.append((s_row + 1, s_col + 1))
    if s_row < (h - 1) and s_col > 0:  # means I can grab top left corner
        neighbor_inds.append((s_row + 1, s_col - 1))
    if s_row > 0 and s_col < (w - 1):  # means I can grab bottom right corner
        neighbor_inds.append((s_row - 1, s_col + 1))
    if s_row > 0 and s_col > 0:  # means I can grab bottom left corner
        neighbor_inds.append((s_row - 1, s_col - 1))

    flattened_indices = [(tup[0] * h + tup[1]) for tup in neighbor_inds]

    # removes all visited squares from the list
    for element in visited_list:
        if element in flattened_indices:
            flattened_indices.remove(element)

    return flattened_indices

def get_distance_to_goal(p1, p2): # (x,y) tups
    return ( (p1[0] - p2[0])**2 + (p1[1] - p2[1])**2 )**(1 / 2)

def get_dist(current_square, open_square, square_size):
    cs_row = current_square // square_size
    cs_col = current_square - (cs_row * square_size)

    os_row = open_square // square_size
    os_col = open_square - (os_row * square_size)

    return get_distance_to_goal( (cs_row, cs_col), (os_row, os_col))

def find_nearest_unvisited_square( current_square, square_size, visited_list ):
    '''
         _________
        |0   1   2|
        |3   4   5|
        |6   7   8|
         ---------
    '''
    all_nums = [i for i in range(square_size**2)]
    # removes all visited squares from the list
    for element in visited_list:
        if element in all_nums:
            all_nums.remove(element)
    # now all nums has all the unvisited squares left
    dists = [ (num, get_dist(current_square, num, square_size)) for num in all_nums]
    sorted_by_dist = sorted(dists, key=lambda tup: tup[1])  # ascending order ... sorted by closeness
    just_dists = np.asarray( [ tup[1] for tup in sorted_by_dist ] )
    indices = np.where( just_dists == just_dists.min())[0]
    grid_nums = [sorted_by_dist[i][0] for i in indices]
    return grid_nums
    # return sorted_by_dist[0][0]


def recurse_grid( current_square, visited_list, square_size, all_iters_list ):
    all_nums = [i for i in range(square_size**2)]
    if len(visited_list) > 0:
        square_distance = check_for_double_moves(current_square, visited_list[-1], square_size)
        if square_distance == 1:
            pass
        else: # meaning we skipped a square or more
            square_distance = square_distance - 1
            for sd in range(square_distance):
                visited_list.append(-1)
    visited_list.append( current_square )

    if set(all_nums).issubset(set(visited_list)): # meaning we have visited each unique square
        all_iters_list.append( len(visited_list) )
        return all_iters_list
    else:
        unvisited_adj = find_all_unvisited_adjacent_squares(current_square, square_size, visited_list)
        if len(unvisited_adj) == 0:  # meaning all adjacent squares have been visisted
            closest_unvisited_squares = find_nearest_unvisited_square( current_square, square_size, visited_list )
            for closest_unvisited_square in closest_unvisited_squares:
                old_visited = copy.deepcopy(visited_list)
                all_iters_list = recurse_grid(closest_unvisited_square, visited_list, square_size, all_iters_list)
                visited_list = copy.deepcopy(old_visited)
        else:
            for u_a in unvisited_adj:
                old_visited = copy.deepcopy(visited_list)
                all_iters_list = recurse_grid(u_a, visited_list, square_size, all_iters_list)
                visited_list = copy.deepcopy(old_visited)
    return all_iters_list


def main():
    print("Top of exhaustive 3x3 paths for proof")
    '''
     _________
    |0   1   2|
    |3   4   5|
    |6   7   8|
     ---------
    '''
    square_size = 3
    start_points = [i for i in range(square_size**2)]
    number_of_iterations = []
    for i in range(len(start_points)):
        sp = start_points[i]
        print("Starting Point: %s" % str(sp))
        empty_list, empty_iters = [], []
        number_of_iterations.append( recurse_grid(sp, empty_list, square_size, empty_iters) )

    # for iter, num_iters in enumerate(number_of_iterations):
    #     print("\nAll the iteration values for the starting position of %s" % str(iter))
    #     print(num_iters)

    for iter, num_iters in enumerate(number_of_iterations):
        print("\nAll sets of the iteration values for the starting position of %s" % str(iter))
        print(set(num_iters))

    summed = 0
    for iter, num_iters in enumerate(number_of_iterations):
        print("\nAll lengths of the iteration values for the starting position of %s" % str(iter))
        summee = len(num_iters)
        print(summee)
        summed += summee

    print("\nTotal Sum: %s" % str(summed))



    # for i, MyList in enumerate(number_of_iterations):
    #     my_dict = {i: MyList.count(i) for i in MyList}
    #     print("Dict of duplicates for starting position %s: %s" % (str(i), str(my_dict)))



if __name__=='__main__':
    main()