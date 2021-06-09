import sys
import copy
import time
import random
import numpy as np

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


def recurse_grid( current_square, visited_list, square_size, max_iter, random_option, the_max):#all_iters_list ):
    all_nums = [i for i in range(square_size**2)]
    if len(visited_list) > 0:

        # corner check
        non_ones = [val for val in visited_list if val != -1]
        start_np = np.asarray(all_nums).reshape(square_size, square_size)
        corners = start_np[[0, 0, -1, -1], [0, -1, 0, -1]]
        if current_square in corners and len(non_ones) < (len(all_nums) - 4):
            return max_iter
        # non_ones = [val for val in visited_list if val != -1]
        # if len(non_ones) < (len(all_nums) - 4): # meaning we should not have reached any corners yet
        #     start_np = np.asarray(all_nums).reshape(square_size, square_size)
        #     corners = start_np[[0, 0, -1, -1], [0, -1, 0, -1]]
        #     for c in corners:
        #         if c in non_ones: # if we have reached a corner prematurely then we return 0
        #             return 0
        # corner check

        square_distance = check_for_double_moves(current_square, visited_list[-1], square_size)
        if square_distance == 1:
            pass
        else: # meaning we skipped a square or more
            square_distance = square_distance - 1
            for sd in range(square_distance):
                visited_list.append(-1)
    visited_list.append( current_square )

    if set(all_nums).issubset(set(visited_list)): # meaning we have visited each unique square
        # all_iters_list.append( len(visited_list) )
        # return all_iters_list
        temp_len = len(visited_list)
        if temp_len > the_max:
            print(temp_len)
            print(visited_list)
        if temp_len > max_iter:
            return temp_len
        else:
            return max_iter
    else:
        unvisited_adj = find_all_unvisited_adjacent_squares(current_square, square_size, visited_list)
        if len(unvisited_adj) == 0:  # meaning all adjacent squares have been visisted
            closest_unvisited_squares = find_nearest_unvisited_square( current_square, square_size, visited_list )
            if random_option:
                rand_close_square = random.choice(closest_unvisited_squares)
                max_iter = recurse_grid(rand_close_square, visited_list, square_size, max_iter, random_option, the_max)
            else:
                for closest_unvisited_square in closest_unvisited_squares:
                    old_visited = copy.deepcopy(visited_list)
                    # all_iters_list = recurse_grid(closest_unvisited_square, visited_list, square_size, max_iter)#all_iters_list)
                    max_iter = recurse_grid(closest_unvisited_square, visited_list, square_size, max_iter, random_option, the_max)
                    visited_list = copy.deepcopy(old_visited)
        else:
            if random_option:
                random_unvisited = random.choice(unvisited_adj)
                max_iter = recurse_grid(random_unvisited, visited_list, square_size, max_iter, random_option, the_max)
            else:
                for u_a in unvisited_adj:
                    old_visited = copy.deepcopy(visited_list)
                    # all_iters_list = recurse_grid(u_a, visited_list, square_size, max_iter)#all_iters_list)
                    max_iter = recurse_grid(u_a, visited_list, square_size, max_iter, random_option, the_max)
                    visited_list = copy.deepcopy(old_visited)
    return max_iter #all_iters_list


def main():
    print("Top of randomized paths for proof")
    '''
     _________
    |0   1   2|
    |3   4   5|
    |6   7   8|
     ---------
    '''
    square_size = 5
    start_points = [i for i in range(square_size ** 2)]

    start_np = np.asarray(start_points).reshape(square_size, square_size)
    corners = start_np[[0, 0, -1, -1], [0, -1, 0, -1]]
    cornerless = [sp for sp in start_points if sp not in corners]
    print("corners: %s" % str(corners))
    print("cornerless: %s" % str(cornerless))

    # cornerless = start_points

    the_max = 37
    random_option = False
    number_of_iterations = []
    max_iters = []
    for i in range(len(cornerless)):#range(len(start_points)):
        # sp = start_points[i]
        sp = cornerless[i]
        print("Starting Point: %s" % str(sp))
        sys.stdout.flush()
        empty_list, empty_iters = [], []
        # number_of_iterations.append( recurse_grid(sp, empty_list, square_size, empty_iters) )
        the_max = recurse_grid(sp, empty_list, square_size, 0, random_option, the_max)
        print("The max for ^ was: %s" % str(the_max))
        max_iters.append( the_max )

    for i, mi in enumerate(max_iters):
        print("Max iter for starting position %s was: %s" % (str(i), str(mi)))

    return 0

    # for iter, num_iters in enumerate(number_of_iterations):
    #     print("\nAll the iteration values for the starting position of %s" % str(iter))
    #     print(num_iters)
    #
    # for iter, num_iters in enumerate(number_of_iterations):
    #     print("\nAll sets of the iteration values for the starting position of %s" % str(iter))
    #     print(set(num_iters))
    #
    # summed = 0
    # for iter, num_iters in enumerate(number_of_iterations):
    #     print("\nAll lengths of the iteration values for the starting position of %s" % str(iter))
    #     summee = len(num_iters)
    #     print(summee)
    #     summed += summee
    #
    # print("\nTotal Sum: %s" % str(summed))
    #
    # for i, MyList in enumerate(number_of_iterations):
    #     my_dict = {i: MyList.count(i) for i in MyList}
    #     print("Dict of duplicates for starting position %s: %s" % (str(i), str(my_dict)))

    square_size = 3
    start_points = [i for i in range(square_size ** 2)]
    start_np = np.asarray( start_points ).reshape(square_size, square_size)
    corners = start_np[[0, 0, -1, -1], [0, -1, 0, -1]]
    cornerless = [sp for sp in start_points if sp not in corners]
    print("corners: %s" % str(corners))
    print("cornerless: %s" % str(cornerless))
    total_iterations = 1000000 # should be huge
    random_option = True
    max_val = 0
    for i in range(total_iterations):

        sp = random.choice(start_points)
        # sp = random.choice(cornerless)
        # sp = start_points[i]
        # print("Starting Point: %s" % str(sp))
        sys.stdout.flush()
        empty_list, empty_iters = [], []
        # number_of_iterations.append( recurse_grid(sp, empty_list, square_size, empty_iters) )
        the_max = recurse_grid(sp, empty_list, square_size, 0, random_option, max_val)
        # print("\nThe max was: %s" % str(the_max))
        if the_max > max_val:
            max_val = the_max
            print("new max %s from starting point: %s" % (str(max_val), str(sp)))

    print("Final max: %s" % str(max_val))

if __name__=='__main__':
    start = time.time()
    main()
    print("Time for main to complete: %s" % str(time.time()-start))