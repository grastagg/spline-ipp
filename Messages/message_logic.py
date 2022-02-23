import time
import copy
import numpy as np
from Messages.Ping import Ping
from Messages.Query import Query
from Messages.Message import Message_Package
from calc_error import non_parametric_error
from plot_code.visualize import wind_var_plot
from plot_code.visualize import plot_3d_agents_message_passing
from clustering.cluster_positions import cluster_past_positions
from metrics.bhatta import multivariate_bhattacharyya_gaussian_distance
from sparse.dec_sgpr_main import compare_models, update_send_maps, check_if_agents_in_neighborhood

# def get_known_models(agent):
#     ''' Create known models dictionary for query feature '''
#     known_models = {agent.id: agent.last_sent_timestamp}
#     for key in agent.send_map.keys():
#         known_models[key] = agent.send_map[key][0]  # pulls out timestamp
#     return known_models

def get_known_models(agent):
    ''' Create known models dictionary for query feature '''
    known_models = {agent.id: agent.last_sent_timestamp}
    for key in agent.all_timestamps.keys():  # model_id is the key, value is max timestamp known to us
        known_models[key] = agent.all_timestamps[key]  # pulls out timestamp
    return known_models

def perform_ping(agents, p):
    for i, agent in enumerate(agents):
        a_start = time.time()

        if agent.clustered_last_timestep:  # meaning we just re-clustered last time step so this is following protocol #?
            agent.last_sent_timestamp = a_start  # we do this so we can get them to query us, we tell them we have a newer model to send out
        ping = Ping(agent.id, get_known_models(agent))
        for ii, oa in enumerate(agents):  # loop through all other agents try to ping them
            if i == ii:  # ourselves
                continue
            neighbor_bool = check_if_agents_in_neighborhood(agent.current_position, oa.current_position, p)
            if neighbor_bool:  # meaning they can pass messages to each other
                oa.received_pings.append(ping)  # this is the ping actually being sent

        agent.running_time += (time.time() - a_start)
    return agents

def query_neighbors(agents, p):
    for i, agent in enumerate(agents):
        a_start = time.time()

        models_I_know = get_known_models(agent)
        keys_I_know = models_I_know.keys()

        duplicate_catcher = []
        agent.query_dict = {}  # key is who to query from, and value is which model we want
        # Determine models to query from pings
        for ping in agent.received_pings:  # loop through received pings
            ''' Check for unknown and new models '''
            keys_they_know = ping.known_models.keys()
            diff_list = list(set(keys_they_know).difference(keys_I_know))  # has to be in this order to get the keys they know about that I don't
            same_list = list(set(keys_I_know).intersection(keys_they_know))
            newer_list = [same_key for same_key in same_list if ping.known_models[same_key] > models_I_know[same_key]]
            query_list = diff_list + newer_list

            final_query_list = list(set(query_list).difference(duplicate_catcher))  # this makes sure we don't request the same model more than once
            for entry in final_query_list:
                if ping.sender_id in agent.query_dict:  # meaning we are already querying ping.sender_id for something
                    agent.query_dict[ping.sender_id].append(entry)
                else:
                    agent.query_dict[ping.sender_id] = [entry]
                duplicate_catcher.append(entry)

        for send_to in agent.query_dict.keys():
            q_dict = {}  # model as key and timestamp is value
            q_list = agent.query_dict[send_to]
            for q_model in q_list:
                if q_model in agent.all_timestamps.keys():  # meaning we have received or know about this model
                    q_dict[q_model] = agent.all_timestamps[q_model]  # puts the timestep we knew about the model at
                else:  # we have never seen this model so we need everything from the person sending to us
                    q_dict[q_model] = 0  # putting 0 they will know to send everything so there is no 0 timestamp
            query = Query(agent.id, q_dict)
            agents[send_to].received_queries.append(query)

        agent.running_time += (time.time() - a_start)
    return agents

def send_queried_messages(agents, sparse_models, p):
    for i, ag in enumerate(agents):
        a_start = time.time()
        memory_count = 0
        s_m = sparse_models[i]
        # This is creating a list for the current timestep that records messages sent, list of dicts
        ag.sent_record.append({})

        for q in ag.received_queries:
            for m in q.query:  # loop through all the models that were queried to us, m are the keys, m are models
                their_timestamp = q.query[m]
                if m == i:  # send my own model
                    ag.last_sent_Z, ag.last_sent_m, ag.last_sent_Lambda, ag.last_sent_timestamp = s_m.inducing_points, s_m.all_m, s_m.Lambda, a_start
                    ag.timestep_Lambdas[a_start] = s_m.Lambda  # record this lambda being sent
                    timestamp = a_start
                    i_points, m_preds, Lamb = s_m.inducing_points, s_m.all_m, s_m.Lambda
                    if their_timestamp == 0:
                        their_Lambda = None
                    else:
                        their_Lambda = ag.timestep_Lambdas[their_timestamp]
                else:
                    timestamp = ag.all_timestamps[m]  # agent records which timestamp they have for model m
                    i_points, m_preds, Lamb = ag.other_Z[m], ag.other_m[m], ag.other_Lambda[m]
                    if their_timestamp == 0:
                        their_Lambda = None
                    else:
                        if their_timestamp in ag.other_timestep_Lambdas[m].keys():  # meaning we have a copy of the Lambda that they have right now
                            their_Lambda = ag.other_timestep_Lambdas[m][their_timestamp]
                        else:  # we don't know which Lambda they currently have because we won't have a perfect record of their Lambda history for model m
                            their_Lambda = None

                L_size = Lamb.shape

                ''' Reduction of Lambda if True or efficient covariance matrix collapse if False '''
                if p['reduce_Lambdas'] and type(their_Lambda) is np.ndarray:
                    if Lamb.shape[0] < their_Lambda.shape[0]:  # this case happens if for some reason we get a smaller number of inducing points later
                        Lamb = efficient_cov(Lamb)  # just screw it and send it efficiently
                        reduce_bool = False
                    else:
                        Lamb = reduce_Lambdas(Lamb, their_Lambda, p)
                        reduce_bool = True
                else:  # if their_Lambda is None or reduce Lambda off then we are just doing (m^2 + m) / 2
                    Lamb = efficient_cov(Lamb)  # either way we make it an efficient matrix
                    reduce_bool = False

                message = Message_Package(ag.id, timestamp, m, i_points, m_preds, Lamb, L_size, reduce_bool)

                agents[q.sender_id].received_messages.append(message)
                memory_count += message.k_bytes

        # # Group messages by model to send, and then send to appropriate agents
        # sending_dict = {}  # dict where the key is the model number to send and the value is a list who to send to
        # for q in ag.received_queries:
        #     for m in q.query:  # loop through all the models that were queried to us
        #         if m in sending_dict.keys():  # meaning the model is already in the sending dict we just need to add sender id
        #             sending_dict[m].append((q.sender_id, q.query[m]))
        #         else:
        #             sending_dict[m] = [(q.sender_id, q.query[m])]
        # for m in sending_dict:  # loop through each model, value is list of agent ids to send to
        #     ''' note that agent.other_* are dicts with keys for whose model they are and then the model as the value '''
        #     their_timestamp = sending_dict[m][1]  # grabs the timestamp they sent us
        #     if m == i:  # send my own model
        #         ag.last_sent_Z, ag.last_sent_m, ag.last_sent_Lambda, ag.last_sent_timestamp = s_m.inducing_points, s_m.all_m, s_m.Lambda, a_start
        #         ag.timestep_Lambdas[a_start] = s_m.Lambda
        #         timestamp = a_start
        #         i_points, m_preds, Lamb = s_m.inducing_points, s_m.all_m, s_m.Lambda
        #     else:
        #         timestamp = ag.all_timestamps[m]
        #         i_points, m_preds, Lamb = ag.other_Z[m], ag.other_m[m], ag.other_Lambda[m]
        #
        #     if p['reduce_Lambdas']:
        #         Lamb = reduce_Lambdas(Lamb, ag, p)
        #     message = Message_Package(ag.id, timestamp, m, i_points, m_preds, Lamb, p['reduce_Lambdas'])
        #
        #     for oa in sending_dict[m]:  # loop through all agents to send to
        #         agents[oa[0]].received_messages.append(message)
        #         # ag.sent_record[-1][oa].append(m)  # records the model sent to oa  # TODO figure this stupid sent record out
        #         memory_count += message.k_bytes

        ag.memory_list.append(memory_count)
        ag.running_time += (time.time() - a_start)
    return agents

def check_symmetric(a, tol=1e-8):
    return np.all(np.abs(a - a.T) < tol)

# def expand_collapsed_symmetric(vector, size_):
#     '''
#     vector: comes in as a single row which is only one of the corners of the full symmetric matrices
#     size_: tuple that shows what the full symmetric size will be after expansion
#     '''
#     mat = np.zeros(size_)
#     counter = 0
#     for i in range(size_[0]):
#         for j in range(i, size_[1]): # this way we only loop through the indices we need...skip the other half
#             mat[i][j] = vector[counter]
#             counter += 1
#     expanded = mat.transpose() + mat
#     np.fill_diagonal(expanded, mat.diagonal())
#     return expanded
def expand_collapsed_symmetric(vector, size_):
    '''
        vector: comes in as a single np.array row vector which is upper triangular of the full symmetric matrix
        size_: tuple that shows what the full symmetric size will be after expansion
    '''
    X = np.zeros(size_)
    X[np.triu_indices(X.shape[0], k=0)] = vector
    X = X + X.T - np.diag(np.diag(X))
    return X

def efficient_cov(Lambda):
    ''' Creates upper triangular matrix but comes out as single row np.array '''
    return Lambda[np.triu_indices(Lambda.shape[0], k=0)]

# def efficient_cov(Lambda):
#     assert check_symmetric(Lambda)
#     rows = np.asarray([])
#     for i, row in enumerate(Lambda):
#         rows = np.concatenate((rows, row[i:]), axis=0)
#     return rows

def reduce_Lambdas(Lambda, their_Lambda, p):
    '''
        We will reduce the size of our message by only sending parts of Lambda that are
        significantly different from the 'their_Lambda' variable that the other agent
        already has. The trick is to somehow send the numbers that need to be changed
        without having to send the same amount as if we just did efficient covariance
        reduction. How can I send this encoded message such that the receiver knows which
        ones to keep and which to replace with what I sent while keeping indexing correct
        without just sending the same amount of memory, essentially we need a system to
        encode the indexes that have changed (or not changed) such that the other agent
        can do the replacement real fast....I was hoping writing all this stuff out
        would help me figure out what to do.
    '''
    # Because of an if statement in the code that called this function, we know Lambda.shape[0] >= their_Lambda.shape[0]
    sub_matrix = Lambda[0:their_Lambda.shape[0], 0:their_Lambda.shape[0]]
    diff = np.abs(sub_matrix - their_Lambda)

    ''' Determine which elements of their Lambda they can keep '''
    send_lst = []
    for i, row in enumerate(diff):
        below = np.count_nonzero(row <= p['Lambda_change_threshold'])  # count how many entries in the row are smaller
        if below == row.shape[0]:  # meaning that all entries in the row are below the threshold change value
            send_lst.append( [] )  # don't send anything because the agent on the other end can keep what they have
        else:
            send_lst.append( smallify_row(Lambda[i], (i+1)) )
            ''' ^^ the agent on the other end should replace their row with this one after un-smallifying it '''

    ''' Send added rows from our bigger Lambda, they'll need all of them because they haven't ever seen them '''
    shape_diff = Lambda.shape[0] - their_Lambda.shape[0]
    for i in range(shape_diff):
        idx = (shape_diff - i)
        send_lst.append( smallify_row( Lambda[-idx], (Lambda.shape[0] - idx + 1) ) )
    return send_lst

def smallify_row(row, num):
    '''
        cuts the row off at the last important value so we don't have to send the symmetric pieces
        row comes in as np.array and we return list of reduced values
        num comes in as the number of how many we want from that row
    '''
    return [row[iter] for iter in range(num)]

def un_smallify_row(row, num):
    '''
        row comes in as a list and we have to add on the symmetric values and return the row as a np.array
        num comes in as the number of how many elements we want the final row to have
    '''
    return np.array([ row[iter % len(row)] for iter in range(num) ])

def expand_Lambdas(Lambda_in, final_size, og_Lambda, p):
    '''
        Lambda_in comes in as a list of lists where each row (if not empty list) is first half of symmetric final row
        final_size comes in as a tuple describing what the size of the final Lambda matrix will be
        returns np.array of 2D matrix of the final Lambda
    '''
    final_L = []
    for i, row in enumerate(Lambda_in):
        if len(row) == 0:  # meaning we just keep what was there from og Lambda
            final_L.append(smallify_row( og_Lambda[i], (i+1) ) ) # grabs correct row from original Lambda
        else:  # the receiving agent needs to replace its og_Lambda with what was sent to us
            final_L.append(row)
    ''' Build a full matrix that will hold lower triangular values and 0 everywhere else (upper not including diag) '''
    lower_tri = []
    for iter, row in enumerate(final_L):
        lower_tri.append([])
        for i in range(final_size[0]):  # loop through the 1D of final mat size
            if i < len(row):
                lower_tri[iter].append(row[i])
            else:
                lower_tri[iter].append(0)
    low_tri = np.array(lower_tri)
    upper = low_tri.T
    efficient_upper = efficient_cov(upper)
    return expand_collapsed_symmetric(efficient_upper, final_size)

def update_agents_from_messages(agents, p):
    for agent in agents:
        for message in agent.received_messages:  # loop through each received message
            if agent.id == message.model_id:
                raise Exception("An agent received their own model in a message, we shouldn't be querying for our own model")
            was_Lambda_reduced = message.reduced_Lambs
            agent.other_Z[message.model_id] = message.Z_values
            agent.other_m[message.model_id] = message.m_values
            agent.all_timestamps[message.model_id] = message.timestamp
            ''' Expand Lambda if it was reduced '''
            if was_Lambda_reduced:
                agent.other_Lambda[message.model_id] = expand_Lambdas(message.Lambda, message.Lamb_size, agent.other_Lambda[message.model_id], p)
            else:
                agent.other_Lambda[message.model_id] = expand_collapsed_symmetric(message.Lambda, message.Lamb_size)
            ''' Add each lambda as a dict in the dict of other timestamp lambdas, it is dict of dicts '''
            if message.model_id in agent.other_timestep_Lambdas.keys():  # meaning we have this in our dict already
                agent.other_timestep_Lambdas[message.model_id][message.timestamp] = agent.other_Lambda[message.model_id]
            else:
                agent.other_timestep_Lambdas[message.model_id] = {message.timestamp: agent.other_Lambda[message.model_id]}

    return agents



def logic_send_information_between_agents(agents, sparse_models, p):
    ''' Following message sending protocol, 4 step process outlined in Lucid chart diagram '''

    ''' Step 1: Ping all neighbors (ping includes all the agents we know about with timestep '''
    agents = perform_ping(agents, p)

    ''' Step 2: Query all neighbors for updated models '''
    agents = query_neighbors(agents, p)

    ''' Step 3: Loop through all queried messages and send what was queried to those who asked '''
    agents = send_queried_messages(agents, sparse_models, p)

    ''' Update all the dictionaries with updated model information from messages '''
    agents = update_agents_from_messages(agents, p)

    ''' Reset lists that need to be empty '''
    for agent in agents:  # resetting these for next timestep
        agent.received_pings, agent.received_queries, agent.received_messages = [], [], []

    for agent in agents:
        if p['counter_'] > 0:
            total_KB_per_time = sum(agent.memory_list) / len(agent.memory_list)
            # my_KB_per_time = sum(agent.my_mem) / len(agent.my_mem)
            agent.mem_per_time.append(total_KB_per_time)
            # agent.my_mem_per_time.append(my_KB_per_time)

    return agents, sparse_models