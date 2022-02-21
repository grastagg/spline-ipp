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

def get_known_models(agent):
    ''' Create known models dictionary for query feature '''
    known_models = {agent.id: agent.last_sent_timestamp}
    for key in agent.send_map.keys():
        known_models[key] = agent.send_map[key][0]  # pulls out timestamp
    return known_models

def perform_ping(agents, p):
    for i, agent in enumerate(agents):
        a_start = time.time()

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
            query = Query(agent.id, agent.query_dict[send_to])
            agents[send_to].received_queries.append(query)

        agent.running_time += (time.time() - a_start)
    return agents

def logic_send_information_between_agents(agents, sparse_models, p):
    ''' Following message sending protocol, 4 step process outlined in Lucid chart diagram '''

    # TODO: remember to reset received_pings and received_queries to [] for each agent

    ''' Step 1: Ping all neighbors (ping includes all the agents we know about with timestep '''
    agents = perform_ping(agents, p)

    ''' Step 2: Query all neighbors for updated models '''
    agents = query_neighbors(agents, p)

    # todo: continue, looks like steps 1 and 2 are working well though, we know what everyone has and what everyone is asking for


    for i, agent in enumerate(agents):
        a_start = time.time()

        ''' Memory recording variables '''
        memory_count = 0  # used to total up all bytes for the messages being sent
        agent.memory_list.append(memory_count)  # save this off just in case we don't send any messages
        agent.my_mem.append(memory_count)

        sparse_mod = sparse_models[i]
        my_timestep = time.time()  # this is the official timestep

        ''' Compare the current model to the last model for self to check for event triggering'''
        changed_enough = compare_models(agent, sparse_mod.inducing_points, sparse_mod.all_m, sparse_mod.Lambda,
                                        agent.last_sent_Z, agent.last_sent_m, agent.last_sent_Lambda, p, method='bhatta')

        if changed_enough:  # we only update this when changed_enough is True
            ''' Save off last sent information to self so we can compare for event triggering '''
            agent.last_sent_Z = sparse_mod.inducing_points
            agent.last_sent_m = sparse_mod.all_m
            agent.last_sent_Lambda = sparse_mod.Lambda
            agent.last_sent_timestamp = my_timestep

        ''' Create known models dictionary for query feature '''
        known_models = {agent.id: agent.last_sent_timestamp}  # we know about ourselves
        for key in agent.send_map.keys():
            known_models[key] = agent.send_map[key][0]  # [0] pulls out timestamp

        # This is creating a list for the current timestep that records messages sent, list of dicts
        agent.sent_record.append({})

        for ii, oa in enumerate(agents):
            if i == ii:  # skip self agent
                continue
            else:
                neighbor_bool = check_if_agents_in_neighborhood(agent.current_position, oa.current_position, p)
                if neighbor_bool:  # meaning they can pass messages to each other

                    agent.sent_record[-1][ii] = []  # add list as key to dict [ii]

                    ''' Query list '''
                    query_list = []
                    for query_key in agent.models_to_query.keys():
                        query_list.append(
                            query_key)  # this version forces us to include queries as a broadcast, not a directed message
                        # if agent.models_to_query[query_key] == ii: # meaning the current other agent is in our query list
                        #     query_list.append(query_key)
                    ''' Query list '''

                    for key in agent.send_map:
                        timestamp, send_bool = agent.send_map[key]
                        if send_bool:  # meaning agent needs to send the information
                            # print(f"Agent {i} is sending model id {key} to agent {ii} because in neighborhood and send bool true -----")
                            ''' Message_Package signature: sender_id, timestamp, model_id, Z, m, Lambda '''
                            message = Message_Package(agent.id, timestamp, key, agent.other_Z[key],
                                                      agent.other_m[key], agent.other_Lambda[key], known_models,
                                                      query_list)
                            oa.received_messages.append(message)
                            agent.sent_record[-1][ii].append(key)  # records the model sent to ii
                            if record_memory:  # if this is the first time sending the message record the bytes
                                memory_count += message.k_bytes

                    if changed_enough:  # meaning the current agent's model has changed enough to warrant sending
                        # print(f"Agent {i} is sending self to agent {ii} because changed_enough is TRUE @@@@@@@@@@@@@@@")
                        ''' Send self information to all in neighborhood each time no matter what '''
                        message = Message_Package(agent.id, my_timestep, agent.id, sparse_mod.inducing_points,
                                                  sparse_mod.all_m, sparse_mod.Lambda, known_models, query_list)
                        oa.received_messages.append(message)
                        agent.sent_record[-1][ii].append(agent.id)  # records the model sent to ii
                        if record_memory:  # if this is the first time sending the message record the bytes
                            memory_count += message.k_bytes
                            agent.my_mem[-1] = message.k_bytes
                        ''' Save off last sent information to self so we can compare for event triggering '''
                    if record_memory:
                        agent.memory_list[-1] = memory_count  # save off the agent's total memory broadcasted
                    record_memory = False  # don't record memory anymore


                else:
                    pass
                    # print(f"--- Agent {i} and Agent {ii} are not close enough to pass messages ---")
        agent.running_time += (time.time() - a_start)

    agents = update_send_maps(agents)