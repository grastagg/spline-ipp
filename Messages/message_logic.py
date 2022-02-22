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

def query_neighbors(agents, p):  # TODO remember to add in the timesteps for this case...because we need to start sending small Lambdas!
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

def send_queried_messages(agents, sparse_models, p):
    for i, ag in enumerate(agents):
        a_start = time.time()
        memory_count = 0
        s_m = sparse_models[i]
        # This is creating a list for the current timestep that records messages sent, list of dicts
        ag.sent_record.append({})


        # Group messages by model to send, and then send to appropriate agents
        sending_dict = {}  # dict where the key is the model number to send and the value is a list who to send to
        for q in ag.received_queries:
            for m in q.query:  # loop through all the models that were queried to us
                if m in sending_dict.keys():  # meaning the model is already in the sending dict we just need to add sender id
                    sending_dict[m].append(q.sender_id)
                else:
                    sending_dict[m] = [q.sender_id]
        for m in sending_dict:  # loop through each model, value is list of agent ids to send to
            ''' note that agent.other_* are dicts with keys for whose model they are and then the model as the value '''
            if m == i:  # send my own model
                ag.last_sent_Z, ag.last_sent_m, ag.last_sent_Lambda, ag.last_sent_timestamp = s_m.inducing_points, s_m.all_m, s_m.Lambda, a_start
                ag.timestep_Lambdas[a_start] = s_m.Lambda
                message = Message_Package(ag.id, a_start, ag.id, s_m.inducing_points, s_m.all_m, s_m.Lambda)
            else:
                message = Message_Package(ag.id, ag.all_timestamps[m], m, ag.other_Z[m], ag.other_m[m], ag.other_Lambda[m])
            for oa in sending_dict[m]:  # loop through all agents to send to
                agents[oa].received_messages.append(message)
                # ag.sent_record[-1][oa].append(m)  # records the model sent to oa  # TODO figure this stupid sent record out
                memory_count += message.k_bytes

        ag.memory_list.append(memory_count)
        ag.running_time += (time.time() - a_start)
    return agents

def logic_send_information_between_agents(agents, sparse_models, p):
    ''' Following message sending protocol, 4 step process outlined in Lucid chart diagram '''

    # TODO: remember to reset received_pings and received_queries to [] for each agent

    ''' Step 1: Ping all neighbors (ping includes all the agents we know about with timestep '''
    agents = perform_ping(agents, p)

    ''' Step 2: Query all neighbors for updated models '''
    agents = query_neighbors(agents, p)

    # todo: continue, looks like steps 1 and 2 are working well though, we know what everyone has and what everyone is asking for

    ''' Step 3: Loop through all queried messages and send what was queried to those who asked '''
    agents = send_queried_messages(agents, sparse_models, p)

    for agent in agents:  # resetting these for next timestep
        agent.received_pings, agent.received_queries = [], []

    for agent in agents:
        if p['counter_'] > 0:
            total_KB_per_time = sum(agent.memory_list) / len(agent.memory_list)
            # my_KB_per_time = sum(agent.my_mem) / len(agent.my_mem)
            agent.mem_per_time.append(total_KB_per_time)
            # agent.my_mem_per_time.append(my_KB_per_time)

    return agents, sparse_models