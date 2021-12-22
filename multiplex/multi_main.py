from message import JSON_Message_SGPR
from file_methods import update_dicts_from_files

def multiplexing_option(agents, sparse_models, my_file_size, p):
    global received_dict
    if len(agents) > 1:
        raise Exception("Should NOT be doing multiplexing with more than 1 agent -!-!-!-!-!-!")
    for i, agent in enumerate(agents):
        sparse_mod = sparse_models[i]
        message_obj = JSON_Message_SGPR(agent, sparse_mod, p)  # create JSON object of message info for sgpr
        my_file_size.append(message_obj.MB)
        # print(f"Created Message Object: \n{message_obj}")
        message_obj.send_message()
        agent.message_counter += 1
        agent = update_dicts_from_files(agent, p)
    return agents, sparse_models, my_file_size