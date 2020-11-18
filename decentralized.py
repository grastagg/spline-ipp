from message import Message
from random import randrange
from filters import dec_info_filter
from gp import decentral_update_wind_field

def decentralized_main( agents, r, z, p, total_messages, drop_counter, agent_0_param_err_pre, agent_1_param_err_pre ):
    print("\nDecentralized Total Errors")
    print('{:<23} {:<25} {:<25} {:<25}'.format("Agent", "Non-Parametric", "Semi-Parametric", "Parametric"))
    for jk in range(len(agents)):
        agent = agents[jk]
        agent.set_position(r[jk])
        agent.set_z(z[jk])

        # decentralized information filter method
        agent = dec_info_filter(agent, p)
        agent = decentral_update_wind_field(agent, p)

        print('{:<23} {:<25} {:<25} {:<25}'.format(str(jk), agent.get_non_param_error(), agent.get_semi_error(),
                                                   agent.get_param_error()))
        if jk == 0:
            agent_0_param_err_pre.append(agent.get_param_error())
        elif jk == 1:
            agent_1_param_err_pre.append(agent.get_param_error())

    messages = [Message(agents[iter], ((iter + 1) % len(agents)), p) for iter in range(len(agents))]
    r_range = 100
    for message in messages:
        rand_num = randrange(r_range)
        if rand_num > p['message_drop_perc'] * r_range:
            agents[message.dst_id] = message.send_message(agents[message.dst_id])
            agents[message.src_id].increment_message_counter()
            total_messages += 1
        else:
            drop_counter += 1

    print("\nAFTER MESSAGES Decentralized Total Errors")
    print('{:<23} {:<25} {:<25} {:<25}'.format("Agent", "Non-Parametric", "Semi-Parametric", "Parametric"))
    for jk in range(len(agents)):
        agent = agents[jk]
        print('{:<23} {:<25} {:<25} {:<25}'.format(str(jk), agent.get_non_param_error(), agent.get_semi_error(),
                                                   agent.get_param_error()))

    return agents, total_messages, drop_counter, agent_0_param_err_pre, agent_1_param_err_pre