import numpy as np
from dhif import dhif_main
from message import Message
from random import randrange
from filters import dec_info_filter
from gp import decentral_update_wind_field

def decentralized_main( agents, r, z, p, total_messages, drop_counter ):
    if p['dhif']:
        print("\nDHIF Approximation")
        agents = dhif_main( agents, r, z, p )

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
        agent.append_pre_param(agent.get_param_error())
        agent.append_pre_non_param(agent.get_non_param_error())

    for agent in agents:
        agent.reset_received_gp()
    # messages = [Message(agents[iter], ((iter + 1) % len(agents)), p) for iter in range(len(agents))]
    messages = [Message(agents[iter], ((iter + 1) % len(agents)), p) for iter in range(len(agents))]
    # messages = []
    # for iter in range(len(agents)):
    #     for ii in range(len(agents)):
    #         if ii == iter:
    #             continue
    #         else:
    #             messages.append( Message(agents[ii], iter, p) )
    r_range = 100
    for message in messages:
        rand_num = randrange(r_range)
        if rand_num > p['message_drop_perc'] * r_range:
            agents[message.dst_id] = message.send_message(agents[message.dst_id])
            agents[message.src_id].increment_message_counter()
            total_messages += 1
        else:
            drop_counter += 1
    if p['after_first_time_step']:
        for agent in agents:
            agent.cov_intersection_update()

    print("\nAFTER MESSAGES Decentralized Total Errors")
    print('{:<23} {:<25} {:<25} {:<25}'.format("Agent", "Non-Parametric", "Semi-Parametric", "Parametric"))
    for jk in range(len(agents)):
        agent = agents[jk]
        print('{:<23} {:<25} {:<25} {:<25}'.format(str(jk), agent.get_non_param_error(), agent.get_semi_error(),
                                                   agent.get_param_error()))
    for agent in agents:
        agent.append_post_param(agent.get_param_error())
        agent.append_post_non_param(agent.get_non_param_error())
        if 'numpy' in str(type(agent.get_gp_covariance())):
            assert np.all(agent.get_gp_covariance()) > 0
            agent.total_cov_sums.append( np.sum(agent.get_gp_covariance()) )
        else:
            agent.total_cov_sums.append( 62000 )
    return agents, total_messages, drop_counter
