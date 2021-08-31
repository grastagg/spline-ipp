import sys
import time
import numpy as np
from random import randrange
import matplotlib.pyplot as plt
from filters.dhif import dhif_main
from message import Message#, JSON_Message
from filters.filters import dec_info_filter
from filters.consensus_filter import consensus_main
from calc_error import parametric_covariance, parametric_error
from gpr.gp import decentral_update_wind_field, semi_after_consensus, single_semi, dec_super_semi_parametric

def decentralized_main( agents, r, z, p, total_messages, drop_counter, cfp ):
    model_time = time.time()
    if p['decentralized_filter'] == 'dhif' and p['pass_dhif_later']: # this is our main decentralized version
        agents = dhif_main(agents, r, z, p) # perfrom dhif locally
        # GP stuff
        for jk in range(len(agents)):
            agent = agents[jk]
            if p['run_dec_gpr']:
                agent = decentral_update_wind_field(agent, p) # calc the gp and the semi gp and do the global dhif (from messages received last time)
            agent.param_err_pre.append(agent.param_error)
            agent.non_param_err_pre.append(agent.non_param_error)
        if p['run_dec_param'] and p['run_dec_semi_exact']:
            agents = semi_after_consensus(agents, p)  # calc local semi-param model
    elif p['decentralized_filter'] == 'dhif':
        print("WE SHOULDN'T BE HERE")
        sys.exit(0)
        agents = dhif_main( agents, r, z, p )
        # GP stuff
        for jk in range(len(agents)):
            agent = agents[jk]
            agent = decentral_update_wind_field(agent, p)
            agent.append_pre_param(agent.get_param_error())
            agent.append_pre_non_param(agent.get_non_param_error())
        agents = semi_after_consensus(agents, p)  # calc local semi-param model
    elif p['decentralized_filter'] == 'consensus':
        print("WE SHOULDN'T BE HERE")
        sys.exit(0)
        all_i, all_r, all_Yi, all_Yr, cfp = consensus_main(r, z, p, cfp)
        # GP stuff
        for jk in range(len(agents)):
            agent = agents[jk]
            agent.r = r[jk]
            agent.z = z[jk]
            agent.global_x_hat2_r = all_r[jk]
            agent.global_x_hat2_i = all_i[jk]
            agent.global_Y_r = all_Yr[jk]
            agent.global_Y_i = all_Yi[jk]
            agent = decentral_update_wind_field(agent, p)
            agent.param_err_pre.append(agent.param_error)
            agent.non_param_err_pre.append(agent.non_param_error)
        agents = semi_after_consensus(agents, p)  # calc local semi-param model
    elif p['decentralized_filter'] == 'no_filter':
        print("WE SHOULDN'T BE HERE")
        sys.exit(0)
        print("begin for")
        for jk in range(len(agents)):
            agent = agents[jk]
            agent.set_position(r[jk])
            agent.set_z(z[jk])
            agent = dec_info_filter(agent, p)
            agent = decentral_update_wind_field(agent, p)
            agent = single_semi(agent, p) # run semi-parametric for local agent and get local semi-parametric model only
            agent.append_pre_param(agent.get_param_error())
            agent.append_pre_non_param(agent.get_non_param_error())
    else:
        print("WE SHOULDN'T BE HERE")
        sys.exit(0)
        print("begin for")
        for jk in range(len(agents)):
            agent = agents[jk]
            agent.set_position(r[jk])
            agent.set_z(z[jk])
            # decentralized information filter method
            agent = dec_info_filter(agent, p)
            agent = decentral_update_wind_field(agent, p)
            agent.append_pre_param(agent.get_param_error())
            agent.append_pre_non_param(agent.get_non_param_error())

    # print("Decentralized MODEL TIME: %s seconds" % str(time.time() - model_time))

    # print("\nBEFORE MESSAGES Decentralized Total Errors")
    # print('{:<23} {:<25} {:<25} {:<25}'.format("Agent", "Non-Parametric", "Semi-Parametric", "Parametric"))
    for jk in range(len(agents)):
        agent = agents[jk]
        agent.reset_received_gp()
        agent.reset_received_semi_gp()
        agent.reset_received_paths()
        agent.semi_err_pre.append(agent.semi_error)
        # print('{:<23} {:<25} {:<25} {:<25}'.format(str(jk), agent.non_param_error, agent.semi_error, agent.param_error))

    # start = time.time()
    agents, total_messages, drop_counter = create_and_send_messages(agents, total_messages, drop_counter, p) # method for message creation and passing
    # print("Time to send all messages: %s seconds" % str(time.time() - start))

    after_first_step_time = time.time()
    if p['after_first_time_step']:
        before_x, before_y, before_c = [], [], []
        for agent in agents:
            # plot_means(agent, p['counter_'], 'before')
            agent.mean_x_sum_pre.append(np.sum(agent.gp_x))
            agent.mean_y_sum_pre.append(np.sum(agent.gp_y))
            before_x.append(agent.gp_x)
            before_y.append(agent.gp_y)
            before_c.append(agent.gp_covariance)
            # cov_time = time.time()
            if p['run_dec_gpr']:
                agent.cov_intersection_update() # IMPORTANT: Turn these back on to have decentralized
            if p['run_dec_param'] and p['run_dec_semi_exact']:
                agent.semi_cov_intersection_update()
            # print("Covariance Intersection Time: %s seconds" % str(time.time()-cov_time))
        # plot_means(agents[0], p['counter_'], 'after')
        # detailed_plot(agents, before_x, before_y, before_c, p)
        agent.mean_x_sum_post.append(np.sum(agent.gp_x))
        agent.mean_y_sum_post.append(np.sum(agent.gp_y))
    # print("AFTER FIRST STEP TIME: %s seconds" % str(time.time() - after_first_step_time))

    update_time = time.time()
    if p['decentralized_filter'] == 'dhif' and p['pass_dhif_later']: # this is our novel dec dhif framework
        for iter, agent in enumerate(agents):
            agent.update_global_dhif()
    # print("Update DHIF Time: %s seconds" % str(time.time() - update_time))

    end_stuff = time.time()

    # print("\nAFTER MESSAGES Decentralized Total Errors")
    # print('{:<23} {:<25} {:<25} {:<25}'.format("Agent", "Non-Parametric", "Semi-Parametric", "Parametric"))
    for jk in range(len(agents)):
        agent = agents[jk]
        # print('{:<23} {:<25} {:<25} {:<25}'.format(str(jk), agent.non_param_error, agent.semi_error, agent.param_error))
        agent.param_err_post.append(agent.param_error)
        agent.semi_err_post.append(agent.semi_error)
        agent.non_param_err_post.append(agent.non_param_error)
        if 'numpy' in str(type(agent.gp_covariance)):
            assert np.all(agent.gp_covariance) > 0
            agent.total_cov_sums.append(np.sum(agent.gp_covariance))

            # --------------------------------------- PSD CHECK --------------------------------------------------------
            if p['run_dec_gpr']:
                if is_pos_def(agent.gp_covariance):
                    pass
                else:
                    print("!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!")
                print("Trace of Agent %s REG  gp cov: %s" % (str(agent.id), str(np.trace(agent.gp_covariance))))
            if p['run_dec_param'] and p['run_dec_semi_exact']:
                if is_pos_def(agent.semi_gp_covariance):
                    pass
                else:
                    print("!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!")
                print("Trace of Agent %s SEMI gp cov: %s" % (str(agent.id), str(np.trace(agent.semi_gp_covariance))))
            # --------------------------------------- PSD CHECK --------------------------------------------------------

            # --------------------------------------- CONSISTENCY ------------------------------------------------------
            if p['consistency_stuff']:
                agent.calc_gp_nees(semi=False)
                agent.calc_gp_nees(semi=True)
                agent.calc_abs_err_std()
                agent.semi_cov_means.append( np.mean(agent.semi_gp_covariance.diagonal()) )
                agent.gpr_cov_means.append( np.mean(agent.gp_covariance.diagonal()) )
                P_ = np.linalg.inv(agent.global_Y_i)
                agent.param_cov_means.append( np.mean(P_.diagonal()) )
                agent.p_a.append(P_.diagonal())
                if p['nb'] == p['tb']:
                    agent.p_abs_err.append( np.abs( ((p['a_r'] + 1j*p['a_i']) - (agent.global_x_hat2_r + 1j*agent.global_x_hat2_i)) ) )
                if p['nci_samples'] == p['num_samples']:
                    agent.all_global_coeff_r.append(agent.global_x_hat2_r)
                    agent.all_global_coeff_i.append(agent.global_x_hat2_i)
                    agent.all_global_P.append(P_) #  inverting it
                    agent.all_gp_x.append(agent.gp_x)
                    agent.all_gp_y.append(agent.gp_y)
                    agent.all_gp_cov.append(agent.gp_covariance)
                    agent.all_semi_x.append(agent.semi_gp_x)
                    agent.all_semi_y.append(agent.semi_gp_y)
                    agent.all_semi_cov.append(agent.semi_gp_covariance)
            # --------------------------------------- CONSISTENCY ------------------------------------------------------

        else:
            agent.total_cov_sums.append(62000)
        if p['counter_'] >= 1:
            if p['save_plots'] or p['show_plots']:
                agent.quiver_plots( agent.gp_x, agent.gp_y, agent.gp_covariance, "Non-Parametric")
                agent.quiver_plots(agent.semi_gp_x, agent.semi_gp_y, agent.semi_gp_covariance, "Semi-Parametric")
                agent.cov_heatmap(agent.gp_covariance, "Non-Parametric")
                agent.cov_heatmap(agent.semi_gp_covariance, "Semi-Parametric")
                agent.error_plot(agent.gp_x, agent.gp_y, "Non-Parametric")
                agent.error_plot(agent.semi_gp_x, agent.semi_gp_y, "Semi-Parametric")
        # update path planning obstacles
        # if p['PID']:
        #     agent.update_obstacles()
        # p['show_plots'] = False
        # p['save_plots'] = False
        # agent.quiver_plots(agent.semi_gp_x, agent.semi_gp_y, agent.semi_gp_covariance, "Semi-Parametric", cov_on=False, semi=True)
        # p['show_plots'] = False
        # p['save_plots'] = False

    # for agent in agents: # these cov values will be after message passing and consensus stuff has occurred
    #     cov_r, cov_i = parametric_covariance( agent.get_x_hat2_r(), agent.get_x_hat2_i(), agent.get_y_r(), agent.get_y_i(), p )
    #     agent.set_param_spatial_cov_r(cov_r)
    #     agent.set_param_spatial_cov_i(cov_i)
    #     _, _, _, _ = dec_super_semi_parametric(agent, p)
    # When p['counter_'] equals 1, we can grab the average total sum of the semi-covariances for all agents to
    if p['run_dec_param'] and p['run_dec_semi_exact']:
        all_traces = [np.trace(agent.semi_gp_covariance) for agent in agents]
        avg_traces = sum(all_traces) / len(all_traces)
        if avg_traces < p['cov_trace_threshold'] and p['cov_threshold_counter_'] < 0:
            p['cov_threshold_counter_'] = p['counter_']

    # agents[0].show(save_plots=True)
    # print("End stuff time: %s seconds" % str(time.time() - end_stuff))
    return agents, total_messages, drop_counter, cfp


def create_and_send_messages(agents, total_messages, drop_counter, p):
    if p['use_multiplexing'] and False:  # IMPORTANT: False here because we are not working on messages for any other model
        # if len(agents) > 1:
        #     raise Exception("Should be doing multiplexing and more than 1 agent for main thread -!-!-!-!-!-!")
        # for agent in agents:
        #     message_obj = JSON_Message(agent, p)
        #     message_obj.send_message()
        #     agent.message_counter += 1
        return agents, total_messages, drop_counter

    else:
        # messages = [Message(agents[iter], ((iter + 1) % len(agents)), p) for iter in range(len(agents))]
        messages = []
        for iter in range(len(agents)):
            for ii in range(len(agents)):
                if ii == iter:
                    continue
                else:
                    messages.append( Message(agents[ii], iter, p) )
        r_range = 100
        for message in messages:
            rand_num = randrange(r_range)
            if rand_num > p['message_drop_perc'] * r_range:
                sender_position = agents[message.src_id].get_current_position_as_xy()
                receipt_position = agents[message.dst_id].get_current_position_as_xy()
                dist = get_distance(sender_position, receipt_position)
                if dist <= p['neighbor_radius']: # meaning they are within the same neighborhood
                    agents[message.dst_id] = message.send_message(agents[message.dst_id])
                    agents[message.src_id].message_counter += 1
                    total_messages += 1
                else:
                    pass
            else:
                drop_counter += 1
        return agents, total_messages, drop_counter






def detailed_plot( agents, before_x, before_y, before_c, p ):
    title_ = "Compare mean differences between agents iteration " + str(p['counter_'])
    cur_x = agents[0].get_gp_x()
    cur_y = agents[0].get_gp_y()
    cur_c = agents[0].get_gp_covariance()
    x = [dd for dd in range(400)]
    plt.plot(x, np.abs(cur_x - before_x[0]), '.', color='black', label='X Mean Difference for Agent 0')
    plt.plot(x, np.abs(cur_x - before_x[1]), '.', color='red', label='X Mean Difference for Agent 1')
    plt.title(title_)
    plt.legend()
    plt.show()

    title_ = "Compare cov diag values for agents iteration " + str(p['counter_'])
    plt.plot(x, np.diag(before_c[0]), '.', color='black', label='Cov Value for Agent 0')
    plt.plot(x, np.diag(before_c[1]), '.', color='red', label='Cov Value for Agent 1')
    plt.title(title_)
    plt.legend()
    plt.show()

def plot_means(agent, iter, when):
        title_ = "agent.id " + str(agent.id) + ' iteration ' + str(iter) + ' ' + when
        x = [dd for dd in range(400)]
        plt.plot(x, agent.get_gp_x(), '.', color='black', label='X Mean')
        plt.plot(x, agent.get_gp_y(), '.', color='red', label='Y Mean')
        plt.title(title_)
        plt.show()

def is_pos_def(x):
    return np.all(np.linalg.eigvals(x) > 0)

def get_distance(p1, p2):
    '''
    p1: comes in as (x,y) tuple
    p2: comes in as (x,y) tuple
    return dist: returns the Euclidean distance between the two points
    '''
    return ((p1[0] - p2[0])**2 + (p1[1] - p2[1])**2)**(1 / 2)