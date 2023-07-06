import time
import os
import pickle
import warnings
import numpy as np

import matplotlib.pyplot as plt


from termcolor import colored
warnings.filterwarnings("ignore")
from spline_ipp.efficient_agent import create_agents
from spline_ipp.utils import get_params, adjust_params
from spline_ipp.Messages.message_logic import logic_send_information_between_agents
from spline_ipp.sparse.dec_sgpr_main import decent_sparse_gpr_main, send_information_between_agents, \
    decentralized_predictions, SGPR_re_clustering_check

from spline_ipp.plot_code.visualize import plot_path_planning_level_sets

from spline_ipp.support_methods.main_support import print_details, \
    position_calculations, determine_sig_rad, create_GP_models, \
    perform_path_planning, update_agents_path_planning, save_measurements, \
    special_determine_sig_rad, estimate_Lambda_change_threshold, \
    estimate_Bhatta_distance_threshold, initialize_path_planners,get_total_dist_traveled

import pickle

from spline_ipp.level_set_estimation.gaussian_plume import gaussianPlume

from spline_ipp.level_set_estimation.level_set_estimation_main import initialize_level_sets,update_level_sets

import rospy
from std_msgs.msg import String

global take_measurement
take_measurement = False
global replan_splines
replan_splines = True

def measurement_callback(data):
    global take_measurement
    take_measurement = True

def replan_spline_callback(data):
    global replan_splines
    replan_splines = True

def main(p):
    print_details(p)


    ''' Lists to store various values below '''
    all_r, all_z = [],[]


    ''' Initialize Agents and their Dirs '''
    agents = create_agents(p)
    # p, agents = add_agent_dirs(p, agents)


    ''' Create lists of models for the number of agents we are using, each agent has their own model '''
    sparse_models= create_GP_models(agents, p)




    ''' Calculate length scale circle of significance radius '''
    significance_factor, length_scale, sigma_f, p['sig_radius'] = determine_sig_rad(p)
    p['low_sig_rad'] = special_determine_sig_rad(p['low_sig_factor'], p['length_scale'], p['sigma_f'])  #(sig_factor, length_scale, sig_f)
    p['Lambda_change_threshold'] = estimate_Lambda_change_threshold(p['low_sig_factor'], p['low_sig_rad'], p)
    p['agent_send_trigger'] = estimate_Bhatta_distance_threshold(p['low_sig_factor'], p['low_sig_rad'], p)



    print(f"Loop {p['t_span'].shape[0]} Times")


    #create level set estimators
    level_set_estimators = initialize_level_sets(p)

    #initialize path planners
    path_planner,theta_in = initialize_path_planners(agents,p) #TODO change the path planners to all have instances of the controller so we can talk to the robots...


    theta_in = np.zeros(p["num_part"])
    velocity_in = np.zeros(p["num_part"])#spline_path_planner.v_lower_limit*np.ones(p["num_part"])
    plot_index = 0

    MSE_plot = []
    previous_r = []
   
    dist_list = []
    dist_traveled = 0

    path_planning_time_list = []
    
    global take_measurement
    global replan_splines

    measurement_subscriber = rospy.Subscriber("turtlebot_0/measurement_timer", String, measurement_callback)
    spline_subscriber = rospy.Subscriber("turtlebot_0/spline_timer", String, replan_spline_callback)
    
    print("!!!!!!!!!!!PATH PLANNER", p['path_planner'])




    for i in range(p['num_iterations']):

        print(colored('\n---Iteration value: {0} ---'.format(i), 'cyan', attrs=['bold']))


        ''' ------------------------------ Spline IPP --------------------------------------------- '''
        time_since_last_measurement = time.time()
        time_since_last_plot = time.time()
        path_planning_time = 0
        measurment_timer = 0
        
        # while (time.time() - time_since_last_measurement) - path_planning_time < p['time_step_measurement']:
        # while measurment_timer < p['time_step_measurement']:
            # print("MEASUREMENT TIME", time.time() - time_since_last_measurement)
            # print("MEASUREMENT TIME", (time.time() - time_since_last_measurement) - path_planning_time)

            # print("MEASUREMENT TIME", measurment_timer)
        take_measurement = False
        while not take_measurement:

            measurment_timer_start = time.time()
            if i == 0:
                #TODO replace with ROS
                if (p['is_hardware_test']):
                    p, r, z, theta = position_calculations(p, theta_in, velocity_in, agents=agents)
                else:
                    p, r, z, theta = position_calculations(p, theta_in, velocity_in)

                previous_r = r
            
                measurment_timer += time.time() - measurment_timer_start
                # print("p['y_0']", p['y_0'])
                take_measurement = True
            else:
                measurment_timer += time.time() - measurment_timer_start
                start = time.time()
                #TODO figure out how to get current spline time (whether that is a message from the controller or keeping a timer in the class)
                #TODO maybe we can store that in the agents... they'll be getting constant feedback with position measurements and we can just
                #     give them the spline's passed time too...
                if p['path_planner'] == 'lawn_mower' or p['path_planner'] == 'greedy':
                    # print("doing path planning")
                    theta_in, velocity_in, agents = perform_path_planning(agents, path_planner, sparse_models, theta_in, p) 
                if replan_splines:
                    print("test position", p['y_0'])
                    theta_in, velocity_in, agents = perform_path_planning(agents, path_planner, sparse_models, theta_in, p) 
                    replan_splines = False
                path_planning_time = time.time() - start
                # print("PATH PLANNING TIME", path_planning_time)
                measurment_timer_start = time.time()
                
                #TODO replace with ROS
                if (p['is_hardware_test']):
                    p, r, z, theta = position_calculations(p, theta_in, velocity_in, agents=agents)
                else:
                    p, r, z, theta = position_calculations(p, theta_in, velocity_in)
                path_planning_time_list.append(path_planning_time)
                dist_traveled += get_total_dist_traveled(previous_r,r,p)
                previous_r = r
                for g,agent in enumerate(agents):
                    agent.past_path.append(r[2*g:2*g+2])
                measurment_timer += time.time() - measurment_timer_start
                # print("measurement timer:",measurment_timer)


            measurment_timer_start = time.time()
            if i == p['num_iterations'] - 1 and p['plot_path_planner_live'] and plot_index == 0 and not p['ground_truth_run']:
            # if p['plot_path_planner_live'] and time.time () - time_since_last_plot > p['time_step_plot']:
                time_since_last_plot = time.time()
                file = p['plot_path_planner_dir'] + str(p['random_seed']) + ".png"
                print("saving image to " + file)
                plot_path_planning_level_sets(level_set_estimators[0], path_planner, agents, p, file)
                plot_index += 1

            ''' Update all agent positions and path planning info '''
            agents = update_agents_path_planning(agents, r, z, theta, p)
            measurment_timer += time.time() - measurment_timer_start

        if p['ground_truth_run']:
            ''' Save off measurements/calculations '''
            all_r, all_z, p['measurements'] = save_measurements(r, z, all_r, all_z)
        else:

            dist_list.append(dist_traveled)

            ''' Update all agent positions and path planning info '''
            tmp_time = time.time()
            agents = update_agents_path_planning(agents, r, z, theta, p)
            print("update_agents_path_planning time:", time.time() - tmp_time)




            ''' ------------------------------ SPARSE ----------------------------------------------- '''
            tmp_time = time.time()
            agents = decent_sparse_gpr_main(agents, sparse_models, p)
            print("decent_sparse_gpr_main time:", time.time() - tmp_time)

            # print("measurments 0:", len(sparse_models[0].X))
            # print("measurments 1:", sparse_models[1].y)

            ''' ---- Send Inducing Point Distribution and Dec Predictions for SPARSE ONLY ---- '''
            tmp_time = time.time()
            agents, sparse_models = logic_send_information_between_agents(agents, sparse_models, p)
            agents, sparse_models = decentralized_predictions(agents, sparse_models, p)
            agents, sparse_models = SGPR_re_clustering_check(agents, sparse_models, p)
            print("message passing time:", time.time() - tmp_time)

            # print("Elapse Time for ALL Estimations: %s" % str(time.time() - start))
            p['after_first_time_step'] = True
            p['counter_'] += 1


            tmp_time = time.time()
            level_set_estimators = update_level_sets(sparse_models,level_set_estimators)
            print("update_level_sets time:", time.time() - tmp_time)


        ''' END OF FOR LOOP FOR TIME STEPS '''
    if p['ground_truth_run']:
        all_r = np.array(all_r)
        print(all_r)
        all_z = np.array(all_z)
        fileName = p['runs_dir'] + p['run_directory_name'] + '/hardware/ground_truth_X.txt'
        np.savetxt(fileName, all_r)
        fileName = p['runs_dir'] + p['run_directory_name'] + '/hardware/ground_truth_z.txt'
        np.savetxt(fileName, all_z)


    #Save measurements, inducing points FIGURE THIS OUT!!!!
    else:
        for agent,sparse in zip(agents,sparse_models):
            fileName = p['runs_dir'] + p['run_directory_name'] + '/hardware/agent_' + str(agent.id) + '/measurements/'  'X.txt'
            np.savetxt(fileName, sparse.X)
            fileName = p['runs_dir'] + p['run_directory_name'] + '/hardware/agent_' + str(agent.id) + '/measurements/'  'z.txt'
            np.savetxt(fileName, sparse.y)
            fileName = p['runs_dir'] + p['run_directory_name'] + '/hardware/agent_' + str(agent.id) + '/inducing_points/'  'X.txt'
            np.savetxt(fileName, sparse.inducing_points)
            fileName = p['runs_dir'] + p['run_directory_name'] + '/hardware/agent_' + str(agent.id) + '/inducing_points/'  'm.txt'
            np.savetxt(fileName, sparse.all_m)
        
    # print(dist_list)
    "Grant's MSE plotting"
    # tmp = np.linspace(0,len(path_planning_time_list),len(path_planning_time_list))
    # plt.plot(tmp,path_planning_time_list)
    # plt.show()
    if p['save_LSE_hist']:
        if p['lawn_mower']:
            filename = p['runs_dir'] + p['run_directory_name'] + '/lawn_mower/f1/' + str(p['random_seed'])
            outfile = open(filename, 'wb')
            print("level_set_estimators[0].f1_score_history",len(level_set_estimators[0].f1_score_history))
            pickle.dump(level_set_estimators[0].f1_score_history, outfile)
            outfile.close()
            filename = p['runs_dir'] +  p['run_directory_name'] + '/lawn_mower/percent_correct/' + str(p['random_seed'])
            outfile = open(filename, 'wb')
            pickle.dump(level_set_estimators[0].percent_correct_history, outfile)
            outfile.close()
            filename = p['runs_dir'] +  p['run_directory_name'] + '/lawn_mower/dist/' + str(p['random_seed'])
            outfile = open(filename, 'wb')
            pickle.dump(dist_list, outfile)
            outfile.close()
        elif p['greedy']:   
            filename = p['runs_dir'] +  p['run_directory_name'] + '/greedy/f1/' + str(p['random_seed'])
            outfile = open(filename, 'wb')
            pickle.dump(level_set_estimators[0].f1_score_history, outfile)
            outfile.close()
            filename = p['runs_dir'] +  p['run_directory_name'] + '/greedy/percent_correct/' + str(p['random_seed'])
            outfile = open(filename, 'wb')
            pickle.dump(level_set_estimators[0].percent_correct_history, outfile)
            outfile.close()
            filename = p['runs_dir'] +  p['run_directory_name'] + '/greedy/dist/' + str(p['random_seed'])
            outfile = open(filename, 'wb')
            pickle.dump(dist_list, outfile)
            outfile.close()
        elif p['spline_ipp']:
            filename = p['runs_dir'] + p['run_directory_name'] + '/spline/f1/' + str(p['random_seed'])
            outfile = open(filename, 'wb')
            pickle.dump(level_set_estimators[0].f1_score_history, outfile)
            outfile.close()
            filename = p['runs_dir'] + p['run_directory_name'] + '/spline/percent_correct/' + str(p['random_seed'])
            outfile = open(filename, 'wb')
            pickle.dump(level_set_estimators[0].percent_correct_history, outfile)
            outfile.close()
            filename = p['runs_dir'] + p['run_directory_name'] + '/spline/dist/' + str(p['random_seed'])
            outfile = open(filename, 'wb')
            pickle.dump(dist_list, outfile)
            outfile.close()
    
    return

if __name__ == '__main__':
    p = get_params()
    p = adjust_params(p)
