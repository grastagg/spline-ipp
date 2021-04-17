import numpy as np
from math import atan2,degrees,radians
from path_planning.Determine_Goal_Positions import determine_goal_position

def get_theta_from_controller(agents, pids, p):
    # print("\n--- Top of Get Theta From Controller --")
    if p['PID']:
        if p['which_controller'] == 'PID':

            for i, agent in enumerate(agents):
                agent.set_current_position( p['y_0'][:p['num_part']][i] )
                agent.set_current_heading( p['y_0'][p['num_part']:].real[i] )

            current_positions = p['y_0'][:p['num_part']]
            current_headings = p['y_0'][p['num_part']:].real
            local_goal_positions, final_goal_positions, agents = determine_goal_position( agents, p )

            pid_headings, desired_h = [], []
            counter = 0
            for c_p, g_p, c_h, pid in zip(current_positions, local_goal_positions, current_headings, pids):
                distance = ((c_p.real - g_p.real) ** 2 + (c_p.imag - g_p.imag) ** 2) ** (1 / 2)
                print("*-*-*-*- Distance from local goal: %s" % str(distance))
                desired_heading = GetAngleOfLineBetweenTwoComplexPoints(c_p, g_p)
                desired_heading = radians(desired_heading)
                desired_h.append(desired_heading)
                # print("Desired Heading in radians: %s" % str(desired_heading))
                pid.setpoint = desired_heading
                pid_headings.append( pid(c_h) )
                counter += 1
            # print("Calculated PID Headings: %s" % str(pid_headings))
        else:
            raise Warning("--- Not valid controller method ---")
        # path = p['runs_dir'] + p['run_name'] + '/PIDS.txt'
        # dd = str([degrees(x) for x in desired_h])
        # var = "Desired heading: " + dd + "\tPID Headings: " + str([degrees(x) for x in pid_headings]) + "\n"
        # with open(path, 'a') as file:
        #     file.write(var)
        # print("PID HEADINGS:")
        # for pd in pid_headings:
        #     print(degrees(pd))
        return np.asarray(pid_headings)
        # return np.asarray(desired_h)
    else:
        return p['theta_d']

def GetAngleOfLineBetweenTwoComplexPoints(p1, p2): # where p1 and p2 come in as complex numbers
    xDiff = p2.real - p1.real
    yDiff = p2.imag - p1.imag
    return degrees(atan2(yDiff, xDiff))