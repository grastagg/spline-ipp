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
            goal_positions, agents = determine_goal_position( agents, p )
            # print("Goal Positions: %s" % str(goal_positions))
            # print("Current Positions: %s" % str(current_positions))
            # print("Current Headings: %s" % str(current_headings))
            # print("Original Headings: %s" % str(p['theta_d']))
            pid_headings = []
            counter = 0
            for c_p, g_p, c_h, pid in zip(current_positions, goal_positions, current_headings, pids):
                distance = ((c_p.real - g_p.real) ** 2 + (c_p.imag - g_p.imag) ** 2) ** (1 / 2)
                print("*-*-*-*- Distance from goal: %s" % str(distance))
                if distance < p['goal_radius']: # Here we will add the high level path planning algorithm
                    print("Switching to new Goal position for agent: %s" % str(counter))
                    p['goal_positions'][counter] = p['2nd_goal_positions'][counter]
                    g_p = p['2nd_goal_positions'][counter]
                desired_heading = GetAngleOfLineBetweenTwoComplexPoints(c_p, g_p)
                desired_heading = radians(desired_heading)
                print("Desired Heading in radians: %s" % str(desired_heading))

                pid.setpoint = desired_heading
                pid_headings.append( pid(c_h) )
                counter += 1
            print("Calculated PID Headings: %s" % str(pid_headings))
        else:
            raise Warning("--- Not valid controller method ---")

        return np.asarray(pid_headings)
    else:
        return p['theta_d']

def GetAngleOfLineBetweenTwoComplexPoints(p1, p2): # where p1 and p2 come in as complex numbers
    xDiff = p2.real - p1.real
    yDiff = p2.imag - p1.imag
    return degrees(atan2(yDiff, xDiff))