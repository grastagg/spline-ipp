import numpy as np
from math import atan2,degrees,radians
from path_planning.Determine_Goal_Positions import determine_goal_position

def get_theta_from_controller(agents, pids, additive_time_step, p):
    # print("\n--- Top of Get Theta From Controller --")
    raise Exception("I don't think we should be here, we removed p['y_0'] here")
    if p['PID']:
        if p['which_controller'] == 'PID':

            for i, agent in enumerate(agents): # set current headings and positions for each agent
                agent.set_current_position( p['y_0'][:p['num_part']][i] )
                agent.set_current_heading( p['y_0'][p['num_part']:].real[i] )

            current_positions = p['y_0'][:p['num_part']]
            current_headings = p['y_0'][p['num_part']:].real
            local_goal_positions, final_goal_positions, agents = determine_goal_position( agents, p )

            pid_headings, naive_h, desired_h = [], [], [] # keep track of he respective calculated angles
            counter = 0
            # loop through each agent's info to calc the PID heading
            for c_p, g_p, c_h, pid, a in zip(current_positions, local_goal_positions, current_headings, pids, agents):
                distance = ((c_p.real - g_p.real) ** 2 + (c_p.imag - g_p.imag) ** 2) ** (1 / 2)
                # print("*-*-*-*- Distance from local goal: %s" % str(distance))
                naive_heading = GetAngleOfLineBetweenTwoComplexPoints(c_p, g_p)
                naive_heading = radians(naive_heading)
                naive_h.append(naive_heading)

                wind_x, wind_y = get_curr_pos_wind_components(a)
                if wind_x is None:
                    desired_heading = naive_heading
                else:
                    desired_heading = calc_desired_heading(wind_x, wind_y, naive_heading)
                desired_h.append(desired_heading)
                # pid.setpoint = naive_heading#desired_heading
                # pid_headings.append( pid(c_h))#, dt=1.5) )  # must do dt for deterministic purposes
                pid_headings.append(naive_heading)
                counter += 1
        else:
            raise Warning("--- Not valid controller method ---")

        return np.asarray(pid_headings)
        # return np.asarray(desired_h)
        # return np.asarray(naive_h)
    else:
        return p['theta_d']

def GetAngleOfLineBetweenTwoComplexPoints(p1, p2): # where p1 and p2 come in as complex numbers
    xDiff = p2.real - p1.real
    yDiff = p2.imag - p1.imag
    return degrees(atan2(yDiff, xDiff))

def calc_desired_heading(wind_x, wind_y, naive_heading):
    # naive heading comes in as radians, c_p is a complex number, wind_x and wind_y are floats
    magnitude = 1
    # i think this is what we want here, we need to know the magnitude of the vector of our desired
    # heading and I think using 1 is safe
    x_comp = magnitude * np.cos(naive_heading) # find the corresponding x and y components of the naive heading
    y_comp = magnitude * np.sin(naive_heading)
    final_comp_x = x_comp - wind_x
    final_comp_y = y_comp - wind_y
    # find the correct angle to now use as our heading
    angle = degrees( np.arctan( final_comp_y / final_comp_x ) )
    # ensure that we adjust the angle to the correct quadrant (couldn't think of a simpler way to do this)
    if final_comp_x >= 0 and final_comp_y >= 0: # quadrant I
        final_angle = angle
    elif final_comp_x < 0 and final_comp_y >= 0: # quadrant II
        final_angle = angle + 180
    elif final_comp_x < 0 and final_comp_y < 0: # quadrant III
        final_angle = angle - 180
    elif final_comp_x >= 0 and final_comp_y < 0: # quadrant IV
        final_angle = angle
    else:
        final_angle = angle
    return radians(final_angle) # in radians

def get_curr_pos_wind_components(agent):
    wind_meas = agent.wind_field_meas
    if len(wind_meas) == 0:
        return None, None
    if len(wind_meas.shape) > 1:
        wind_meas = wind_meas[-1]
    x_wind = wind_meas[-2]
    y_wind = wind_meas[-1]
    return x_wind, y_wind