import numpy as np

def get_theta_from_controller(pids, p):
    print("\n--- Top of Get Theta From Controller --")
    if p['which_controller'] == 'PID':
        goal_positions = p['goal_positions']
        current_positions = p['y_0'][:p['num_part']]
        current_headings = p['y_0'][p['num_part']:].real
        print("Goal Positions: %s" % str(goal_positions))
        print("Current Positions: %s" % str(current_positions))
        print("Current Headings: %s" % str(current_headings))
        print("Original Headings: %s" % str(p['theta_d']))
        pid_headings = []
        for c_p, g_p, c_h, pid in zip(current_positions, goal_positions, current_headings, pids):
            desired_heading = np.angle( [c_p, g_p] ) #TODO need to get correct angle here...currently not getting correct angle
            print("Desired Heading in radians: %s" % str(desired_heading))
            pid.setpoint = desired_heading
            pid_headings.append( pid(c_h) )
        print("Calculated PID Headings: %s" % str(pid_headings))
        print("yep")
    else:
        raise Warning("--- Not valid controller method ---")

    return p['theta_d']