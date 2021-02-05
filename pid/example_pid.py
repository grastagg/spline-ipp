import math
import time
from simple_pid import PID
from random import randrange

def main():
    timesteps = 100
    initial_theta = 45 # * math.pi / 180
    desired_theta = 135 # * math.pi / 180
    print("Inital Heading in degrees: %s" % str(initial_theta))  #str(math.degrees(initial_theta)))
    print("Desired Heading in degrees: %s" % str(desired_theta)) #str(math.degrees(desired_theta)))
    pid = PID(0.1, 0.01, 0.1, setpoint=desired_theta) # setpoint is what we are telling the PID controller the goal is
    # pid.output_limits = (-5, 5) #(2*math.pi))                # bounding the output between 0 and 2pi

    current_theta = initial_theta
    start_time = time.time()
    last_time = start_time
    # for i in range(timesteps):
    while time.time() - start_time < 10:
        current_time = time.time()
        dt = current_time - last_time
        error = desired_theta - current_theta
        print("\nError: %s" % str(error))
        pid_out = pid(error)
        print("PID out: %s" % str(pid_out))
        current_theta = current_theta + pid_out
        print("Current Theta in degrees: %s" % str(current_theta)) #str(math.degrees(current_theta)))
        current_theta = get_new_position(current_theta, desired_theta)
        print("Current Theta in degrees: %s" % str(current_theta)) #str(math.degrees(current_theta)))


def get_new_position(c_deg, d_deg): #(current_theta, desired_theta):
    # c_deg = math.degrees(current_theta)
    # d_deg = math.degrees(desired_theta)
    if c_deg < d_deg:
        c_deg = c_deg - randrange(5)
    else:
        c_deg = c_deg + randrange(5)
    return c_deg






if __name__ == '__main__':
    main()