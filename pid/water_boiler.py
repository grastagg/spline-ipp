import time
import matplotlib.pyplot as plt
from simple_pid import PID


class ThetaChanger:
    """
    Simple simulation of a water boiler which can heat up water
    and where the heat dissipates slowly over time
    """

    def __init__(self):
        self.heading = 45

    def update(self, theta_change, dt):
        if theta_change > 0:
            # boiler can only produce heat, not cold
            self.heading += 1 * theta_change * dt
        else:
            self.heading -= 1 * theta_change * dt
        # some heat dissipation
        self.heading -= 0.02 * dt
        return self.heading
    # def update(self, boiler_power, dt):
    #     if boiler_power > 0:
    #         # boiler can only produce heat, not cold
    #         self.water_temp += 1 * boiler_power * dt
    #
    #     # some heat dissipation
    #     self.water_temp -= 0.02 * dt
    #     return self.water_temp


if __name__ == '__main__':
    theta_changer = ThetaChanger()
    start_theta = theta_changer.heading

    desired_theta = 90
    current_theta = desired_theta
    pid = PID(10, 0.01, 0.1, setpoint=desired_theta)
    # pid.output_limits = (-20, 20)

    start_time = time.time()
    last_time = start_time

    # keep track of values for plotting
    setpoint, y, x = [], [], []

    while time.time() - start_time < 5:
        current_time = time.time()
        dt = current_time - last_time

        print("\nCurrent Theta: %s" % str(current_theta))
        power = pid(current_theta)
        print("Power: %s" % str(power))
        # water_temp = boiler.update(power, dt)
        current_theta = theta_changer.update(power, dt)

        x += [current_time - start_time]
        y += [current_theta]
        setpoint += [pid.setpoint]

        if current_time - start_time > 1:
            pid.setpoint = 135

        last_time = current_time

    plt.plot(x, y, label='measured')
    plt.plot(x, setpoint, label='target')
    plt.xlabel('time')
    plt.ylabel('angle')
    plt.legend()
    plt.show()