import time
import numpy as np
from models import GP
from ode import get_beta_wrapper


'''
    Exact_GP is a centralized model that inherits from the parent class GP
'''
class Exact_GP(GP):
    def __init__(self, name, kernel_func, p):
        super().__init__(name, kernel_func, p)

    def run(self):
        start = time.time()
        estimates, cov = self.Exact_GP_Calculation()

        ''' Record/Store values pertinent to the model computations '''
        self.trace = np.trace(cov)
        self.all_traces.append(self.trace)
        self.all_times.append((time.time() - start))
        return


    def update_variables(self, curr_position, curr_heading):
        '''
            Assigns the position and heading member variables to current values
            and appends the current position and heading to a list that stores all of them
            No return
        '''
        ''' Update position and heading '''
        self.current_position = curr_position
        self.current_heading = curr_heading
        self.all_positions.append(curr_position)
        self.all_headings.append(curr_heading)

        ''' Update/add measured values at current position '''
        f = get_beta_wrapper(self.current_position, self.p['boundary'], self.p)
        self.current_measurement = f
        self.all_measurements.append(f)

        # TODO: Make sure that we split up the centralized positions and measurements to
        # TODO: multiple different entries since we can do a GP with 2 agents on the first iter