'''
    This file contains the parent class GP. Every other model
    inherits from this parent class. The parent member variables
    will be:
        var1:
        var2:
        ...
        varN:
'''
class GP:
    def __init__(self, p):
        self.p = p
        self.initial_position, self.initial_heading, self.current_error = None, None, None
        self.all_positions, self.all_headings, self.all_errors, self.all_times = [], [], [], []
        self.current_estimate, self.current_cov = None, None