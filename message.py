import numpy as np

class Message:
    def __init__(self, seq, info_x, info_y, gp_x, gp_y, gp_co):
        self.seq = seq
        self.info_x = info_x
        self.info_y = info_y
        self.gp_x = gp_x
        self.gp_y = gp_y
        self.gp_co = gp_co