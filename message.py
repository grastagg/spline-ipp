import numpy as np

class Message:
    def __init__(self, seq, C_i, C_r, y_i, y_r, gp_x, gp_y, gp_co):
        self.seq = seq
        self.C_i = C_i
        self.C_r = C_r
        self.y_i = y_i
        self.y_r = y_r
        self.gp_x = gp_x
        self.gp_y = gp_y
        self.gp_co = gp_co

    def send_message(self, recieving_agent):



        return recieving_agent