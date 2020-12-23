import numpy as np
from filters import update_dec_filter
from calc_error import parametric_error

class Message:
    def __init__(self, agent, dst_id, p):
        self.p = p
        self.src_id = agent.get_id()
        self.dst_id = dst_id
        self.seq = agent.get_message_counter()
        self.C_i = agent.get_C_i()
        self.C_r = agent.get_C_r()
        self.y_i_vec = agent.get_y_i_vec()
        self.y_r_vec = agent.get_y_r_vec()
        self.gp_x = agent.get_gp_x()
        self.gp_y = agent.get_gp_y()
        self.gp_co = agent.get_gp_covariance()

    def send_message(self, dst_agent):
        # if dst_agent.get_last_received() >= self.seq:   # meaning this is a duplicate message and we don't want to this info
        #     return dst_agent
        dst_agent = update_dec_filter( self, dst_agent, self.p)
        dst_agent.set_param_error( parametric_error( dst_agent, self.p ) )
        dst_agent.set_last_received( self.seq )
        ## GP Recieved
        dst_agent = self.update_gp( dst_agent )
        return dst_agent

    def update_gp( self, dst_agent ):
        dst_agent.append_received_gp_x(self.gp_x)
        dst_agent.append_received_gp_y(self.gp_y)
        dst_agent.append_received_gp_cov(self.gp_co)
        return dst_agent