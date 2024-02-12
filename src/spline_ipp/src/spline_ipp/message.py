import sys
import time
import json
import struct
import socket
import random
# import numpy as np
import cupy as np
from scipy import sparse
from calc_error import parametric_error
from filters.filters import update_dec_filter


class JSON_Message_SGPR:
    def __init__(self, agent, sparse_mod, p):
        json_dict = {}
        json_dict["agent_id"] = agent.uuid
        json_dict["message_num"] = agent.sgpr_mess_counter
        json_dict["Z_r"] = sparse_mod.X_ur.tolist()
        json_dict["Z_i"] = sparse_mod.X_ui.tolist()
        json_dict["m_r"] = sparse_mod.m_r.tolist()
        json_dict["m_i"] = sparse_mod.m_i.tolist()
        json_dict["collapsed_Lambda"] = self.collapse_symmetric_matrix( sparse_mod.Lambda ).tolist()   # collapse and send Lambda
        json_dict["xy_position"] = agent.get_current_position_as_xy()
        json_dict["return_ip"] = agent.p['my_local_ip']

        # for j in json_dict:
        #     print(json_dict[j])

        all_bytes = self.find_dict_size(json_dict)
        self.bytes = all_bytes
        self.KB = all_bytes / 1024
        self.MB = all_bytes / 1024**2
        # print(f"\nJSON Message Creation for agent: {agent.id} -----")
        # print("Total Size in Bytes: %s" % str(self.bytes))
        # print("Total Size in Kilobytes: %s KB" % str(self.KB))
        # print("Total Size in Megabytes: %s MB" % str(self.MB))
        self.json_dict = json_dict

        self.port = p['port']
        self.ips_out = p['ips_out']

    def __str__(self):
        build = "JSON Message for SGPR"
        build += "\nAgent UUID: "
        build += str(self.json_dict["agent_id"])
        build += "\nSize in KB: "
        build += str(self.KB)
        build += "\nPort: "
        build += str(self.port)
        build += "\nip out: "
        build += str(self.ips_out)
        build += "\nCurrent xy: "
        build += str(self.json_dict['xy_position'])
        return build

    def send_msg(self, sock, msg):
        # Prefix each message with a 4-byte length (network byte order)
        msg = struct.pack('>I', len(msg)) + msg
        sock.sendall(msg)

    def recv_msg(self, sock):
        # Read message length and unpack it into an integer
        raw_msglen = self.recvall(sock, 4)
        if not raw_msglen:
            return None
        msglen = struct.unpack('>I', raw_msglen)[0]
        # Read the message data
        return self.recvall(sock, msglen)

    def recvall(self, sock, n):
        # Helper function to recv n bytes or return None if EOF is hit
        data = bytearray()
        while len(data) < n:
            packet = sock.recv(n - len(data))
            if not packet:
                return None
            data.extend(packet)
        return data

    def send_message(self):
        # print("\nIN SEND MESSAGE in message.py")
        print("\n>>>>>>>>Sending Message")
        random_key = str(random.randint(0, 1000))
        self.json_dict[random_key] = "RANDOM KEY"
        print(f">>>>>>>>Message KEYS: {self.json_dict.keys()}")
        json_object = json.dumps(self.json_dict).encode('utf-8')
        # j_out = json.loads(json_object)
        # print("JOUT: %s" % str(j_out))
        # dictionary = {
        #     "id": 2323,
        #     "name": "sunil",
        #     "depatment": "HR"
        # }
        #
        # # Serializing json
        # json_object = json.dumps(dictionary).encode('utf-8')
        for host in self.ips_out:
            try:
                s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                print(f">>>>>>>>Sending info: port: {self.port}\t send to host: {host}")
                s.connect((host, self.port))
                print("After connect")
                self.send_msg(s, json_object)

                print("After send msg")
                # s.settimeout(0.3)
                # data = s.recv(1024)#self.recv_msg(s)  # s.recv(1024)
                print("After recv")

                s.close()
                # print('>>>>>>>>Received', repr(data))
            except Exception as e:
                print(f"Exception: {str(e)}")
                continue

            # print("Sending to IP: %s" % str(host))
            # print("Before socket.socket()")
            # sock = socket.socket()
            # print(f"Before connect values: host: {host}\tport: {self.port}")
            # sock.connect((host, self.port))
            # print("Before with sock")
            # with sock:
            #     print("Before sendall")
            #     sock.sendall(json_object)
            #     print("After sendall")
        return

    def find_dict_size(self, dict):
        total_bytes = 0
        for key in dict:
            if 'numpy' in str(type(dict[key])):
                total_bytes += self.get_np_size( dict[key] )
            else:
                total_bytes += sys.getsizeof(dict[key])
            total_bytes += sys.getsizeof( key )
        return total_bytes

    def get_np_size(self, np_in):
        return (np_in.size * np_in.itemsize)

    def collapse_symmetric_matrix(self, mat):
        assert self.check_symmetric(mat)  # if not symmetric collapsing mat will be bad
        rows = np.asarray([])
        for i, row in enumerate(mat):
            rows = np.concatenate((rows, row[i:]), axis=0)
        return rows

    def expand_collapsed_symmetric(self, vector, size_):
        '''
        vector: comes in as a single row which is only one of the corners of the full symmetric matrices
        size_: tuple that shows what the full symmetric size will be after expansion
        '''
        mat = np.zeros(size_)
        counter = 0
        for i in range(size_[0]):
            for j in range(i, size_[1]): # this way we only loop through the indices we need...skip the other half
                mat[i][j] = vector[counter]
                counter += 1
        expanded = mat.transpose() + mat
        np.fill_diagonal(expanded, mat.diagonal())
        return expanded


    def check_symmetric(self, a, tol=1e-8):
        return np.all(np.abs(a - a.T) < tol)



class Message:
    def __init__(self, agent, dst_id, p):
        self.p = p
        self.src_id = agent.id
        self.dst_id = dst_id
        self.seq = agent.message_counter
        self.C_i = agent.C_i
        self.C_r = agent.C_r
        self.y_i_vec = agent.y_i_vec
        self.y_r_vec = agent.y_r_vec
        self.gp_x = agent.gp_x
        self.gp_y = agent.gp_y
        self.gp_co = agent.gp_covariance
        # if p['run_dec_gpr']:
        #     self.gp_co = np.round(agent.gp_covariance, 5)
        self.semi_gp_x = agent.semi_gp_x
        self.semi_gp_y = agent.semi_gp_y
        self.semi_gp_co = agent.semi_gp_covariance
        self.dhif_Xi_r = agent.my_Xi_r
        self.dhif_Xi_i = agent.my_Xi_i
        self.dhif_xi_r = agent.my_xi_r
        self.dhif_xi_i = agent.my_xi_i
        self.dhif_S_r = agent.my_S_r
        self.dhif_S_i = agent.my_S_i
        self.dhif_y_r = agent.my_y_r
        self.dhif_y_i = agent.my_y_i
        if self.p['after_first_time_step']:
            if p['run_dec_gpr']:
                self.gp_single_row = self.collapse_symmetric_matrix(agent.gp_covariance)
            if p['run_dec_param'] and p['run_dec_semi_exact']:
                self.semi_gp_single_row = self.collapse_symmetric_matrix(agent.semi_gp_covariance)
        # Path Planning
        self.sending_agent_path = agent.path_coords
        self.sending_agent_pos_xy = agent.get_current_position_as_xy()

    def send_message(self, dst_agent):
        # if dst_agent.get_last_received() >= self.seq:   # meaning this is a duplicate message and we don't want to this info
        #     return dst_agent
        p_bytes, sgp_bytes, gp_bytes = 0, 0, 0
        if self.p['decentralized_filter'] == 'consensus' or self.p['decentralized_filter'] == 'no_filter' or self.p['decentralized_filter'] == 'dhif':
            if self.p['decentralized_filter'] == 'dhif' and self.p['pass_dhif_later']:
                dst_agent.dhif_dict[self.src_id] = (self.dhif_Xi_r, self.dhif_Xi_i, self.dhif_xi_r, self.dhif_xi_i,
                                                    self.dhif_S_r, self.dhif_S_i, self.dhif_y_r, self.dhif_y_i)

                # ^^ creates tuple of values as entry in dict for specific agents given by their agent id, replaces old messages
                if self.p['run_dec_param']:
                    p_bytes = self.find_p_message_size()
            if self.p['after_first_time_step'] and self.p['run_dec_param'] and self.p['run_dec_semi_exact']:
                dst_agent, sgp_bytes = self.update_semi_gp(dst_agent)
        else:
            dst_agent = update_dec_filter( self, dst_agent, self.p)
            dst_agent.set_param_error( parametric_error( dst_agent.get_x_hat2_r(), dst_agent.get_x_hat2_i(), self.p ) )
            dst_agent.set_last_received( self.seq )
        ## GP Recieved
        if self.p['after_first_time_step']:
            if self.p['run_dec_gpr']:
                dst_agent, gp_bytes = self.update_gp( dst_agent )

        # Path Planning Message Portion
        if len(self.sending_agent_path) == 0:
            dst_agent.add_rec_path( self.src_id, [self.sending_agent_pos_xy] )
        else:
            dst_agent.add_rec_path(self.src_id, self.sending_agent_path)

        message_bytes = gp_bytes + p_bytes + sgp_bytes
        if self.p['counter_'] == (self.p['num_samples'] - 1):  # only prints on last time step for stdout organization
            print("Total Size of Message all 3: %s MB" % str(message_bytes / 1e6))
            print("Total Size of Message P and SGP: %s MB" % str((message_bytes-gp_bytes) / 1e6))
        return dst_agent

    def update_gp( self, dst_agent ):
        # print("Updating gp for dst agent %s" % str(dst_agent.get_id()))
        # print("Size of gp_x: %s\tgp_y: %s\tgp_cov: %s" % (str(self.gp_x.shape), str(self.gp_y.shape), str(self.gp_co.shape)))
        # x_size = sys.getsizeof(self.gp_x)
        # y_size = sys.getsizeof(self.gp_y)
        # co_size = sys.getsizeof(self.gp_co)
        # total_size = x_size + y_size + co_size
        total_size = self.get_np_size(self.gp_x) + self.get_np_size(self.gp_y) + self.get_np_size(self.gp_single_row) #+ (self.gp_y.size * self.gp_y.itemsize) + (self.gp_co.size * self.gp_co.itemsize)
        expanded_gp_co = self.expand_collapsed_symmetric( self.gp_single_row, (self.gp_x.shape[0], self.gp_x.shape[0]) )
        assert np.allclose(expanded_gp_co, self.gp_co, rtol=1e-05, atol=1e-05)
        # print("Size of gp_x: %s bytes" % str(x_size))
        # print("Size of gp_y: %s bytes" % str(y_size))
        # print("Size of gp_cov: %s bytes" % str(co_size))
        # print("Total Size of GP Portion of message: %s bytes" % str(total_size))
        dst_agent.rec_gp_x.append(self.gp_x)
        dst_agent.rec_gp_y.append(self.gp_y)
        # dst_agent.append_received_gp_cov(self.gp_co)
        dst_agent.rec_gp_covariance.append(expanded_gp_co)
        return dst_agent, total_size

    def update_semi_gp( self, dst_agent ):
        # x_size = sys.getsizeof(self.semi_gp_x)
        # y_size = sys.getsizeof(self.semi_gp_y)
        # co_size = sys.getsizeof(self.semi_gp_co)
        # total_size = x_size + y_size + co_size
        total_size = self.get_np_size(self.semi_gp_x) + self.get_np_size(self.semi_gp_y) + self.get_np_size(self.semi_gp_single_row)
        expanded_semi_gp_co = self.expand_collapsed_symmetric(self.semi_gp_single_row, (self.semi_gp_x.shape[0], self.semi_gp_x.shape[0]))
        assert np.allclose(expanded_semi_gp_co, self.semi_gp_co, rtol=1e-05, atol=1e-05)
        dst_agent.semi_rec_gp_x.append(self.semi_gp_x)
        dst_agent.semi_rec_gp_y.append(self.semi_gp_y)
        # dst_agent.append_received_semi_gp_cov(self.semi_gp_co)
        dst_agent.semi_rec_gp_covariance.append(expanded_semi_gp_co)
        return dst_agent, total_size

    def find_p_message_size(self): # total number of elements is a fixed 120
        Xi_ = self.get_np_size(self.dhif_Xi_r) + self.get_np_size(self.dhif_Xi_i)
        xi_ = self.get_np_size(self.dhif_xi_r) + self.get_np_size(self.dhif_xi_i)
        S_ = self.get_np_size(self.dhif_S_r) + self.get_np_size(self.dhif_S_i)
        y_ = self.get_np_size(self.dhif_y_r) + self.get_np_size(self.dhif_y_i)
        return (Xi_ + xi_ + S_ + y_)

    def get_np_size(self, np_in):
        return (np_in.size * np_in.itemsize)

    def collapse_symmetric_matrix(self, mat):
        assert self.check_symmetric(mat)
        rows = np.asarray([])
        for i, row in enumerate(mat):
            rows = np.concatenate((rows, row[i:]), axis=0)
        return rows

    def expand_collapsed_symmetric(self, vector, size_):
        '''
        vector: comes in as a single row which is only one of the corners of the full symmetric matrices
        size_: tuple that shows what the full symmetric size will be after expansion
        '''
        mat = np.zeros(size_)
        counter = 0
        for i in range(size_[0]):
            for j in range(i, size_[1]): # this way we only loop through the indices we need...skip the other half
                mat[i][j] = vector[counter]
                counter += 1
        expanded = mat.transpose() + mat
        np.fill_diagonal(expanded, mat.diagonal())
        return expanded


    def check_symmetric(self, a, tol=1e-8):
        return np.all(np.abs(a - a.T) < tol)



    def list_duplicates(self, seq):
        from collections import defaultdict
        tally = defaultdict(list)
        for i, item in enumerate(seq):
            tally[item].append(i)
        return ((key, locs) for key, locs in tally.items()
                if len(locs) > 1)

    # for dup in sorted(list_duplicates(source)):
    #     print(dup)
