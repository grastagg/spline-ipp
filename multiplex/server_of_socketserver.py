import os
import time
import json
import struct
import socketserver

def recv_msg(sock):
    # Read message length and unpack it into an integer
    raw_msglen = recvall(sock, 4)
    if not raw_msglen:
        return None
    msglen = struct.unpack('>I', raw_msglen)[0]
    # Read the message data
    return recvall(sock, msglen)

def recvall(sock, n):
    # Helper function to recv n bytes or return None if EOF is hit
    data = bytearray()
    while len(data) < n:
        packet = sock.recv(n - len(data))
        if not packet:
            return None
        data.extend(packet)
    return data

class ForkingEchoRequestHandler(socketserver.BaseRequestHandler):

    def handle(self):
        # # Echo the back to the client
        # data = self.request.recv(1024)
        # print(f"Received Data: {data}")
        # cur_pid = os.getpid()
        # # response = '%s: %s' % (cur_pid, data)
        # response = '%s: Yeah' % (cur_pid)
        # self.request.send(bytes(response, 'utf-8'))

        all_data = []
        cur_pid = os.getpid()
        response = '%s: Yeah' % (cur_pid)

        data = recv_msg(self.request)
        # print(f"\n\nMY DATA TYPE: {type(data)}")

        my_json = data.decode('utf8').replace("'", '"')
        data = json.loads(my_json)
        s = json.dumps(data, indent=4, sort_keys=True)
        data_dict = json.loads(s)

        print('- ' * 20)
        print(f"\nData dict Keys: {type(data_dict.keys())}")
        print(f"data_dict['agent_id']: {data_dict['agent_id']}")

        # print(f"data_dict['Z_r']: {type(data_dict['Z_r'])}")
        # print(f"data_dict['Z_i']: {type(data_dict['Z_i'])}")
        # print(f"data_dict['agent_id']: {type(data_dict['agent_id'])}")
        # print(f"data_dict['collapsed_Lambda']: {type(data_dict['collapsed_Lambda'])}")
        # print(f"data_dict['m_i']: {type(data_dict['m_i'])}")
        # print(f"data_dict['m_r']: {type(data_dict['m_r'])}")
        # print(f"data_dict['message_num']: {type(data_dict['message_num'])}")
        # print(f"data_dict['return_ip']: {type(data_dict['return_ip'])}")
        # print(f"data_dict['xy_position']: {type(data_dict['xy_position'])}")

       
        response = '%s: Yeah' % (cur_pid)
        self.request.send(bytes(response, 'utf-8'))

        # self.request.sendall(data)

        # while True:
        #     data = self.request.recv(1024)
        #     all_data.append(data)
        #     if not data:
        #         print(f"SERVER DATA: {all_data}")
        #         break
        #     # self.request.sendall(data)
        #     self.request.send(bytes(response, 'utf-8'))

        # conn.close()

        return

class ForkingEchoServer(socketserver.ForkingMixIn, socketserver.TCPServer):
    pass

if __name__ == '__main__':
    import socket
    import threading

    #address = ('localhost', 0) # let the kernel give us a port
    address = ('', 65431)
    server = ForkingEchoServer(address, ForkingEchoRequestHandler)
    ip, port = server.server_address # find out what port we were given

    t = threading.Thread(target=server.serve_forever)
    t.setDaemon(True) # don't hang on exit
    t.start()
    print( 'Server loop running in process:', os.getpid() )
    while True:
        time.sleep(1)
    server.socket.close()
