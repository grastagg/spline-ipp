import os
import time
import json
import fcntl
import struct
import socketserver

def acquireLock():
    ''' acquire exclusive lock file access '''
    locked_file_descriptor = open('lockfile.LOCK', 'w+')
    fcntl.lockf(locked_file_descriptor, fcntl.LOCK_EX)
    return locked_file_descriptor

def releaseLock(locked_file_descriptor):
    ''' release exclusive lock file access '''
    locked_file_descriptor.close()


def update_file(agent_name, dict):
    file_name = "./files/" + agent_name + ".txt"
    print(f"Updating file: {file_name}")
    str_dict = str(dict)

    lock_fd = acquireLock()
    with open(file_name, "w") as file:
        file.write(str_dict)
    releaseLock(lock_fd)
    print(f"File is updated!\n")
    return


def recv_msg(sock):
    # Read message length and unpack it into an integer
    raw_msglen = recvall(sock, 4)
    if not raw_msglen:
        return None
    msglen = struct.unpack('>I', raw_msglen)[0]
    # Read the message data
    print(f"MESSAGE LENGTH IN BYTES: {msglen + 4}")
     
    file_n = '/home/nvidia/tannort5/wind_estimation/tx2_01_server_OUT.txt'
    build = str(msglen + 4) + "\n"
    with open(file_n, "a") as myfile:
        myfile.write(build)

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
        cur_pid = os.getpid()

        data = recv_msg(self.request)

        my_json = data.decode('utf8').replace("'", '"')
        data = json.loads(my_json)
        s = json.dumps(data, indent=4, sort_keys=True)
        data_dict = json.loads(s)
        agent_id = str(data_dict['agent_id'])

        print('- ' * 20)
        print(f"\nData dict Keys: {data_dict.keys()}")
        print(f"data_dict['agent_id']: {agent_id}")

        update_file(agent_id, data_dict)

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

        return

class ForkingEchoServer(socketserver.ForkingMixIn, socketserver.TCPServer):
    pass

def start_stuff(lock=None):
    import threading

    str_file = "-----START OF NEW RUN----\n"
    file_n = '/home/nvidia/tannort5/wind_estimation/tx2_01_server_OUT.txt'
    with open(file_n, "w") as file_:
        file_.write(str_file)

    address = ('', 65425)
    server = ForkingEchoServer(address, ForkingEchoRequestHandler)
    ip, port = server.server_address  # find out what port we were given

    t = threading.Thread(target=server.serve_forever)
    t.setDaemon(True)  # don't hang on exit
    t.start()
    print('Server loop running in process:', os.getpid())
    counter = 0
    while True:#counter < 20:#True:
        time.sleep(1)
    server.socket.close()


if __name__ == '__main__':
    start_stuff()
