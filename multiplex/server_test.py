#!/usr/bin/env python3
import sys
import copy
import json
import time
import socket
from threading import Thread, Lock

global dict
global listen_bool

class Listen():
    def __init__(self, port=65451, host='127.0.0.1'):
        self.HOST = host  # Standard loopback interface address (localhost)
        self.PORT = port  # Port to listen on (non-privileged ports are > 1023)

    def multi_plex(self, lock):
        global listen_bool

        while listen_bool:
            out_dict = accept_and_read(self.HOST, self.PORT)

            global dict
            lock.acquire()
            try:
                dict = copy.deepcopy(out_dict)
            finally:
                lock.release()
        return

def accept_and_read(host_, port_):
    sock = socket.socket()
    # sock.bind((host_, port_))
    sock.bind(('', port_))
    sock.listen(1)
    collect_data = []

    with sock:
        client, addr = sock.accept()
        print(f"Client: {client}")
        print(f"Addr: {addr}")
        start = time.time()
        with client, client.makefile() as clientfile:
            while True:
                data = clientfile.read(10000)
                if not data:
                    break
                collect_data.append(data)

        all_data = ''.join(collect_data)
        out_dict = json.loads(all_data)
        # d_size_mb = find_dict_size(out_dict) / 1e6
        print("dict keys: %s" % str(out_dict.keys()))
        # print("Dict size in MB: %s MB" % str(d_size_mb))
        print("Time from accept to finish: %s seconds" % str(time.time() - start))
    return out_dict


def send_last_message(host, port, dict):
    json_object = json.dumps(dict).encode('utf-8')
    sock = socket.socket()
    sock.connect((host, port))
    with sock:
        sock.sendall(json_object)
    return

def print_empty_dict(lock, host, port):
    global dict
    global listen_bool
    for i in range(20):
        print(dict.keys())
        time.sleep(1)
    lock.acquire()
    try:
        listen_bool = False
    finally:
        lock.release()
    send_last_message(host, port, dict)
    return

def get_np_size(np_in):
    return (np_in.size * np_in.itemsize)

def find_dict_size(dict):
    total_bytes = 0
    for key in dict:
        if 'numpy' in str(type(dict[key])):
            total_bytes += get_np_size( dict[key] )
        else:
            total_bytes += sys.getsizeof(dict[key])
        total_bytes += sys.getsizeof( key )
    return total_bytes

if __name__=='__main__':
    host_ = '127.0.0.1'
    port_ = 65432
    global dict
    global listen_bool
    dict = {}
    listen_bool = True

    listener = Listen( port=port_, host=host_)

    lock = Lock()

    thread = Thread(target=listener.multi_plex, args=(lock, ))
    thread.start()

    print_empty_dict(lock, host_, port_)

    thread.join()
    print("thread finished...exiting")
    print("final dict keys: %s" % str(dict.keys()))






    # while True:
    #     sock = socket.socket()
    #     sock.bind((host_, port_))
    #     sock.listen(1)
    #     collect_data = []
    #
    #     with sock:
    #         client, addr = sock.accept()
    #         # start = time.time()
    #         with client, client.makefile() as clientfile:
    #             while True:
    #                 data = clientfile.read(10000)
    #                 if not data:
    #                     break
    #                 collect_data.append(data)
    #
    #         all_data = ''.join(collect_data)
    #         dict = json.loads(all_data)
    #         # d_size_mb = find_dict_size(dict) / 1e6
    #         # print("dict keys: %s" % str(dict.keys()))
    #         # print("Dict size in MB: %s MB" % str(d_size_mb))
    #         # print("Time from accept to finish: %s seconds" % str(time.time() - start))















    # from socket import *
    #
    # collect_data = []
    # builder = ""
    # sock = socket()
    # sock.bind(('', 5000))
    # sock.listen(1)
    # with sock:
    #     client, addr = sock.accept()
    #     with client, client.makefile() as clientfile:
    #         while True:
    #             data = clientfile.read(5)
    #             if not data: break
    #             print(data)
    #             collect_data.append(data)
    #             # builder += data
    #
    # print("len: %s" % str(len(collect_data)))
    # print("type[0]: %s" % str(type(collect_data[0])))
    # # print("Built bruh: %s" % str(builder))
    # all_data = ''.join(collect_data)
    # print("all data: %s" % str(all_data))
    # dict = json.loads(all_data)
    # print("type: %s" % str(type(dict)))
    # print("dict keys: %s" % str(dict.keys()))