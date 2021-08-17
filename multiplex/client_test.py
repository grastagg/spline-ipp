#!/usr/bin/env python3
import sys
import json
import random
import socket
import select

# from socket import *
import time

# Data to be written
random_key = str(random.randint(0, 1000))
dictionary = {
    "id": random.randint(0, 100),
    "name": "sunil",
    "department": "HR",
    "long_list": [haha for haha in range(10)], # 80000
    random_key: "random bruv"
}
print("Keys: %s" % str(dictionary.keys()))
# Serializing json
json_object = json.dumps(dictionary).encode('utf-8')

HOST = '127.0.0.1'  # The server's hostname or IP address
PORT = 65451        # The port used by the server
sock = socket.socket()
sock.connect((HOST, PORT))
time.sleep(1)
with sock:
    sock.sendall(json_object)

# sys.exit(0)
#
# import socket
# ip = socket.gethostbyname(socket.gethostname()) # gets local ip
# print("IP: %s" % str(ip))
#
# # Data to be written
# dictionary = {
#     "id": random.randint(0, 100),
#     "name": "sunil",
#     "depatment": "HR",
#     "long_list": [haha for haha in range(1000)]
# }
#
# # Serializing json
# json_object = json.dumps(dictionary).encode('utf-8')
# j_out = json.loads(json_object)
# # print("JOUT: %s" % str(j_out))
#
#
# # HOST = '192.168.1.7'
# HOST = '127.0.0.1'  # The server's hostname or IP address
# PORT = 65432        # The port used by the server
#
# data = 6
#
# with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
#     s.connect((HOST, PORT))
#     # s.sendall(b'Hello, world')
#     s.sendall(json_object)
#     data = s.recv(1024)
#
#     # ready = select.select([s], [], [], 1)
#     # if ready[0]:
#     #     print("asdfasdfasdfads")
#     #     data = s.recv(4096)
#
#     # while True:
#     #     data = s.recv(1024)
#     #     if not data:
#     #         break
#
# print('Received', repr(data))