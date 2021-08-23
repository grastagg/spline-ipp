import time
import struct
import socket
from data_creation import create_data


def send_msg(sock, msg):
    # Prefix each message with a 4-byte length (network byte order)
    msg = struct.pack('>I', len(msg)) + msg
    sock.sendall(msg)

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


if __name__ == "__main__":
    json_object = create_data(big_message_size=8)

    # echo_client.py
    import socket

    # host = socket.gethostname()
    # Use this when on desktop
    # host = '192.168.1.130' #'10.32.114.106' #'192.168.1.130'
    # port = 65440  # The same port as used by the server

    # Use this when on tx2
    host = '192.168.1.178'
    port = 65441

    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    # print("Before connect")
    s.connect((host, port))
    # print("Connected..")
    # s.sendall(b'Hello, world')
    # print("Before send message")
    send_msg(s, json_object)
    # print("After send message")
    # data = recv_msg(s)  #s.recv(1024)
    data = s.recv(1024)
    # print("After data")
    s.close()
    print('Received', repr(data))
