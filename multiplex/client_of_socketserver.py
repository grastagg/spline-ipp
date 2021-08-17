import os
import json
import random
import socketserver

class ForkingEchoRequestHandler(socketserver.BaseRequestHandler):

    def handle(self):
        # Echo the back to the client
        data = self.request.recv(1024)
        cur_pid = os.getpid()
        response = '%s: %s' % (cur_pid, data)
        self.request.send(bytes(response, 'utf-8')
)
        return

class ForkingEchoServer(socketserver.ForkingMixIn, socketserver.TCPServer):
    pass

if __name__ == '__main__':
    import socket
    import threading

    # DATA
    # Data to be written
    random_key = str(random.randint(0, 1000))
    dictionary = {
        "id": random.randint(0, 100),
        "name": "sunil",
        "department": "HR",
        "long_list": [haha for haha in range(10000)],  # 80000
        random_key: "random bruv"
    }
    print("Keys: %s" % str(dictionary.keys()))
    # Serializing json
    json_object = json.dumps(dictionary).encode('utf-8')
    # DATA



    #address = ('localhost', 0) # let the kernel give us a port
    ip, port = ('localhost', 65433)


    # Connect to the server
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.connect((ip, port))

    # Send the data
    message = 'Hello, world'
    print( 'Sending : "%s"' % message )
    # len_sent = s.send(bytes(message, 'utf-8'))
    len_sent = s.send(json_object)
    print(f"LEN SEND: {len_sent}")

    # Receive a response
    # response = s.recv(1024)
    response = s.recv(len_sent)
    print( 'Received: "%s"' % response )

    # Clean up
    s.close()

