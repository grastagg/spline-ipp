import time
import json
import random
import socket


if __name__=='__main__':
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

    ClientMultiSocket = socket.socket()
    host = '127.0.0.1'
    port = 65433

    print('Waiting for connection response')
    try:
        ClientMultiSocket.connect((host, port))
    except socket.error as e:
        print(str(e))

    res = ClientMultiSocket.recv(1024)
    counter = 0
    while counter < 1:
        # Input = input('Hey there: ')
        # ClientMultiSocket.send(str.encode(Input))
        len_sent = ClientMultiSocket.send(json_object)
        print(f"LEN SEND: {len_sent}")
        res = ClientMultiSocket.recv(1024)
        print(res.decode('utf-8'))
        counter += 1
        time.sleep(1)
    ClientMultiSocket.close()