from data_creation import create_data









if __name__ == "__main__":
    json_object = create_data()

    # echo_server.py
    import socket

    host = ''  # Symbolic name meaning all available interfaces
    port = 65437  # Arbitrary non-privileged port
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.bind((host, port))
    s.listen(1)
    conn, addr = s.accept()
    print('Connected by', addr)
    all_data = []
    while True:
        data = conn.recv(1024)
        all_data.append(data)
        if not data:
            print(f"SERVER DATA: {all_data}")
            break
        conn.sendall(data)

    conn.close()