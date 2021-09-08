import numpy as np
import matplotlib.pyplot as plt

def hard_plot():
    server_01_file = '/home/tannort5/repos/wind_estimation/files/1_tx2/1_server.txt'
    out_01_file = '/home/tannort5/repos/wind_estimation/files/1_tx2/1_out.txt'
    server_02_file = '/home/tannort5/repos/wind_estimation/files/2_tx2/2_server.txt'
    out_02_file = '/home/tannort5/repos/wind_estimation/files/2_tx2/2_out.txt'

    with open(server_01_file, 'r') as fs:
        server_01 = fs.readlines()
    with open(server_02_file, 'r') as fs:
        server_02 = fs.readlines()
    # with open(out_01_file, 'r') as fs:
    #     out_01 = fs.readlines()
    # with open(out_02_file, 'r') as fs:
    #     out_02 = fs.readlines()


    server_01 = [float(element.strip()) for element in server_01]
    server_02 = [float(element.strip()) for element in server_02]

    server_01 = [ element for i, element in enumerate(server_01) if i < 1000 ]
    server_02 = [ element for i, element in enumerate(server_02) if i < 1000 ]

    print(f"Server 01: {server_01}")
    print(f"Server 02: {server_02}")

    MB_server_01 = [byte / 1024**2 for byte in server_01]
    MB_server_02 = [byte / 1024**2 for byte in server_02]

    # fig, ax = plt.subplots()
    # ax.set_aspect(3 / 3)
    plt.figure(figsize=(8,4.5), dpi=80)

    # plt.plot(MB_server_01, label="Tx2 01")
    plt.plot(MB_server_02, label="Tx2 Agent 2")
    # plt.legend()
    plt.xlabel("Messages Received", fontsize=14)
    plt.ylabel("Megabytes", fontsize=14)
    plt.title("Received Message Sizes in MB", fontsize=18)
    plt.show()

    MB_sum_01 = sum(MB_server_01)
    MB_sum_02 = sum(MB_server_02)
    print(f"MB sum 01: {MB_sum_01}\nMB sum 02: {MB_sum_02}")


if __name__ == '__main__':
    hard_plot()