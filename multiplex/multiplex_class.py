import sys
import time
import json
import socket
import numpy as np
from threading import Thread, Lock

class multiplexing():
    def __init__( self, port, my_ip, send_to_ips ):
        self.port = port
        self.lock = Lock()
        self.my_ip = my_ip
        self.thread = None
        self.send_to_ips = send_to_ips

    def get_thread_for_multi_plex(self, func, arg_tup):
        self.thread = Thread(target=func, args=arg_tup)
        # return self.thread

    def start_thread(self):
        self.thread.start()
    def join_thread(self):
        self.thread.join()

    def get_lock(self):
        return self.lock
    def get_thread(self):
        return self.thread