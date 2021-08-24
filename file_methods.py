import os
import json
import fcntl

def acquireLock():
    ''' acquire exclusive lock file access '''
    locked_file_descriptor = open('lockfile.LOCK', 'w+')
    fcntl.lockf(locked_file_descriptor, fcntl.LOCK_EX)
    return locked_file_descriptor

def releaseLock(locked_file_descriptor):
    ''' release exclusive lock file access '''
    locked_file_descriptor.close()

def update_dicts_from_files(agent, p):
    print("\nChecking files...")
    directory = './files/'

    for filename in os.listdir(directory):
        if filename.endswith(".txt"):
            path = os.path.join(directory, filename)
            print(f"Looking at file: {path}")
            # Reading from file
            lock_fd = acquireLock()
            with open(path, "r") as file1:
                str_dict = file1.read()
            releaseLock(lock_fd)
            dict = json.loads(str_dict.replace("'", '"'))
            print(f"==== Dict keys: {dict.keys()} ====")
    return agent
