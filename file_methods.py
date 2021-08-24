import os
import json
import fcntl
import numpy as np


def expand_collapsed_symmetric(vector, size_):
    '''
    vector: comes in as a single row which is only one of the corners of the full symmetric matrices
    size_: tuple that shows what the full symmetric size will be after expansion
    '''
    mat = np.zeros(size_)
    counter = 0
    for i in range(size_[0]):
        for j in range(i, size_[1]):  # this way we only loop through the indices we need...skip the other half
            mat[i][j] = vector[counter]
            counter += 1
    expanded = mat.transpose() + mat
    np.fill_diagonal(expanded, mat.diagonal())
    return expanded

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
    print(f"Length of other_Z before: {len(agent.other_Z)}")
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
            agent = update_agent(agent, dict, p)
    print(f"Length of other_Z after: {len(agent.other_Z)}")
    return agent

def update_agent(agent, dict, p):
    agent_id = dict['agent_id']
    X_ur = np.asarray(dict['Z_r'])
    X_ui = np.asarray(dict['Z_i'])
    m_r = np.asarray(dict['m_r'])
    m_i = np.asarray(dict['m_i'])
    Lambda = expand_collapsed_symmetric(np.asarray(dict['collapsed_Lambda']), (m_r.shape[0], m_r.shape[0]))
    agent.other_Z[agent_id] = (X_ur + 1j * X_ui).flatten().tolist()  # send complex Z inducing points
    agent.other_m[agent_id] = (m_r + 1j * m_i).flatten().tolist()  # sends the m values computed locally
    agent.other_Lambda[agent_id] = Lambda
    return agent
