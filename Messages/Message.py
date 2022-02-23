import sys

class Message_Package:
    def __init__(self, sender_id, timestamp, model_id, Z, m, Lambda, Lamb_size, reduce_Lambs=False):#, known_models, querying):
        self.sender_id = sender_id
        self.timestamp = timestamp
        self.model_id = model_id
        self.Z_values = Z
        self.m_values = m
        if reduce_Lambs:
            self.Lambda = Lambda
        else:
            self.Lambda = Lambda
        self.Lamb_size = Lamb_size  # tuple of final expanded Lambda size
        self.reduced_Lambs = reduce_Lambs
        # self.known_models = known_models  # models that sender_id knows and can share
        # self.querying = querying  # models that are being queried by sender_id
        self.get_size()

    def get_size(self):
        ''' Gets the size our this message object '''
        self.bytes = self.total_size()
        self.k_bytes = self.bytes / 1024
        self.m_bytes = self.bytes / 1024**2

    def total_size(self):
        byte_counter = 0
        byte_counter += sys.getsizeof(self.sender_id)  # returns size of object in bytes
        byte_counter += sys.getsizeof(self.timestamp)
        byte_counter += sys.getsizeof(self.model_id)
        # byte_counter += sum([sys.getsizeof(km) for km in self.known_models])
        # byte_counter += sum([sys.getsizeof(q) for q in self.querying])
        byte_counter += self.get_np_size(self.Z_values)
        byte_counter += self.get_np_size(self.m_values)
        if self.reduced_Lambs:
            byte_counter += 4 * sum(len(row) for row in self.Lambda)
        else:
            byte_counter += self.get_np_size(self.Lambda)
        return byte_counter

    def get_np_size(self, np_in):
        return (np_in.size * np_in.itemsize)

    def __str__(self):
        build = []
        build.append("Message_Package:")
        build.append("Sender ID: " + str(self.sender_id))
        build.append("Sent Model: " + str(self.model_id))
        build.append("Model Timestamp: " + str(self.timestamp))
        # build.append("Sender knows models: " + str(self.known_models))
        # build.append("Sender is querying: " + str(self.querying))
        build.append("Message size: " + str(self.bytes) + " bytes")
        build.append("Message size: " + str(self.k_bytes) + " kilobytes")
        build.append("Message size: " + str(self.m_bytes) + " megabytes")
        return '\n'.join(build)