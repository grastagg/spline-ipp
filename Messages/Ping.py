import sys

class Ping:
    def __init__(self, sender_id, known_models):
        '''
            sender_id: int
            known_models: dictionary where models are int keys and the value is float timestamp
        '''
        self.sender_id = sender_id
        self.known_models = known_models
        self.get_size()

    def get_size(self):
        ''' Gets the size our this message object '''
        self.bytes = self.total_size()
        self.k_bytes = self.bytes / 1024
        self.m_bytes = self.bytes / 1024**2

    def total_size(self):
        byte_counter = 0
        byte_counter += sys.getsizeof(self.sender_id)  # returns size of object in bytes
        byte_counter += sum([sys.getsizeof(km) for km in self.known_models.keys()])
        byte_counter += sum([sys.getsizeof(self.known_models[km]) for km in self.known_models.keys()])
        return byte_counter

    def get_np_size(self, np_in):
        return (np_in.size * np_in.itemsize)

    def __str__(self):
        build = []
        build.append("Ping:")
        build.append("Sender ID: " + str(self.sender_id))
        build.append("Sender known models: " + str(self.known_models.keys()))
        build.append("Message size: " + str(self.bytes) + " bytes")
        build.append("Message size: " + str(self.k_bytes) + " kilobytes")
        build.append("Message size: " + str(self.m_bytes) + " megabytes")
        return '\n'.join(build)