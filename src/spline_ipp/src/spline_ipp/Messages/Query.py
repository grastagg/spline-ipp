import sys

class Query:
    def __init__(self, sender_id, query):
        '''
            sender_id: int
            query: dictionary of desired models, where key is model and value is current timestamp of model
        '''
        self.sender_id = sender_id
        self.query = query
        self.get_size()

    def get_size(self):
        ''' Gets the size our this message object '''
        self.bytes = self.total_size()
        self.k_bytes = self.bytes / 1024
        self.m_bytes = self.bytes / 1024**2

    def total_size(self):
        byte_counter = 0
        byte_counter += sys.getsizeof(self.sender_id)  # returns size of object in bytes
        byte_counter += sum([sys.getsizeof(km) for km in self.query.keys()])  # size of keys
        byte_counter += sum([sys.getsizeof(self.query[km]) for km in self.query.keys()]) # size of values
        return byte_counter

    def get_np_size(self, np_in):
        return (np_in.size * np_in.itemsize)

    def __str__(self):
        build = []
        build.append("Query:")
        build.append("Sender ID: " + str(self.sender_id))
        build.append("Asking for models: " + str(self.query))
        build.append("Message size: " + str(self.bytes) + " bytes")
        build.append("Message size: " + str(self.k_bytes) + " kilobytes")
        build.append("Message size: " + str(self.m_bytes) + " megabytes")
        return '\n'.join(build)