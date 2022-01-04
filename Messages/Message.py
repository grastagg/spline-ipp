

class Message_Package:
    def __init__(self, sender_id, timestamp, model_id, Z, m, Lambda):
        self.sender_id = sender_id
        self.timestamp = timestamp
        self.model_id = model_id
        self.Z_values = Z
        self.m_values = m
        self.Lambda = Lambda