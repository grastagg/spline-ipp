

class Message_Package:
    def __init__(self, sender_id, timestamp, model_id, Z, m, Lambda, known_models, querying):
        self.sender_id = sender_id
        self.timestamp = timestamp
        self.model_id = model_id
        self.Z_values = Z
        self.m_values = m
        self.Lambda = Lambda
        self.known_models = known_models  # models that sender_id knows and can share
        self.querying = querying  # models that are being queried by sender_id


    def __str__(self):
        build = []
        build.append("Message_Package:")
        build.append("Sender ID: " + str(self.sender_id))
        build.append("Sent Model: " + str(self.model_id))
        build.append("Model Timestamp: " + str(self.timestamp))
        build.append("Sender knows models: " + str(self.known_models))
        build.append("Sender is querying: " + str(self.querying))
        return '\n'.join(build)