import json
import random

def create_data(big_message_size=10000):
    # DATA
    # Data to be written
    random_key = str(random.randint(0, 1000))
    dictionary = {
        "id": random.randint(0, 100),
        "name": "sunil",
        "department": "HR",
        "long_list": [haha for haha in range(big_message_size)],  # 80000
        random_key: "random bruv"
    }
    print("Keys: %s" % str(dictionary.keys()))
    # Serializing json
    json_object = json.dumps(dictionary).encode('utf-8')
    return json_object
    # DATA