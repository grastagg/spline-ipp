#!/usr/bin/env python

# Copyright (c) Twisted Matrix Laboratories.
# See LICENSE for details.
import json
from twisted.internet.protocol import Protocol, Factory
from twisted.internet import reactor

### Protocol Implementation

# This is just about the simplest possible protocol


class Echo(Protocol):
    def dataReceived(self, data):
        """
        As soon as any data is received, write it back.
        """
        # if data is not None:
        #     my_json = data.decode('utf-8').replace("'", '"')
        #     data = json.loads(my_json)
        #     s = json.dumps(data, indent=4, sort_keys=True)
        #     data_dict = json.loads(s)
        #
        #     # print('- ' * 20)
        #     print(f"\n<<<<<<<<Data dict Keys: {data_dict.keys()}")
        #     print(f"<<<<<<<<data_dict['agent_id']: {data_dict['agent_id']}")
        print(f"Data: {data}")
        self.transport.write(data)


def main():
    f = Factory()
    f.protocol = Echo
    reactor.listenTCP(44444, f)
    reactor.run()


if __name__ == "__main__":
    main()