

class Cube_Line():
    def __init__(self, start, end, length):
        self.start = start
        self.end = end
        self.length = length

    def __repr__(self):
        build = "Line Segment: \nStart: "
        build = build + str(self.start)
        build = build + " \nEnd: "
        build = build + str(self.end)
        build = build + " \nLength: "
        build = build + str(self.length) + " \n"
        return build