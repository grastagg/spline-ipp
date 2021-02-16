import math
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches

# --------------------------------------------- CLASSES ----------------------------------------------------------------

class potential():
    def __init__(self, gX, gY, oX, oY):
        self.gX = gX
        self.gY = gY
        self.oX = oX
        self.oY = oY
    def getParamsFromGoal(self, x, y):
        dist = math.sqrt( (x - self.gX)**2 + (y - self.gY)**2 )
        theta = math.atan2((self.gY - y), (self.gX - x)) # theta is degrees in radians
        return dist, theta
    def getParamsFromObstacles(self, x, y):
        if (len(self.oX) != 0 and len(self.oY) != 0):
            dist = []
            theta = []
            for i, j in zip(self.oX, self.oY):
                d = math.sqrt((x - i)**2 + (y - j)**2)
                t = math.atan2((j - y),(i - x))
                dist.append(d)
                theta.append(t)
            return dist, theta
        else:
            return [-1], [-1]

class robot():
    def __init__(self, x, y):
        self.x = x # robot's initial X position
        self.y = y # robot's initial Y position
    def getCurrentLocation(self):
        return self.x, self.y
    def updateLocation(self, delx, dely):
        self.x = self.x + delx
        self.y = self.y + dely

# --------------------------------------------- CLASSES ----------------------------------------------------------------
def user_input_function():
    gX = int(input("Enter X coordinate of the goal: "))
    gY = int(input("Enter Y coordinate of the goal: "))

    X = int(input("Enter X coordinate of the initial position: "))
    Y = int(input("Enter Y coordinate of the initial position: "))

    n = int(input("Enter the number of obstacles: "))
    oX = []
    oY = []
    for i in range(n):
        oX.append(int(input("X coordinate of obstacle " + str(i + 1) + ": ")))
        oY.append(int(input("Y coordinate of obstacle " + str(i + 1) + ": ")))
    rO = int(input("Enter radius of the obstacle (Assuming they're all the same) : "))
    return gX, gY, X, Y, n, oX, oY, rO

def hard_coded_params():
    gX =    90
    gY =    90
    X =     0
    Y =     0
    n =     1
    oX =    [ 25 ]  #[ 25, 60, 45 ]
    oY =    [ 25 ]  #[ 25, 50, 50 ]
    rO =    1
    return gX, gY, X, Y, n, oX, oY, rO

def get_system_params():
    rG = 0.2
    sO = 10     # Spread of the obstacle is restricted to 10 units, otherwise the robot was entering the obstacle and bouncing back.
    a = 0.001   # a & b scales down delta X and Y
    b = 0.03    # b is chosen to be significantly larger than a since we want to avoid the obstacle at all costs and take smaller steps
    return rG, sO, a, b

def main(user_input):
    if user_input:
        gX, gY, X, Y, n, oX, oY, rO = user_input_function()
    else:
        gX, gY, X, Y, n, oX, oY, rO = hard_coded_params()
    rG, sO, a, b = get_system_params()

    pot_env = potential(gX, gY, oX, oY)
    rob = robot(X, Y)

    curX, curY = rob.getCurrentLocation()
    distG, theG = pot_env.getParamsFromGoal(curX, curY)

    xPlot = []
    yPlot = []
    xPlot.append(X)
    yPlot.append(Y)

    max_iter = 10000
    iter_ = 0

    while (distG > rG and iter_ <= max_iter):
        iter_ += 1
        delX = a * (distG - rG) * (math.cos(theG))
        delY = a * (distG - rG) * (math.sin(theG))

        distO, theO = pot_env.getParamsFromObstacles(curX, curY)
        if (distO[0] != -1):
            for i, j in zip(distO, theO):
                if (i < rO):
                    delX = delX - 2.5 * (math.cos(j))
                    delY = delY - 2.5 * (math.sin(j))
                elif (i < sO + rO):
                    delX = delX - b * (sO + rO - i) * (math.cos(j))
                    delY = delY - b * (sO + rO - i) * (math.sin(j))
                    # print("\ndelX: %s\tdelY: %s" % (str(delX), str(delY)))

        rob.updateLocation(delX, delY)

        curX, curY = rob.getCurrentLocation()
        xPlot.append(curX)
        yPlot.append(curY)

        distG, theG = pot_env.getParamsFromGoal(curX, curY)

    plot_info(n, oX, oY, rO, xPlot, yPlot, a, rG, pot_env, sO, b)
    return


def plot_info(n, oX, oY, rO, xPlot, yPlot, a, rG, pot_env, sO, b):
    ax = plt.axes()
    for i in range(n):
        ax.add_patch(patches.Circle((oX[i], oY[i]), rO, hatch='/', fill=False))

    plt.plot(xPlot, yPlot)
    plt.show()

    # To print the Potential field
    X, Y = np.meshgrid(np.arange(0, 100), np.arange(0, 100))
    U, V = [], []
    for P in range(100):
        U.append([])
        V.append([])
        for j, k in zip(X[P], Y[P]):
            # print j, k
            rob = robot(j, k)
            curX, curY = rob.getCurrentLocation()
            distG, theG = pot_env.getParamsFromGoal(curX, curY)

            delX = a * (distG - rG) * (math.cos(theG))
            delY = a * (distG - rG) * (math.sin(theG))

            distO, theO = pot_env.getParamsFromObstacles(curX, curY)
            if (distO[0] != -1):
                for i, j in zip(distO, theO):
                    if (i < rO):
                        delX = delX - 2.5 * (math.cos(j))
                        delY = delY - 2.5 * (math.sin(j))
                    elif (i < sO + rO):
                        delX = delX - b * (sO + rO - i) * (math.cos(j))
                        delY = delY - b * (sO + rO - i) * (math.sin(j))

            U[P].append(delX)
            V[P].append(delY)

    U = np.array(U)
    V = np.array(V)

    plt.figure()
    Q = plt.quiver(X, Y, U, V)
    qk = plt.quiverkey(Q, 0.9, 0.9, 2, r'$2 \frac{m}{s}$', labelpos='E',
                       coordinates='figure')
    plt.plot(xPlot, yPlot)
    plt.show()

if __name__ == "__main__":
    user_input = False
    main(user_input)