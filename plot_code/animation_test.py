from numpy import random
import matplotlib.pyplot as plt
from matplotlib import animation


def a_main():
    Writer = animation.writers['ffmpeg']
    writer = Writer(fps=20, metadata=dict(artist='Me'), bitrate=1800)

    fig = plt.figure()
    ax1 = plt.axes(xlim=(0, 11), ylim=(0,100))
    # line, = ax1.plot([], [], lw=2)
    plt.xlabel('Time Steps')
    plt.ylabel('Error')

    num = 3
    plotlays, plotcols = [num], ["black","red","blue"]
    lines = []
    for index in range(num):
        lobj = ax1.plot([],[],lw=2)[0]
        lines.append(lobj)


    def init():
        for line in lines:
            line.set_data([],[])
        return lines

    x1,y1 = [],[]
    x2,y2 = [],[]
    x3,y3 = [],[]

    # fake data
    frame_num = 10
    # gps_data = [-104 - (4 * random.rand(2, frame_num)), 31 + (3 * random.rand(2, frame_num))]
    p_err = [90, 80, 70, 60, 50, 40, 30, 20, 15, 10]
    n_err = [80, 85, 95, 70, 65, 55, 44, 33, 22, 11]
    s_err = [80, 70, 60, 50, 40, 30, 20, 12, 5, 1]
    x_s = []

    def animate(i):
        x_s.append(i)
        y1.append(p_err[i])
        y2.append(n_err[i])
        y3.append(s_err[i])

        xlist = [x_s, x_s, x_s]
        ylist = [y1, y2, y3]

        #for index in range(0,1):
        for lnum,line in enumerate(lines):
            line.set_data(xlist[lnum], ylist[lnum]) # set data for each line separately.

        return lines

    # call the animator.  blit=True means only re-draw the parts that have changed.
    anim = animation.FuncAnimation(fig, animate, init_func=init,
                                   frames=frame_num, interval=10, blit=True)


    anim.save('/Users/tannernorton/Documents/byu/masters/thesis/repos/wind_estimation/images/videos/animation.mp4', writer=writer)


if __name__ == '__main__':
    a_main()