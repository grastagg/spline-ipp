

def main():
    true_temp = 72
    initial_est = 68
    est_err = 2
    meas_err = 4

    # data = [ 75, 74, 69, 75, 71, 76, 75, 75 ]
    data = [ 75, 71, 70, 74 ]
    est = initial_est

    for d in data:
        meas = d
        KG = est_err / (est_err + meas_err)
        print("Kalman Gain: %s" % str(KG))

        est = est + KG * ( meas - est )
        print("New Estimate: %s" % str(est))

        est_err = (1 - KG) * est_err
        print("New Est Error: %s" % str(est_err))

    print("True temp: %s\tEst: %s" % (str(true_temp), str(est)))

if __name__ == '__main__':
    main()