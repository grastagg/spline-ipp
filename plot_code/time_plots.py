import numpy as np
import matplotlib.pyplot as plt


def running_mean(x, N):
    cumsum = np.cumsum(np.insert(x, 0, 0))
    return (cumsum[N:] - cumsum[:-N]) / float(N)

def time_plot():
    main_path = '/home/tannort5/repos/wind_estimation/runs/'
    # dirs_lst = ['time_sims_06', 'time_sims_07', 'time_sims_08', 'time_sims_09', 'time_sims_10',
    #             'time_sims_11', 'time_sims_12', 'time_sims_13', 'time_sims_14', 'time_sims_15']
    # dirs_lst = ['ttime_sims_01', 'ttime_sims_02', 'ttime_sims_03', 'ttime_sims_04', 'ttime_sims_05']
    dirs_lst = ['ltime_sims_01', 'ltime_sims_02', 'ltime_sims_03', 'ltime_sims_04', 'ltime_sims_05']
    file_names = ['/cent_exact_gpr_times.txt', '/cent_sgpr_times.txt', '/dec_sgpr_times.txt']

    gpr_times, sgpr_times, dsgpr_times = [], [], []

    for dirs in dirs_lst:
        gpr_full_path = main_path + dirs + file_names[0]
        sgpr_full_path = main_path + dirs + file_names[1]
        dsgpr_full_path = main_path + dirs + file_names[2]

        with open(gpr_full_path, 'r') as fs:
            gpr_time = fs.readlines()
        with open(sgpr_full_path, 'r') as fs:
            sgpr_time = fs.readlines()
        with open(dsgpr_full_path, 'r') as fs:
            dsgpr_time = fs.readlines()

        gpr_times.append([float(element.strip()) for element in gpr_time])
        sgpr_times.append([float(element.strip()) for element in sgpr_time])
        dsgpr_times.append([float(element.strip()) for element in dsgpr_time])

    print(f"GPR Times: \n{gpr_times}")
    print(f"SGPR Times: \n{sgpr_times}")
    print(f"Dec SGPR Times: \n{dsgpr_times}")

    print(f"GPR Times: {len(gpr_times)}")
    print(f"SGPR Times: {len(sgpr_times)}")
    print(f"Dec SGPR Times: {len(dsgpr_times)}")

    g_times = np.asarray( gpr_times )
    s_times = np.asarray( sgpr_times )
    ds_times = np.asarray(dsgpr_times )

    print(f"GPR Times Shape: {g_times.shape}")
    print(f"SGPR Times Shape: {s_times.shape}")
    print(f"Dec SGPR Times Shape: {ds_times.shape}")

    g_mean = g_times.mean(axis=0)
    s_mean = s_times.mean(axis=0)
    ds_mean = ds_times.mean(axis=0)

    print(f"GPR Mean Shape: {g_mean.shape}")
    print(f"SGPR Mean Shape: {s_mean.shape}")
    print(f"Dec SGPR Mean Shape: {ds_mean.shape}")

    g_mean = running_mean(g_mean, 20)
    s_mean = running_mean(s_mean, 20)
    ds_mean = running_mean(ds_mean, 20)


    plt.plot(g_mean, label="Centralized Exact GPR")
    plt.plot(s_mean, label="Centralized SGPR")
    plt.plot(ds_mean, label="Decentralized SGPR")
    plt.legend()
    plt.xlabel("Samples")
    plt.ylabel("Seconds")
    plt.title("Averaged Model Time Comparison")
    plt.show()



if __name__ == '__main__':
    time_plot()