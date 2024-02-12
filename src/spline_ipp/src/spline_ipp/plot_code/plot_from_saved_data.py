from cProfile import label
from dis import dis
from itertools import count
from json import load
import numpy as np
import pickle

import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams.update({'font.size': 22})

import os
# plt.rcParams['text.usetex'] = True
# from ..main import main



def plot_level_set_error(percent_correct_list,labels_list,file,title,xlable,ylable):
    plt.figure()
    for j in range(len(percent_correct_list)):
        t = np.linspace(1,len(percent_correct_list[j]),len(percent_correct_list[j]))
        plt.plot(t,percent_correct_list[j],label = labels_list[j])
    
    
    plt.legend()
    plt.title(title)
    plt.xlabel(xlable)
    plt.ylabel(ylable)
    # plt.show()
    plt.savefig(file)


def plot_level_set_versus_distance(percent_correct_list,dist_list,labels_list,file,title,xlabel,ylabel):
    plt.figure()
    for j in range(len(percent_correct_list)):
        plt.plot(dist_list[j],percent_correct_list[j],label = labels_list[j])
    
    
    plt.legend()
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    # plt.show()
    plt.savefig(file)


def compute_averages(lawn_mower,greedy,spline,save_to_file,plot_mc_runs,file_list=None):
    num_samples = 100
    greedy_f1_ave = np.zeros(num_samples)
    greedy_p_ave = np.zeros(num_samples)
    greedy_dist_ave = np.zeros(num_samples)
    lm_f1_ave = np.zeros(num_samples)
    lm_p_ave = np.zeros(num_samples)
    lm_dist_ave = np.zeros(num_samples)
    spline_f1_ave = np.zeros(num_samples)
    spline_p_ave = np.zeros(num_samples)
    spline_dist_ave = np.zeros(num_samples)
    num_runs = 100
    for i in range(num_runs):
        if greedy:
            filename = 'runs/monte_carlo/greedy/f1/' + str(100 + i)
            infile = open(filename, 'rb')
            greedy_f1 = pickle.load(infile)
            infile.close()
            greedy_f1_ave += greedy_f1

            filename = 'runs/monte_carlo/greedy/percent_correct/' + str(100 + i)
            infile = open(filename, 'rb')
            greedy_p = pickle.load(infile)
            infile.close()
            greedy_p_ave += greedy_p
            
            filename = 'runs/monte_carlo/greedy/dist/' + str(100 + i)
            infile = open(filename, 'rb')
            greedy_dist = pickle.load(infile)
            infile.close()
            greedy_dist_ave += greedy_dist
        
        if lawn_mower:
            filename = 'runs/monte_carlo/lawn_mower/f1/' + str(100 + i)
            infile = open(filename, 'rb')
            lm_f1 = pickle.load(infile)
            infile.close()


            filename = 'runs/monte_carlo/lawn_mower/percent_correct/' + str(100 + i)
            infile = open(filename, 'rb')
            lm_p = pickle.load(infile)
            infile.close()
            lm_p_ave += lm_p
            
            filename = 'runs/monte_carlo/lawn_mower/dist/' + str(100 + i)
            infile = open(filename, 'rb')
            lm_dist = pickle.load(infile)
            infile.close()
            lm_dist_ave += lm_dist

        if spline:
            filename = 'runs/monte_carlo/spline/f1/' + str(100 + i)
            infile = open(filename, 'rb')
            spline_f1 = pickle.load(infile)
            infile.close()
            spline_f1_ave += spline_f1

            filename = 'runs/monte_carlo/spline/percent_correct/' + str(100 + i)
            infile = open(filename, 'rb')
            spline_p = pickle.load(infile)
            infile.close()
            spline_p_ave += spline_p
            
            filename = 'runs/monte_carlo/spline/dist/' + str(100 + i)
            infile = open(filename, 'rb')
            spline_dist = pickle.load(infile)
            infile.close()
            spline_dist_ave += spline_dist

        # if i == 87:
        #     print(lm_f1)
        if plot_mc_runs:

            f1_list = []
            labels = []
            dist_list = []
            if greedy:
                f1_list.append(greedy_f1)
                dist_list.append(greedy_dist)
                labels.append('greedy')
            if lawn_mower:
                f1_list.append(lm_f1)
                dist_list.append(lm_dist)
                labels.append('lawn_mower')
            if spline:
                f1_list.append(spline_f1)
                dist_list.append(spline_dist)
                labels.append('spline')

        # labels = ['greedy', 'lawn_mower','spline alpha = 0.7']
        file = 'runs/LSE_plots/mc_runs/f1/run'+str(100+i) + '.png'
        # plot_level_set_error(f1_list,labels,file)
        # percent_correct_list = [greedy_p,lm_p,spline_p]
        # file = 'runs/LSE_plots/mc_runs/percent_correct/run'+str(100+i) + '.png'
        # plot_level_set_error(percent_correct_list,labels,file)
        plot_level_set_versus_distance(f1_list,dist_list,labels,file,"f1_score",'distance','f1_score')
    

    if greedy:
        greedy_f1_ave = greedy_f1_ave/num_runs
        greedy_p_ave = greedy_p_ave/num_runs
        greedy_dist_ave = greedy_dist_ave/num_runs
    
    if lawn_mower:
        lm_f1_ave = lm_f1_ave/num_runs
        lm_p_ave = lm_p_ave/num_runs
        lm_dist_ave = lm_dist_ave/num_runs
    
    if spline:
        spline_f1_ave = spline_f1_ave/num_runs
        spline_p_ave = spline_p_ave/num_runs
        spline_dist_ave = spline_dist_ave/num_runs

    
    if greedy and save_to_file:
        filename = 'runs/monte_carlo/greedy_f1_ave'
        outfile = open(filename, 'wb')
        pickle.dump(greedy_f1_ave, outfile)
        outfile.close()
        filename = 'runs/monte_carlo/greedy_percent_correct_ave'
        outfile = open(filename, 'wb')
        pickle.dump(greedy_p_ave, outfile)
        outfile.close()
        filename = 'runs/monte_carlo/greedy_dist_ave'
        outfile = open(filename, 'wb')
        pickle.dump(greedy_dist_ave, outfile)
        outfile.close()


    if lawn_mower and save_to_file:
        filename = 'runs/monte_carlo/lawn_mower_f1_ave'
        outfile = open(filename, 'wb')
        pickle.dump(lm_f1_ave, outfile)
        outfile.close()
        filename = 'runs/monte_carlo/lawn_mower_percent_correct_ave'
        outfile = open(filename, 'wb')
        pickle.dump(lm_p_ave, outfile)
        outfile.close()
        filename = 'runs/monte_carlo/lawn_mower_dist_ave'
        outfile = open(filename, 'wb')
        pickle.dump(lm_dist_ave, outfile)
        outfile.close()
    
    if spline and save_to_file:
        filename = 'runs/monte_carlo/spline_f1_ave'
        outfile = open(filename, 'wb')
        pickle.dump(spline_f1_ave, outfile)
        outfile.close()
        filename = 'runs/monte_carlo/spline_percent_correct_ave'
        outfile = open(filename, 'wb')
        pickle.dump(spline_p_ave, outfile)
        outfile.close()
        filename = 'runs/monte_carlo/spline_dist_ave'
        outfile = open(filename, 'wb')
        pickle.dump(spline_dist_ave, outfile)
        outfile.close()

def compute_average_time(file):
    for filename in os.listdir(file):
        print(filename)
        for tmp_file in os.listdir(file + filename):
            print("seed: ", tmp_file)
            infile = open(file+filename+'/'+tmp_file, 'rb')
            data = pickle.load(infile)
            print("min", np.min(data))
            print("max", np.max(data))
            print("ave", np.average(data))
            # plt.figure()
            # plt.plot(range(len(data)),data)
    # plt.show()
            
    
def compute_averages_from_files(file_list,num_samples):
    for file in file_list:
        print("loading from:",file)

        # for i in range(num_mc_runs):
        for filename in os.listdir(file):
            if os.path.isdir(file + filename) and filename != 'time':
                average = np.zeros(num_samples)
                counts = 0
                for tmp_file in os.listdir(file + filename):
                    infile = open(file+filename+'/'+tmp_file, 'rb')
                    data = pickle.load(infile)[0:num_samples]
                    if not np.any(np.isnan(data)):
                        infile.close()
                        average += data
                        counts += 1
                average /= counts
                print("count",counts)
                outfilename = file + filename + '_ave'
                outfile = open(outfilename, 'wb')
                pickle.dump(average, outfile)
                outfile.close()
                var = np.zeros(num_samples)
                for tmp_file in os.listdir(file + filename):
                    infile = open(file+filename+'/'+tmp_file, 'rb')
                    data = pickle.load(infile)[0:num_samples]
                    if not np.any(np.isnan(data)):
                        infile.close()
                        var += np.square(data - average)
                var = np.sqrt(var) /(counts - 1)
                outfilename = file + filename + '_var'
                outfile = open(outfilename, 'wb')
                pickle.dump(var, outfile)
                outfile.close()






        


def plot_from_file(file_list,labels, out_folder,plot_var = False, colormap = None):
    print("plotting to:",out_folder)
    plt_f1_v_dist,ax1 = plt.subplots()
    plt_f1_v_iter,ax2 = plt.subplots()
    plt_pc_v_dist,ax3 = plt.subplots()
    plt_pc_v_iter,ax4 = plt.subplots()
    colors = ['red','blue','green','yellow']
    var_colors = ['coral','lightblue','lightgreen','lightyellow']
    for i,file in enumerate(file_list):
        print(i)
        filename = file + '/dist_ave'
        infile = open(filename, 'rb')
        dist = pickle.load(infile)
        print(file)
        print("dist",dist[-1])
        infile.close()
        
        filename = file + '/f1_ave'
        infile = open(filename, 'rb')
        f1 = pickle.load(infile)
        infile.close()

        filename = file + '/percent_correct_ave'
        infile = open(filename, 'rb')
        pc = pickle.load(infile)
        infile.close()

        filename = file + '/f1_var'
        infile = open(filename, 'rb')
        f1_var = pickle.load(infile)
        infile.close()

        filename = file + '/percent_correct_var'
        infile = open(filename, 'rb')
        pc_var = pickle.load(infile)
        infile.close()
        iter = np.linspace(0,len(dist),len(dist))
        if plot_var:
            ax1.plot(dist,f1,label = labels[i],color = colors[i])
            ax2.plot(iter,f1,label = labels[i],color = colors[i])
            ax3.plot(dist,pc,label = labels[i],color = colors[i])
            ax4.plot(iter,pc,label = labels[i],color = colors[i])
            sigma = 2
            ax1.fill_between(dist,f1 + sigma * f1_var, f1- sigma * f1_var,color = var_colors[i],alpha = 0.5)
            ax2.fill_between(iter,f1 + sigma * f1_var, f1- sigma * f1_var,color = var_colors[i],alpha = 0.5)
            ax3.fill_between(dist,pc + sigma * pc_var, pc- sigma * pc_var,color = var_colors[i],alpha = 0.5)
            ax4.fill_between(iter,pc + sigma * pc_var, pc- sigma * pc_var,color = var_colors[i],alpha = 0.5)
        else:
            ax1.plot(dist,f1,label = labels[i],color = colors[i])
            ax2.plot(iter,f1,label = labels[i],color = colors[i])
            ax3.plot(dist,pc,label = labels[i],color = colors[i])
            ax4.plot(iter,pc,label = labels[i],color = colors[i])

    
    ax1.legend()
    ax2.legend()    
    ax3.legend()
    ax4.legend()
    ax1.set_title("f1 versus distance")
    ax2.set_title("f1 versus iteration")
    ax3.set_title("percent correct versus distance")
    ax4.set_title("percent correct versus iteration")

    ax1.set_xlabel('distance')
    ax2.set_xlabel('iteration')  
    ax3.set_xlabel('distance')
    ax4.set_xlabel('iteration')
    
    ax1.set_ylabel('f1 score')
    ax2.set_ylabel('f1 score')  
    ax3.set_ylabel('percent correct')
    ax4.set_ylabel('percent correct')

    try:
        os.mkdir(out_folder)
    except:
        pass

    plt_f1_v_dist.savefig(out_folder + '/f1_v_dist.pdf')
    plt_f1_v_iter.savefig(out_folder + '/f1_v_iter.pdf')  
    plt_pc_v_dist.savefig(out_folder + '/pc_v_dist.pdf')
    plt_pc_v_iter.savefig(out_folder + '/pc_v_iter.pdf')
    

def plot_hardware_constraints(dir):
    pos_con = [0,4]     
    v_con = [.2,.25]     
    u_con = [-1.,1.]     

    # con_bounds_list = [pos_con,v_con,u_con]
    con_bounds_list = [v_con,u_con]
    

    num_agents = 2
    # con_list = ['pos', 'v','u']
    con_list = ['Velocity','Turn Rate']
    # y_labels = [,'t']

    fig, axs = plt.subplots(2)
    for ind,con in enumerate(con_list):
        axs[ind].set_title(con)
        for i in range(num_agents):
            con_x = np.array([])
            if con == 'pos':
                con_y = np.array([])
            con_dir = dir + 'agent_' + str(i) + '/constraints/' + con + '/'
            t = 0
            for filename in os.listdir(con_dir):
                data = np.loadtxt(con_dir + filename)
                if con == 'pos':
                    con_x = np.append(con_x,data[:,0])
                    con_y = np.append(con_y,data[:,1])
                else:
                    con_x = np.append(con_x,data)
                t += 5
            
            time_plot = np.linspace(0,100,len(con_x))
            axs[ind].plot(time_plot,con_x, label = 'agent '+ str(i))
            axs[ind].plot(time_plot, con_bounds_list[ind][0] * np.ones(len(time_plot)), c = 'r')
            axs[ind].plot(time_plot, con_bounds_list[ind][1] * np.ones(len(time_plot)), c = 'r')
            if ind == 1:
                axs[ind].set(xlabel='Seconds')
                axs[ind].legend()
                axs[ind].set(ylabel=r"$rad/sec$")
            else:
                axs[ind].set(ylabel=r"$m/sec$")
    plt.show()

if __name__ == '__main__':
    # file_list = ['/home/grant/repos/magiccvs/spline-ipp/src/spline_ipp/src/spline_ipp/runs/monte_carlo/iter_50_new/spline/','/home/grant/repos/magiccvs/spline-ipp/src/spline_ipp/src/spline_ipp/runs/monte_carlo/iter_50_curve/spline/','/home/grant/repos/magiccvs/spline-ipp/src/spline_ipp/src/spline_ipp/runs/monte_carlo/iter_50/lawn_mower/']#,'runs/new_test_paper3/spline/']
    file_list = ['/home/grant/repos/magiccvs/spline-ipp/src/spline_ipp/src/spline_ipp/runs/monte_carlo/curvature_4_agents/spline/','/home/grant/repos/magiccvs/spline-ipp/src/spline_ipp/src/spline_ipp/runs/monte_carlo/curvature_4_agents/greedy/','/home/grant/repos/magiccvs/spline-ipp/src/spline_ipp/src/spline_ipp/runs/monte_carlo/curvature_4_agents/lawn_mower/']#,'runs/new_test_paper3/spline/']
    # file_list = ['/home/grant/repos/magiccvs/spline-ipp/src/spline_ipp/src/spline_ipp/runs/monte_carlo/new_paper_test/spline/','/home/grant/repos/magiccvs/spline-ipp/src/spline_ipp/src/spline_ipp/runs/temp6/spline/','/home/grant/repos/magiccvs/spline-ipp/src/spline_ipp/src/spline_ipp/runs/monte_carlo/new_paper_test/lawn_mower/']#,'runs/new_test_paper3/spline/']
    # file_list = ['/home/grant/repos/magiccvs/spline-ipp/src/spline_ipp/src/spline_ipp/runs/temp/spline/','/home/grant/repos/magiccvs/spline-ipp/src/spline_ipp/src/spline_ipp/runs/temp7/spline/']
    compute_averages_from_files(file_list,num_samples = 50)

    plot_from_file(file_list,labels=['spline','greedy','lawn_mower'],out_folder='/home/grant/repos/magiccvs/spline-ipp/src/spline_ipp/src/spline_ipp/runs/monte_carlo/plot/',plot_var= True)
    file = 'runs/monte_carlo/curvature_4_agents/spline/time/'
    compute_average_time(file)

    # dir = '/home/grant/repos/magiccvs/spline-ipp/src/spline_ipp/src/spline_ipp/runs/run_2/spline/hardware/'
    # plot_hardware_constraints(dir)
