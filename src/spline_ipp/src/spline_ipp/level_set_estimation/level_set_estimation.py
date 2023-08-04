import numpy as np
import matplotlib.pyplot as plt

# from utils import get_spaced_X_Y
# from spline_ipp.utils import get_spaced_X_Y
import gpflow
import tensorflow as tf

class level_sets:
    def __init__(self,P,agent_id):
        self.p = P
        self.id = agent_id

        self.threshold = self.p['lse_threshold']
        self.beta = self.p['lse_beta']
        self.epsilon = self.p['lse_epsilon']


        if not self.p['is_hardware_test']:
            self.ground_truth = self.get_ground_truth_level_sets()
        else:
            self.ground_truth = self.get_ground_truth_from_saved_data()

        # self.level_set = np.zeros
        self.level_set = 0.5 * np.ones((self.p['n_2'],self.p['n_2']))

        # self.plot_level_sets(self.ground_truth)

        self.f1_score_history = []
        self.percent_correct_history = []
        self.percent_incorrect_history = []
        self.recall_history = []

    def get_ground_truth_level_sets(self):
        return self.p['test_point_beta']>self.threshold

    def get_ground_truth_from_saved_data(self):
        filename = '/home/grant/repos/magiccvs/spline-ipp/src/spline_ipp/src/spline_ipp/runs/test_runs/hardware/ground_truth_level_set.txt'
        ground_truth = np.loadtxt(filename)
        self.plot_level_sets(ground_truth)

        return ground_truth

    def get_level_sets(self,sparse_model):
        mean = np.array(sparse_model.dec_means).reshape((self.p['n_2'],self.p['n_2']))
        std_dev = np.sqrt(sparse_model.dec_cov.diagonal().reshape((self.p['n_2'],self.p['n_2'])))
        lower = mean + self.beta * std_dev
        upper = mean - self.beta * std_dev
        is_lower = lower < (self.threshold * np.ones((self.p['n_2'],self.p['n_2'])) + self.epsilon)
        is_upper = upper > (self.threshold * np.ones((self.p['n_2'],self.p['n_2'])) - self.epsilon)

        level_set = 0.5 * np.ones((self.p['n_2'],self.p['n_2']))

        for i in range(self.p['n_2']):
            for j in range(self.p['n_2']):
                if is_upper[i,j]:
                    level_set[i,j] = 1
                elif is_lower[i,j]:
                    level_set[i,j] = 0

        self.level_set = level_set

        # self.get_f1_score()
        
        per_correct,per_incorrect = self.get_percent_correctly_classified()
        self.percent_correct_history.append(per_correct)
        self.percent_incorrect_history.append(per_incorrect)

        f1_score = self.get_f1_score()
        self.f1_score_history.append(f1_score)
        recall = self.get_recall()
        self.recall_history.append(recall)





    def plot_level_sets(self,level_sets,file=None):
        [X, Y] = get_spaced_X_Y(self.p)
        fig, ax = plt.subplots()
        ax.set_aspect('equal', adjustable='box')
        plt_level_sets = np.array(level_sets).reshape((self.p['n_2'],self.p['n_2']))
        c = plt.pcolormesh(X, Y, plt_level_sets,vmin = 0, vmax= 1, cmap= 'PiYG')
        plt.colorbar(c)
        print("TEST")
        if file is None:
            plt.show(block = True)
        else:
            plt.savefig(file)
    def get_recall(self):
        ground_truth = self.ground_truth.reshape((self.p['n_2'],self.p['n_2']))
        true_positive = 0
        false_positive = 0
        false_negative = 0
        all_positive = 0
        for i in range(self.p['n_2']):
            for j in range(self.p['n_2']):
                if ground_truth[i,j] == 1 and self.level_set[i,j] == 1:
                    true_positive += 1
                if ground_truth[i,j] == 1 and self.level_set[i,j] == 0:
                    false_negative += 1
                if ground_truth[i,j] == 0 and self.level_set[i,j] == 1:
                    false_positive += 1
                if ground_truth[i,j] == 1:
                    all_positive +=1 
        
        recall = true_positive / all_positive
        return recall

    def get_f1_score(self):

        ground_truth = self.ground_truth.reshape((self.p['n_2'],self.p['n_2']))
        true_positive = 0
        false_positive = 0
        false_negative = 0
        for i in range(self.p['n_2']):
            for j in range(self.p['n_2']):
                if ground_truth[i,j] == 1 and self.level_set[i,j] == 1:
                    true_positive += 1
                if ground_truth[i,j] == 1 and self.level_set[i,j] != 1:
                    false_negative += 1
                if ground_truth[i,j] == 0 and self.level_set[i,j] != 0:
                    false_positive += 1
        # if true_positive + false_positive == 0
        # percision = true_positive / (true_positive + false_positive)
        # recall = true_positive / (true_positive + false_negative)
        
        # f1_score = 2 * (percision * recall)/(recall + percision)
        if true_positive + 0.5*(false_negative + false_positive) == 0:
            return 0
        f1_score =  true_positive / (true_positive + 0.5 *(false_positive + false_negative))
        
        return f1_score

    def get_percent_correctly_classified(self):
        ground_truth = self.ground_truth.reshape((self.p['n_2'],self.p['n_2']))
        sum_correct = 0
        sum_incorrect = 0
        for i in range(self.p['n_2']):
            for j in range(self.p['n_2']):
                if ground_truth[i,j] == 1 and self.level_set[i,j] == 1:
                    sum_correct += 1
                if ground_truth[i,j] == 1 and self.level_set[i,j] == 0:
                    sum_incorrect += 1
                if ground_truth[i,j] == 0 and self.level_set[i,j] == 1:
                    sum_incorrect += 1
                if ground_truth[i,j] == 0 and self.level_set[i,j] == 0:
                    sum_correct += 1
        return sum_correct / self.p['n_2'] ** 2,sum_incorrect / self.p['n_2'] ** 2

def plot_level_sets(level_sets,x,z,test_size):
    [X, Y] = get_spaced_X_Y(test_size)
    fig, ax = plt.subplots()
    ax.set_aspect('equal', adjustable='box')
    plt_level_sets = np.array(level_sets).reshape((test_size,test_size))
    # c = plt.pcolormesh(X, Y, plt_level_sets,vmin = 0, vmax= 1, cmap= 'bwr')
    c = plt.pcolormesh(X, Y, plt_level_sets)
    plt.colorbar(c)
    # plt.scatter(x[:,0],x[:,1],c=(z>0),s=1)
    # plt.scatter(x[:,0],x[:,1],c=z,s=1)
    plt.scatter(x[:,0],x[:,1],s=1)
    # plt.scatter(x[:,0],x[:,1],c=(z>0),s=1)
    plt.show(block = True)
def get_spaced_X_Y(test_size):
    bound = 4 
    alen_linspace = np.linspace(0, bound, test_size)
    [X, Y] = np.meshgrid(alen_linspace, alen_linspace)
    return X, Y

def compute_ground_truth_from_saved_data(load_from_file=False):
    if not load_from_file:
        
        use_multi_agent_data =True 
        if use_multi_agent_data:
            filename = '/home/grant/repos/magiccvs/spline-ipp/src/spline_ipp/src/spline_ipp/runs/run_2/spline/hardware/agent_0/measurements/X.txt'
            x1 = np.loadtxt(filename)
            filename = '/home/grant/repos/magiccvs/spline-ipp/src/spline_ipp/src/spline_ipp/runs/run_2/spline/hardware/agent_1/measurements/X.txt'
            x2 = np.loadtxt(filename)
            x = np.concatenate((x1,x2))
            filename = '/home/grant/repos/magiccvs/spline-ipp/src/spline_ipp/src/spline_ipp/runs/run_2/spline/hardware/agent_0/measurements/z.txt'
            z1 = np.loadtxt(filename)
            filename = '/home/grant/repos/magiccvs/spline-ipp/src/spline_ipp/src/spline_ipp/runs/run_2/spline/hardware/agent_1/measurements/z.txt'
            z2 = np.loadtxt(filename)
            z = np.concatenate((z1,z2)).reshape((200,1))
            print("loaded data")
        else:
            measurements_to_keep = 2400
            # measurements_to_keep =100
            filename = '/home/grant/repos/magiccvs/spline-ipp/src/spline_ipp/src/spline_ipp/runs/run_2/ground_truth/hardware/ground_truth_X.txt'
            # filename = '/home/grant/repos/magiccvs/spline-ipp/src/spline_ipp/src/spline_ipp/runs/run_2/spline/hardware/agent_0/measurements/X.txt'
            x = np.loadtxt(filename)[0:measurements_to_keep,:]
            filename = '/home/grant/repos/magiccvs/spline-ipp/src/spline_ipp/src/spline_ipp/runs/run_2/ground_truth/hardware/ground_truth_z.txt'
            # filename = '/home/grant/repos/magiccvs/spline-ipp/src/spline_ipp/src/spline_ipp/runs/run_2/spline/hardware/agent_0/measurements/z.txt'
            z = np.loadtxt(filename)[0:measurements_to_keep].reshape((measurements_to_keep,1))
            print("loaded data")

        test_size = 100
            
        

        [X_test, Y_test] = get_spaced_X_Y(test_size)

        model = gpflow.models.GPR(
            (x, z),
            kernel=gpflow.kernels.SquaredExponential(),
        )

        opt = gpflow.optimizers.Scipy()
        opt.minimize(model.training_loss, model.trainable_variables)
        print(model.kernel.lengthscales)



        print("GP fit")
        X_test = X_test.reshape((test_size*test_size,1))
        Y_test = Y_test.reshape((test_size*test_size,1))
        test_points = np.hstack((X_test,Y_test))
        gp_output_mean,gp_output_cov = model.predict_y(test_points)


        ground_truth = np.zeros((test_size,test_size))
        ind = 0
        for i in range(test_size):
            print(i)
            for j in range(test_size):
                ground_truth[i][j] = gp_output_mean[ind][0] 
                ind += 1
        # ground_truth = ground_truth > 0

        # filename = '/home/grant/repos/magiccvs/spline-ipp/src/spline_ipp/src/spline_ipp/runs/ground_truth_run_1/hardware/ground_truth_level_set.txt'
        # filename = '/home/grant/repos/magiccvs/spline-ipp/src/spline_ipp/src/spline_ipp/runs/run_2/ground_truth/hardware/ground_truth_level_set.txt'
        # filename = '/home/grant/repos/magiccvs/spline-ipp/src/spline_ipp/src/spline_ipp/runs/run_2/spline/hardware/test_gt.txt'
        # np.savetxt(filename, ground_truth)
        filename = '/home/grant/repos/magiccvs/spline-ipp/src/spline_ipp/src/spline_ipp/runs/run_2/spline/hardware/test_gt.txt'
        gt = np.loadtxt(filename)

        ground_truth_rmse = np.sqrt(np.square(gt - ground_truth))
        
        plot_level_sets(ground_truth_rmse,x,z,test_size)
        # plot_level_sets(ground_truth,x,z,test_size)

if __name__ == '__main__':
    compute_ground_truth_from_saved_data(load_from_file=False)