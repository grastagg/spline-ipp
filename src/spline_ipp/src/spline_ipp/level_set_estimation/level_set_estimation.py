import numpy as np
import matplotlib.pyplot as plt
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import WhiteKernel, DotProduct, RBF, Matern
from pyoptsparse import Optimization, OPT, IPOPT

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


        # if not self.p['is_hardware_test']:
        #     self.ground_truth = self.get_ground_truth_level_sets()
        # else:
        #     self.ground_truth = self.compute_ground_truth_from_saved_data()

        # self.level_set = np.zeros
        self.level_set = 0.5 * np.ones((self.p['n_2'],self.p['n_2']))

        # self.plot_level_sets(self.ground_truth)

        self.f1_score_history = []
        self.percent_correct_history = []
        self.percent_incorrect_history = []
        self.recall_history = []

    def compute_ground_truth_from_saved_data(self,load_from_file=False):
        if not load_from_file:
            filename = '/home/grant/repos/magiccvs/spline-ipp/src/spline_ipp/src/spline_ipp/runs/test_runs/hardware/ground_truth_X.txt'
            x = np.loadtxt(filename)
            filename = '/home/grant/repos/magiccvs/spline-ipp/src/spline_ipp/src/spline_ipp/runs/test_runs/hardware/ground_truth_z.txt'
            z = np.loadtxt(filename)
            print("loaded data")
            [X_test, Y_test] = get_spaced_X_Y(self.p)

            # Create kernel and define GPR
            kernel = RBF()
            gpr = GaussianProcessRegressor(kernel=kernel)

            # Fit GPR model
            print(z)
            gpr.fit(x, z)
            print("gp fit")

            ground_truth = np.zeros_like(X_test)
            for i in range(len(X_test)):
                for j in range(len(Y_test)):
                    print("TEST",gpr.predict(np.array([[X_test[i][j],Y_test[i][j]]])))
                    ground_truth[i][j] = gpr.predict(np.array([[X_test[i][j],Y_test[i][j]]]))
            filename = '/home/grant/repos/magiccvs/spline-ipp/src/spline_ipp/src/spline_ipp/runs/test_runs/hardware/ground_truth_level_set.txt'
            np.savetxt(filename, ground_truth)
            self.plot_level_sets(ground_truth)
        
        else:
            filename = '/home/grant/repos/magiccvs/spline-ipp/src/spline_ipp/src/spline_ipp/runs/test_runs/hardware/ground_truth_level_set.txt'
            ground_truth = np.loadtxt(filename)
            print(ground_truth)
            self.plot_level_sets(ground_truth)

        # # Create test data
        # x_test = np.random.normal(loc=0, scale=1, size=(50, 1))
        # y_test = np.sin(x_test)
        
        # # Predict mean
        # y_hat, y_sigma = gpr.predict(x_test, return_std=True)

        # # Initialize plot
        # f, ax = plt.subplots(1, 1, figsize=(4, 3))

        # # Squeeze data
        # x = np.squeeze(x)
        # y = np.squeeze(y)
        # x_test = np.squeeze(x_test)
        # y_test = np.squeeze(y_test)

        # # Plot the training data
        # ax.scatter(x, y)

        # # Plot predictive means as blue line
        # ax.plot(x_test, y_hat, 'b')

        # # Shade between the lower and upper confidence bounds
        # lower = x_test - y_sigma
        # upper = x_test + y_sigma
        # ax.fill_between(x_test, lower, upper, alpha=0.5)
        # ax.set_ylim([-3, 3])
        # plt.title("GPR Model Predictions")
        # plt.show()
    def get_ground_truth_level_sets(self):
        return self.p['test_point_beta']>self.threshold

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
        
        if not self.p['is_hardware_test']:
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
    # c = plt.pcolormesh(X, Y, plt_level_sets,vmin = 0, vmax= 1, cmap= 'PiYG')
    c = plt.pcolormesh(X, Y, plt_level_sets)
    plt.colorbar(c)
    # plt.scatter(x[:,0],x[:,1],c=(z>0),s=1)
    plt.scatter(x[:,0],x[:,1],c=z,s=1)
    # plt.scatter(x[:,0],x[:,1],c=(z>0),s=1)
    plt.show(block = True)
def get_spaced_X_Y(test_size):
    bound = 4 
    alen_linspace = np.linspace(0, bound, test_size)
    [X, Y] = np.meshgrid(alen_linspace, alen_linspace)
    return X, Y

def compute_ground_truth_from_saved_data(load_from_file=False):
    if not load_from_file:
        measurements_to_keep = 2000
        filename = '/home/grant/repos/magiccvs/spline-ipp/src/spline_ipp/src/spline_ipp/runs/test_runs/hardware/ground_truth_X.txt'
        x = np.loadtxt(filename)[0:measurements_to_keep,:]
        filename = '/home/grant/repos/magiccvs/spline-ipp/src/spline_ipp/src/spline_ipp/runs/test_runs/hardware/ground_truth_z.txt'
        z = np.loadtxt(filename)[0:measurements_to_keep].reshape((measurements_to_keep,1))
        print("loaded data")
        test_size = 200
        [X_test, Y_test] = get_spaced_X_Y(test_size)

        model = gpflow.models.GPR(
            (x, z),
            kernel=gpflow.kernels.SquaredExponential(),
        )
        # opt = gpflow.optimizers.Scipy()
        # opt.minimize(model.training_loss, model.trainable_variables)

        opt = tf.keras.optimizers.Adam()


        @tf.function
        def step() -> tf.Tensor:
            opt.minimize(model.training_loss, model.trainable_variables)


        maxiter = 2_000
        for i in range(maxiter):
            step()
            if i % 100 == 0:
                print(i, model.training_loss().numpy())





        print("GP fit")
        X_test = X_test.reshape((test_size*test_size,1))
        Y_test = Y_test.reshape((test_size*test_size,1))
        test_points = np.hstack((X_test,Y_test))
        gp_output_mean,gp_output_cov = model.predict_y(test_points)
        print("TEST",gp_output_mean[1][0])


        ground_truth = np.zeros((test_size,test_size))
        ind = 0
        for i in range(test_size):
            print(i)
            for j in range(test_size):
                ground_truth[i][j] = gp_output_mean[ind][0] 
                ind += 1
        # ground_truth = ground_truth > 0

        filename = '/home/grant/repos/magiccvs/spline-ipp/src/spline_ipp/src/spline_ipp/runs/test_runs/hardware/ground_truth_level_set.txt'
        np.savetxt(filename, ground_truth)
        plot_level_sets(ground_truth,x,z,test_size)

if __name__ == '__main__':
    compute_ground_truth_from_saved_data(load_from_file=False)