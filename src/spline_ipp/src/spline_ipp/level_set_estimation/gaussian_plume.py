import numpy as np
import matplotlib.pyplot as plt


class gaussianPlume:
    def __init__(self,num_centers,p):
        self.p = p
        self.x_lower = 0
        self.x_upper = p['boundary']
        self.y_upper = p['boundary']
        self.y_lower =  0
        self.num_centers = num_centers
        self.centers,self.covs = self.get_feild_centers_sigma(self.num_centers)
        self.inv_covs = []
        for i in range(len(self.covs)):
            self.inv_covs.append(np.linalg.inv(self.covs[i]))





    def gaussian(self,x,mu,M_inv):
        den = np.sqrt((2*np.pi)**2*np.linalg.det(M_inv))
        num = np.exp(-1/2*(x-mu).T@M_inv@(x-mu).T)
        return num/den

    def is_pos_def(self,x):
        return np.all(np.linalg.eigvalsh(x) > 0)


    def get_feild_centers_sigma(self,num_hot_spots):

        centers = []
        covs = []
        for i in range(num_hot_spots):
            xc = np.random.uniform(self.x_lower, self.x_upper)
            yc = np.random.uniform(self.y_lower, self.y_upper)
            centers.append((xc, yc))
            varx = np.random.uniform(50, 60)
            vary = np.random.uniform(50, 60)
            covxy = np.random.uniform(-1, 1)
            M = np.array([[varx, covxy], [covxy, vary]])
            while not self.is_pos_def(M):
                varx = np.random.uniform(50, 60)
                vary = np.random.uniform(50, 60)
                covxy = np.random.uniform(-1, 1)
                M = np.array([[varx, covxy], [covxy, vary]])
            covs.append(M)
        return centers,covs

    def get_feild_value_xy(self,x,y):
        val = np.zeros(len(x))

        for q in range(self.num_centers):
            for i in range(len(x)):
                val[i] += self.gaussian(np.array([x[i], y[i]]), np.array(self.centers[q]), self.inv_covs[q])


        return val - 3

    def get_feild_value(self,r):
        x = np.zeros(self.p['num_part'])
        y = np.zeros(self.p['num_part'])
        for i in range(self.p['num_part']):
            x[i] = r[2*i]
            y[i] = r[2*i+1]



        return self.get_feild_value_xy(x,y)

    def plot_feild(self,num_points):
        tmp_x = np.linspace(self.x_lower, self.x_upper, num_points)
        tmp_y = np.linspace(self.y_lower, self.y_upper, num_points)
        [x, y] = np.meshgrid(tmp_x, tmp_y)
        feild = np.zeros(x.shape)
        for i in range(x.shape[0]):
            for j in range(x.shape[1]):
                feild[i][j] = self.get_feild_value_xy([x[i][j]],[y[i][j]])

        pc = plt.contourf(x,y,feild)

        plt.colorbar(pc)
        plt.show()
        return pc
