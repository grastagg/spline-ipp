import numpy as np
import gstools as gs
import matplotlib.pyplot as plt

class Wind_Generator(object):
    def __init__(self):
        self.dim = None
        self.srf = None
        self.test_points = None
        self.test_point_field = None
        self.model_type, self.variance, self.length_scale, self.rand_seed = None, None, None, None

    def spatial_random_field(self, model_type, dimension, variance, length_scale, seed_in=23):
        '''
            model_type: String type can be either 'Exponential' or 'Gaussian', underlying function that generates SRF
            dimension: Int type that determines the dimension of the vector-field, can only be 2D or 3D, so 2 or 3
            variance: Int type that defines the variance in the given model. Higher variance bigger vector-field shifts
            length_scale: Int type that is the length of the model, can be changed to handle multi-dimensional
            seed_in: Int type, input for the seed of the SRF generator, default is 23...for MJ of course
            return (set): spatial random field object from gstools
            * --- *
            Note, the generator currently implemented for SRF is the "VectorField" option. Check their docs for details
            https://geostat-framework.readthedocs.io/projects/gstools/en/pyvista-doc/field.html#gstools.field.SRF
            * --- *
        '''
        if model_type == 'Exponential':
            mod_type = gs.Exponential
        elif model_type == 'Gaussian':
            mod_type = gs.Gaussian
        else:
            raise Exception("Model type input by user not defined in code: can only be 'Exponential' or 'Gaussian'.")

        model = mod_type(dim=dimension, var=variance, len_scale=length_scale)
        srf = gs.SRF(model, generator="VectorField", seed=seed_in)
        self.model_type, self.variance, self.length_scale, self.rand_seed = model_type, variance, length_scale, seed_in
        self.dim = dimension
        self.srf = srf


    def sample_field(self, vector_lst, test_points_bool=False):
        '''
            Sample from the SRF
            vector_list: List of 1D numpy arrays that represent the points for each corresponding dimension
            return: n dimensional numpy array of input points and their vector-field values, will be n x dims
        '''
        assert (self.dim is not None and self.srf is not None)
        assert len(vector_lst) == self.dim

        vector_tups = tuple(vector_lst)  # the docs do a tuple of vectors, so we follow suit here, not sure if required

        # unstructured ensures it takes our vectors as is, structured would make a meshgrid and then find the field
        self.srf( vector_tups, mesh_type='unstructured' )
        field = self.srf.field.T

        if test_points_bool:
            vector_tups = tuple([vec_lst.reshape(-1, 1) for vec_lst in vector_lst])
            self.test_points = np.concatenate(vector_tups, axis=1)
            self.test_point_field = field

        return field

    def plot_2D_test_points(self, show, save):
        fig, ax = plt.subplots()
        ax.set_aspect('equal')
        t = "2D Vector Field - Model: " + self.model_type + " - Var: " + str(self.variance) + " - Len Scale: " + \
            str(self.length_scale) + " - Rand Seed: " + str(self.rand_seed)
        plt.title(t)

        X, Y = self.test_points[:, 0], self.test_points[:, 1]
        U, V = self.test_point_field[:, 0], self.test_point_field[:, 1]
        plt.scatter(X, Y, color='blue', s=10, alpha=0.5)
        plt.quiver(X, Y, U, V, color='grey', pivot='tip')
        if save:
            pass  # TODO: implement this if needed
        if show:
            plt.show()
    def plot_3D_test_points(self, show, save):
        ax = plt.figure().add_subplot(projection='3d')
        # ax.set_aspect('equal')
        t = "3D Vector Field - Model: " + self.model_type + " - Var: " + str(self.variance) + " - Len Scale: " + \
            str(self.length_scale) + " - Rand Seed: " + str(self.rand_seed)
        plt.title(t)

        X, Y, Z = self.test_points[:, 0], self.test_points[:, 1], self.test_points[:, 2]
        U, V, W = self.test_point_field[:, 0], self.test_point_field[:, 1], self.test_point_field[:, 2]
        plt.quiver(X, Y, Z, U, V, W, color='grey', pivot='tip')
        if save:
            pass  # TODO: implement this if needed
        if show:
            plt.show()

    def plot_test_point_field(self, show=True, save=False):
        if show == False and save == False:
            return
        if self.test_points.shape[1] == 2:  # 2D case
            self.plot_2D_test_points(show, save)
        elif self.test_points.shape[1] == 3:  # 3D case
            self.plot_3D_test_points(show, save)
        else:
            raise Exception("Cannot plot when the dimensions of the test_points variable is not 2D or 3D.")

    # def explore_wind(self):
    #
    #     x = np.arange(10)
    #     y = np.arange(10)
    #
    #     dims = 2
    #
    #     model = gs.Exponential(dim=dims, var=5, len_scale=5)  # gs.Gaussian(dim=2, var=1, len_scale=10)
    #     srf = gs.SRF(model, generator="VectorField", seed=532)
    #     srf((x, y), mesh_type="structured")
    #     srf.plot()
    #     field = srf.field
    #     fields = [field[i, ...] for i in range(field.shape[0])]
    #     meshed = np.meshgrid(x, y)
    #
    #     tmp_2 = x
    #     tmp_size = tmp_2.shape[0]
    #     meshee = np.zeros((tmp_size ** dims, dims))
    #     for i in range(tmp_size):
    #         for j in range(tmp_size):
    #             meshee[(j + (tmp_size * i))][0] = tmp_2[j]
    #             meshee[(j + (tmp_size * i))][1] = tmp_2[i]
    #
    #     self.super_simple_quiver(meshee[:, 0], meshee[:, 1], fields[0], fields[1])
    #     # super_simple_quiver(meshed[0], meshed[1], fields[0], fields[1])
    #     # srf.unstructured([np.asarray([0, 1, 2, 3, 4]), np.asarray([0, 0, 0, 0, 0])])
    #     print("done")  # TODO: create 3d wind-field next and plot it and play with smoothness, this should work though