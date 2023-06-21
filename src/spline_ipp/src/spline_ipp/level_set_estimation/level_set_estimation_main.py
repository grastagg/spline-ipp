
# from spline_ipp.level_set_estimation.level_set_estimation import level_sets
from level_set_estimation.level_set_estimation import level_sets




def initialize_level_sets(P):
    level_set_estimators = []
    for i in range(P['num_part']):
        level_set_estimators.append(level_sets(P,i))

    return level_set_estimators

def update_level_sets(sparse_models,level_set_estimators):
    for i in range(len(sparse_models)):
        level_set_estimators[i].get_level_sets(sparse_models[i])

    return level_set_estimators
