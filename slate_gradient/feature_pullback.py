from math import fsum

def parameter_gradient(features, item_gradient, width):
    if features.keys() != item_gradient.keys() or any(len(vec) != width for vec in features.values()):
        raise ValueError('features and gradients disagree')
    return tuple(fsum(features[key][i] * item_gradient[key] for key in sorted(features)) for i in range(width))
