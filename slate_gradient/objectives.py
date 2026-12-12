from .cross_entropy import cross_entropy
from .cross_entropy import scaled_loss as cross_entropy_scaled_loss
from .listwise import listwise
from .listwise import scaled_loss as listwise_scaled_loss
from .pairwise import pairwise
from .pairwise import scaled_loss as pairwise_scaled_loss

_OBJECTIVES = {'pairwise': pairwise, 'listwise': listwise, 'cross_entropy': cross_entropy}
_SCALED_LOSSES = {
    'pairwise': pairwise_scaled_loss,
    'listwise': listwise_scaled_loss,
    'cross_entropy': cross_entropy_scaled_loss,
}

def select_objective(kind):
    try:
        return _OBJECTIVES[kind]
    except KeyError as error:
        raise ValueError(f'unknown objective: {kind}') from error

def select_scaled_loss(kind):
    try:
        return _SCALED_LOSSES[kind]
    except KeyError as error:
        raise ValueError(f'unknown objective: {kind}') from error
