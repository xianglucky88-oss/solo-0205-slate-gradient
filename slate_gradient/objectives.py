from .cross_entropy import cross_entropy
from .listwise import listwise
from .pairwise import pairwise

def select_objective(kind):
    try:
        return {'pairwise': pairwise, 'listwise': listwise, 'cross_entropy': cross_entropy}[kind]
    except KeyError as error:
        raise ValueError(f'unknown objective: {kind}') from error
