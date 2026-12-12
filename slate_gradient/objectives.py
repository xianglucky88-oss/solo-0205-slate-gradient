from .cross_entropy import cross_entropy
from .cross_entropy_curvature import cross_entropy_curvature
from .list_curvature import listwise_curvature
from .listwise import listwise
from .pairwise import pairwise
from .pairwise_curvature import pairwise_curvature
from .tied import tied
from .tied_curvature import tied_curvature

_OBJECTIVES = {
    'pairwise': pairwise,
    'listwise': listwise,
    'cross_entropy': cross_entropy,
    'tied': tied,
    'tied_listwise': tied,
}

_CURVATURES = {
    'pairwise': pairwise_curvature,
    'listwise': listwise_curvature,
    'cross_entropy': cross_entropy_curvature,
    'tied': tied_curvature,
    'tied_listwise': tied_curvature,
}


def select_objective(kind):
    try:
        return _OBJECTIVES[kind]
    except KeyError as error:
        raise ValueError(f'unknown objective: {kind}') from error


def select_curvature(kind):
    try:
        return _CURVATURES[kind]
    except KeyError as error:
        raise ValueError(f'unknown objective: {kind}') from error
