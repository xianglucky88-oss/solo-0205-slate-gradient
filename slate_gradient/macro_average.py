from dataclasses import astuple
from math import fsum
from .metric_report import Metrics

def macro_average(results):
    values = [astuple(entry) for entry in results]
    return Metrics(*(fsum(column) / len(values) for column in zip(*values))) if values else Metrics(0, 0, 0, 0)
