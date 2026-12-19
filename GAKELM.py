"""Legacy module name retained for repository compatibility.

The previous GeneticELMRegressor implementation did not implement a genetic
algorithm population, selection, crossover, or mutation loop. Use
RandomFeatureELMRegressor from elm_model.py for the current ELM baseline.
This file intentionally contains no misleading GA class alias.
"""
from elm_model import RandomFeatureELMRegressor

__all__ = ["RandomFeatureELMRegressor"]
