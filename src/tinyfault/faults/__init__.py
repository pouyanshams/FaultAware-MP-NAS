"""Week 2 deterministic fault injection for D2 integer inference."""

from .execution import FaultLogError, FaultTrial
from .masks import Scope, TensorSpec
from .rng import Trial

__all__ = ["FaultLogError", "FaultTrial", "Scope", "TensorSpec", "Trial"]
