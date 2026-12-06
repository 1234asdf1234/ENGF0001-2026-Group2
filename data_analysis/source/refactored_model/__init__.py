"""Refactored multi-channel telemetry anomaly detector."""
# include by "from refactored_model import *"
# __init__.py executes once this module is imported

from .model import detect, learn

__all__ = ["learn", "detect"]
