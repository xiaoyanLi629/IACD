# IACD: Iterative Adversarial Collaborative Detection
# ====================================================

__version__ = "1.0.0"
__author__ = "IACD Team"

from .models import IACD
from .training import Trainer
from .evaluation import Evaluator

__all__ = ["IACD", "Trainer", "Evaluator"]
