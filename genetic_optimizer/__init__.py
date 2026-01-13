"""
Genetic Algorithm Prompt Optimizer
===================================
Uses evolutionary algorithms to optimize LLM prompts for better performance.
Demonstrates novel approaches to prompt engineering through automated optimization.
"""

from .models import PromptGene, PromptChromosome, EvaluationResult, MutationType
from .operators import GeneticOperators
from .evaluator import FitnessEvaluator
from .optimizer import GeneticPromptOptimizer
from .data import SEED_PROMPTS

__version__ = "1.0.0"
__author__ = "Fernando Gimenez"

__all__ = [
    "PromptGene",
    "PromptChromosome",
    "EvaluationResult",
    "MutationType",
    "GeneticOperators",
    "FitnessEvaluator",
    "GeneticPromptOptimizer",
    "SEED_PROMPTS",
]
