"""
Data models for the Genetic Prompt Optimizer.
"""

import random
from typing import List, Dict
from dataclasses import dataclass, field
from enum import Enum


@dataclass
class PromptGene:
    """
    Represents a single component of a prompt that can be evolved.
    """
    component_type: str  # 'instruction', 'context', 'format', 'example', 'constraint'
    content: str
    weight: float = 1.0  # Importance weight
    mutable: bool = True  # Can this gene be mutated?


@dataclass
class PromptChromosome:
    """
    A complete prompt represented as a chromosome (collection of genes).
    """
    genes: List[PromptGene]
    fitness: float = 0.0
    generation: int = 0
    id: str = ""

    def __post_init__(self):
        if not self.id:
            self.id = f"chr_{random.randint(10000, 99999)}"

    def to_prompt(self) -> str:
        """Convert chromosome to actual prompt string."""
        parts = []
        for gene in sorted(self.genes, key=lambda g: self._type_order(g.component_type)):
            if gene.content.strip():
                parts.append(gene.content)
        return "\n\n".join(parts)

    @staticmethod
    def _type_order(component_type: str) -> int:
        """Define ordering of prompt components."""
        order = {
            'role': 0,
            'context': 1,
            'instruction': 2,
            'constraint': 3,
            'format': 4,
            'example': 5
        }
        return order.get(component_type, 99)

    def copy(self) -> 'PromptChromosome':
        """Create a deep copy of this chromosome."""
        return PromptChromosome(
            genes=[PromptGene(g.component_type, g.content, g.weight, g.mutable) for g in self.genes],
            fitness=0.0,
            generation=self.generation
        )


@dataclass
class EvaluationResult:
    """Result of evaluating a prompt."""
    chromosome_id: str
    score: float
    response: str
    metrics: Dict[str, float] = field(default_factory=dict)


class MutationType(Enum):
    """Types of mutations that can be applied to prompts."""
    WORD_REPLACEMENT = "word_replacement"
    SENTENCE_REORDER = "sentence_reorder"
    ADD_EMPHASIS = "add_emphasis"
    REMOVE_REDUNDANCY = "remove_redundancy"
    SYNONYM_SUBSTITUTION = "synonym_substitution"
    TONE_SHIFT = "tone_shift"
    SPECIFICITY_CHANGE = "specificity_change"
