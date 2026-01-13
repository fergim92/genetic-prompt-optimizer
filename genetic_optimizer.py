"""
Genetic Algorithm Prompt Optimizer
===================================
Uses evolutionary algorithms to optimize LLM prompts for better performance.
Demonstrates novel approaches to prompt engineering through automated optimization.

Author: Fernando Gimenez
Portfolio: LLM Engineer Position
"""

import os
import random
import numpy as np
from typing import List, Dict, Any, Callable, Tuple, Optional
from dataclasses import dataclass, field
from enum import Enum
import json
import requests
from concurrent.futures import ThreadPoolExecutor
import copy


# ============================================================================
# DATA STRUCTURES
# ============================================================================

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


# ============================================================================
# GENETIC OPERATORS
# ============================================================================

class MutationType(Enum):
    """Types of mutations that can be applied to prompts."""
    WORD_REPLACEMENT = "word_replacement"
    SENTENCE_REORDER = "sentence_reorder"
    ADD_EMPHASIS = "add_emphasis"
    REMOVE_REDUNDANCY = "remove_redundancy"
    SYNONYM_SUBSTITUTION = "synonym_substitution"
    TONE_SHIFT = "tone_shift"
    SPECIFICITY_CHANGE = "specificity_change"


class GeneticOperators:
    """
    Collection of genetic operators for prompt evolution.
    """

    # Word variants for mutations
    EMPHASIS_WORDS = ["important", "crucial", "essential", "critical", "key", "vital"]
    INSTRUCTION_VERBS = ["analyze", "evaluate", "examine", "assess", "consider", "review"]
    MODIFIERS = ["carefully", "thoroughly", "precisely", "accurately", "systematically"]
    CONNECTORS = ["therefore", "however", "additionally", "furthermore", "moreover"]

    # Tone mappings
    TONE_MAPPINGS = {
        'formal': {
            'use': 'utilize',
            'get': 'obtain',
            'show': 'demonstrate',
            'help': 'assist',
            'need': 'require'
        },
        'concise': {
            'in order to': 'to',
            'due to the fact that': 'because',
            'at this point in time': 'now',
            'in the event that': 'if'
        }
    }

    @staticmethod
    def mutate(chromosome: PromptChromosome, mutation_rate: float = 0.3) -> PromptChromosome:
        """
        Apply random mutations to a chromosome.

        Args:
            chromosome: The chromosome to mutate
            mutation_rate: Probability of mutation per gene

        Returns:
            Mutated chromosome
        """
        mutated = chromosome.copy()

        for gene in mutated.genes:
            if gene.mutable and random.random() < mutation_rate:
                mutation_type = random.choice(list(MutationType))
                gene.content = GeneticOperators._apply_mutation(gene.content, mutation_type)

        return mutated

    @staticmethod
    def _apply_mutation(text: str, mutation_type: MutationType) -> str:
        """Apply a specific mutation type to text."""
        if mutation_type == MutationType.WORD_REPLACEMENT:
            words = text.split()
            if len(words) > 3:
                idx = random.randint(1, len(words) - 2)
                words[idx] = random.choice(GeneticOperators.MODIFIERS)
            return " ".join(words)

        elif mutation_type == MutationType.ADD_EMPHASIS:
            emphasis = random.choice(GeneticOperators.EMPHASIS_WORDS)
            sentences = text.split(". ")
            if sentences:
                idx = random.randint(0, len(sentences) - 1)
                sentences[idx] = f"This is {emphasis}: {sentences[idx]}"
            return ". ".join(sentences)

        elif mutation_type == MutationType.TONE_SHIFT:
            for old, new in GeneticOperators.TONE_MAPPINGS['formal'].items():
                if random.random() < 0.5:
                    text = text.replace(old, new)
            return text

        elif mutation_type == MutationType.SENTENCE_REORDER:
            sentences = text.split(". ")
            if len(sentences) > 2:
                random.shuffle(sentences)
            return ". ".join(sentences)

        elif mutation_type == MutationType.SPECIFICITY_CHANGE:
            # Add specific instructions
            additions = [
                "Be specific and provide examples.",
                "Focus on key details.",
                "Prioritize accuracy over completeness."
            ]
            if random.random() < 0.5:
                text = text + " " + random.choice(additions)
            return text

        return text

    @staticmethod
    def crossover(parent1: PromptChromosome, parent2: PromptChromosome) -> Tuple[PromptChromosome, PromptChromosome]:
        """
        Perform crossover between two parent chromosomes.

        Uses uniform crossover where each gene is randomly selected from either parent.

        Args:
            parent1: First parent chromosome
            parent2: Second parent chromosome

        Returns:
            Two offspring chromosomes
        """
        child1_genes = []
        child2_genes = []

        # Get all unique component types
        types1 = {g.component_type: g for g in parent1.genes}
        types2 = {g.component_type: g for g in parent2.genes}
        all_types = set(types1.keys()) | set(types2.keys())

        for comp_type in all_types:
            gene1 = types1.get(comp_type)
            gene2 = types2.get(comp_type)

            if gene1 and gene2:
                # Uniform crossover
                if random.random() < 0.5:
                    child1_genes.append(PromptGene(gene1.component_type, gene1.content, gene1.weight, gene1.mutable))
                    child2_genes.append(PromptGene(gene2.component_type, gene2.content, gene2.weight, gene2.mutable))
                else:
                    child1_genes.append(PromptGene(gene2.component_type, gene2.content, gene2.weight, gene2.mutable))
                    child2_genes.append(PromptGene(gene1.component_type, gene1.content, gene1.weight, gene1.mutable))
            elif gene1:
                child1_genes.append(PromptGene(gene1.component_type, gene1.content, gene1.weight, gene1.mutable))
                child2_genes.append(PromptGene(gene1.component_type, gene1.content, gene1.weight, gene1.mutable))
            elif gene2:
                child1_genes.append(PromptGene(gene2.component_type, gene2.content, gene2.weight, gene2.mutable))
                child2_genes.append(PromptGene(gene2.component_type, gene2.content, gene2.weight, gene2.mutable))

        child1 = PromptChromosome(genes=child1_genes, generation=max(parent1.generation, parent2.generation) + 1)
        child2 = PromptChromosome(genes=child2_genes, generation=max(parent1.generation, parent2.generation) + 1)

        return child1, child2

    @staticmethod
    def select_parents(population: List[PromptChromosome], tournament_size: int = 3) -> Tuple[PromptChromosome, PromptChromosome]:
        """
        Select parents using tournament selection.

        Args:
            population: List of chromosomes
            tournament_size: Number of individuals in each tournament

        Returns:
            Two selected parent chromosomes
        """
        def tournament():
            contestants = random.sample(population, min(tournament_size, len(population)))
            return max(contestants, key=lambda c: c.fitness)

        return tournament(), tournament()


# ============================================================================
# FITNESS EVALUATION
# ============================================================================

class FitnessEvaluator:
    """
    Evaluates the fitness of prompts using various metrics.
    """

    def __init__(
        self,
        llm_provider: str = "groq",
        api_key: Optional[str] = None,
        evaluation_criteria: Optional[Dict[str, float]] = None
    ):
        self.llm_provider = llm_provider
        self.api_key = api_key or os.getenv("GROQ_API_KEY")

        # Default evaluation criteria weights
        self.criteria = evaluation_criteria or {
            'relevance': 0.3,
            'completeness': 0.25,
            'clarity': 0.2,
            'conciseness': 0.15,
            'accuracy': 0.1
        }

    def evaluate(
        self,
        chromosome: PromptChromosome,
        test_input: str,
        expected_output: Optional[str] = None,
        ground_truth: Optional[str] = None
    ) -> EvaluationResult:
        """
        Evaluate a prompt chromosome.

        Args:
            chromosome: The prompt chromosome to evaluate
            test_input: The test input to use with the prompt
            expected_output: Optional expected output for comparison
            ground_truth: Optional ground truth for accuracy evaluation

        Returns:
            EvaluationResult with scores
        """
        # Generate prompt
        system_prompt = chromosome.to_prompt()

        # Get LLM response
        response = self._call_llm(system_prompt, test_input)

        # Calculate metrics
        metrics = self._calculate_metrics(response, expected_output, ground_truth)

        # Calculate weighted fitness
        fitness = sum(
            metrics.get(criterion, 0) * weight
            for criterion, weight in self.criteria.items()
        )

        return EvaluationResult(
            chromosome_id=chromosome.id,
            score=fitness,
            response=response,
            metrics=metrics
        )

    def _call_llm(self, system_prompt: str, user_input: str) -> str:
        """Call the LLM with the given prompts."""
        if self.llm_provider == "groq":
            headers = {
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json"
            }

            data = {
                "model": "llama-3.1-70b-versatile",
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_input}
                ],
                "temperature": 0.3,
                "max_tokens": 500
            }

            try:
                response = requests.post(
                    "https://api.groq.com/openai/v1/chat/completions",
                    headers=headers,
                    json=data,
                    timeout=30
                )
                response.raise_for_status()
                return response.json()["choices"][0]["message"]["content"]
            except Exception as e:
                return f"Error: {e}"

        return "LLM not configured"

    def _calculate_metrics(
        self,
        response: str,
        expected: Optional[str],
        ground_truth: Optional[str]
    ) -> Dict[str, float]:
        """Calculate evaluation metrics for a response."""
        metrics = {}

        # Length-based metrics
        word_count = len(response.split())

        # Conciseness (penalize too short or too long)
        if word_count < 20:
            metrics['conciseness'] = 0.3
        elif word_count < 50:
            metrics['conciseness'] = 0.6
        elif word_count < 200:
            metrics['conciseness'] = 1.0
        elif word_count < 400:
            metrics['conciseness'] = 0.7
        else:
            metrics['conciseness'] = 0.4

        # Clarity (based on sentence structure)
        sentences = response.split('.')
        avg_sentence_length = word_count / max(len(sentences), 1)
        if 10 <= avg_sentence_length <= 25:
            metrics['clarity'] = 1.0
        elif avg_sentence_length < 10:
            metrics['clarity'] = 0.6
        else:
            metrics['clarity'] = 0.5

        # Completeness (check for structure)
        has_intro = any(response.lower().startswith(w) for w in ['the', 'a', 'this', 'in', 'to'])
        has_conclusion = response.strip().endswith('.')
        metrics['completeness'] = (0.5 if has_intro else 0) + (0.5 if has_conclusion else 0)

        # Relevance (simple keyword check if expected output provided)
        if expected:
            expected_words = set(expected.lower().split())
            response_words = set(response.lower().split())
            overlap = len(expected_words & response_words)
            metrics['relevance'] = min(overlap / max(len(expected_words), 1), 1.0)
        else:
            metrics['relevance'] = 0.7  # Default

        # Accuracy (if ground truth provided)
        if ground_truth:
            # Simple overlap check
            truth_words = set(ground_truth.lower().split())
            response_words = set(response.lower().split())
            overlap = len(truth_words & response_words)
            metrics['accuracy'] = min(overlap / max(len(truth_words), 1), 1.0)
        else:
            metrics['accuracy'] = 0.7  # Default

        return metrics


# ============================================================================
# GENETIC ALGORITHM
# ============================================================================

class GeneticPromptOptimizer:
    """
    Main genetic algorithm for prompt optimization.
    """

    def __init__(
        self,
        population_size: int = 20,
        mutation_rate: float = 0.3,
        crossover_rate: float = 0.7,
        elite_size: int = 2,
        evaluator: Optional[FitnessEvaluator] = None
    ):
        self.population_size = population_size
        self.mutation_rate = mutation_rate
        self.crossover_rate = crossover_rate
        self.elite_size = elite_size
        self.evaluator = evaluator or FitnessEvaluator()

        self.population: List[PromptChromosome] = []
        self.best_chromosome: Optional[PromptChromosome] = None
        self.generation = 0
        self.history: List[Dict[str, Any]] = []

    def initialize_population(self, seed_prompts: List[Dict[str, str]]):
        """
        Initialize the population from seed prompts.

        Args:
            seed_prompts: List of dictionaries with prompt components
        """
        self.population = []

        for seed in seed_prompts:
            genes = []
            for comp_type, content in seed.items():
                genes.append(PromptGene(
                    component_type=comp_type,
                    content=content,
                    mutable=comp_type != 'role'  # Role is usually fixed
                ))
            self.population.append(PromptChromosome(genes=genes, generation=0))

        # Fill remaining population with mutations of seeds
        while len(self.population) < self.population_size:
            base = random.choice(self.population[:len(seed_prompts)])
            mutated = GeneticOperators.mutate(base, self.mutation_rate)
            self.population.append(mutated)

        print(f"Initialized population with {len(self.population)} chromosomes")

    def evolve(
        self,
        test_input: str,
        num_generations: int = 10,
        expected_output: Optional[str] = None,
        verbose: bool = True
    ) -> PromptChromosome:
        """
        Run the genetic algorithm for the specified number of generations.

        Args:
            test_input: Test input for fitness evaluation
            num_generations: Number of generations to evolve
            expected_output: Expected output for evaluation
            verbose: Whether to print progress

        Returns:
            Best chromosome found
        """
        for gen in range(num_generations):
            self.generation = gen

            # Evaluate fitness
            for chromosome in self.population:
                result = self.evaluator.evaluate(
                    chromosome,
                    test_input,
                    expected_output
                )
                chromosome.fitness = result.score

            # Sort by fitness
            self.population.sort(key=lambda c: c.fitness, reverse=True)

            # Track best
            if self.best_chromosome is None or self.population[0].fitness > self.best_chromosome.fitness:
                self.best_chromosome = self.population[0].copy()
                self.best_chromosome.fitness = self.population[0].fitness

            # Record history
            self.history.append({
                'generation': gen,
                'best_fitness': self.population[0].fitness,
                'avg_fitness': np.mean([c.fitness for c in self.population]),
                'best_prompt': self.population[0].to_prompt()[:100] + "..."
            })

            if verbose:
                print(f"Generation {gen + 1}/{num_generations}")
                print(f"  Best fitness: {self.population[0].fitness:.4f}")
                print(f"  Avg fitness: {self.history[-1]['avg_fitness']:.4f}")

            # Check for convergence
            if self.population[0].fitness > 0.95:
                if verbose:
                    print("Convergence reached!")
                break

            # Create next generation
            next_population = []

            # Elitism: keep best chromosomes
            for i in range(self.elite_size):
                elite = self.population[i].copy()
                elite.fitness = self.population[i].fitness
                next_population.append(elite)

            # Generate rest of population
            while len(next_population) < self.population_size:
                # Selection
                parent1, parent2 = GeneticOperators.select_parents(self.population)

                # Crossover
                if random.random() < self.crossover_rate:
                    child1, child2 = GeneticOperators.crossover(parent1, parent2)
                else:
                    child1, child2 = parent1.copy(), parent2.copy()

                # Mutation
                child1 = GeneticOperators.mutate(child1, self.mutation_rate)
                child2 = GeneticOperators.mutate(child2, self.mutation_rate)

                next_population.extend([child1, child2])

            self.population = next_population[:self.population_size]

        return self.best_chromosome

    def get_evolution_summary(self) -> Dict[str, Any]:
        """Get summary of the evolution process."""
        return {
            'total_generations': len(self.history),
            'best_fitness': self.best_chromosome.fitness if self.best_chromosome else 0,
            'fitness_improvement': self.history[-1]['best_fitness'] - self.history[0]['best_fitness'] if self.history else 0,
            'best_prompt': self.best_chromosome.to_prompt() if self.best_chromosome else "",
            'history': self.history
        }


# ============================================================================
# DEMO
# ============================================================================

# Seed prompts for optimization
SEED_PROMPTS = [
    {
        'role': "You are a helpful medical information assistant.",
        'instruction': "Answer the user's medical question based on accurate information.",
        'constraint': "Always recommend consulting a healthcare professional.",
        'format': "Provide a clear, concise response."
    },
    {
        'role': "You are a knowledgeable health advisor.",
        'instruction': "Provide accurate medical information to help users understand health topics.",
        'constraint': "Include appropriate medical disclaimers.",
        'format': "Structure your response with key points."
    },
    {
        'role': "You are an AI medical information specialist.",
        'instruction': "Help users by providing reliable health information.",
        'constraint': "Never provide diagnosis or treatment recommendations.",
        'format': "Be thorough but concise in your explanations."
    }
]


def main():
    """Demo of the Genetic Prompt Optimizer."""
    print("=" * 60)
    print("GENETIC ALGORITHM PROMPT OPTIMIZER")
    print("=" * 60)

    # Initialize optimizer
    optimizer = GeneticPromptOptimizer(
        population_size=10,
        mutation_rate=0.3,
        crossover_rate=0.7,
        elite_size=2
    )

    # Initialize population
    print("\nInitializing population...")
    optimizer.initialize_population(SEED_PROMPTS)

    # Test input for evaluation
    test_input = "What are the common symptoms of type 2 diabetes?"
    expected_output = """Type 2 diabetes symptoms include increased thirst, frequent urination,
    increased hunger, fatigue, blurred vision, slow-healing sores, and frequent infections.
    Please consult a healthcare professional for proper diagnosis."""

    # Show initial prompts
    print("\nInitial prompt samples:")
    for i, chrom in enumerate(optimizer.population[:3]):
        print(f"\n--- Prompt {i + 1} ---")
        print(chrom.to_prompt()[:200] + "...")

    # Run evolution
    print("\n" + "=" * 60)
    print("STARTING EVOLUTION")
    print("=" * 60)

    try:
        best = optimizer.evolve(
            test_input=test_input,
            num_generations=5,
            expected_output=expected_output,
            verbose=True
        )

        # Results
        summary = optimizer.get_evolution_summary()

        print("\n" + "=" * 60)
        print("EVOLUTION RESULTS")
        print("=" * 60)
        print(f"\nTotal generations: {summary['total_generations']}")
        print(f"Best fitness: {summary['best_fitness']:.4f}")
        print(f"Fitness improvement: {summary['fitness_improvement']:.4f}")

        print("\n--- BEST OPTIMIZED PROMPT ---")
        print(summary['best_prompt'])

        # Show fitness history
        print("\n--- FITNESS HISTORY ---")
        for record in summary['history']:
            print(f"Gen {record['generation'] + 1}: Best={record['best_fitness']:.4f}, Avg={record['avg_fitness']:.4f}")

    except Exception as e:
        print(f"\nNote: Full evolution requires GROQ_API_KEY. Error: {e}")
        print("\nShowing population structure instead:")

        for i, chrom in enumerate(optimizer.population[:3]):
            print(f"\n--- Chromosome {i + 1} ---")
            print(f"ID: {chrom.id}")
            print(f"Genes: {len(chrom.genes)}")
            for gene in chrom.genes:
                print(f"  - {gene.component_type}: {gene.content[:50]}...")


if __name__ == "__main__":
    main()
