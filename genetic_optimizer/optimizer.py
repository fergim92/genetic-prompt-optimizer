"""
Main genetic algorithm for prompt optimization.
"""

import random
from typing import List, Dict, Any, Optional
import numpy as np

from .models import PromptGene, PromptChromosome
from .operators import GeneticOperators
from .evaluator import FitnessEvaluator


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
