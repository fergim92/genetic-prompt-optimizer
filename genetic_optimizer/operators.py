"""
Genetic operators for prompt evolution.
"""

import random
from typing import List, Tuple

from .models import PromptGene, PromptChromosome, MutationType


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
