#!/usr/bin/env python3
"""
Genetic Algorithm Prompt Optimizer - Demo Entry Point
======================================================
Run this script to see the genetic prompt optimization in action.

Usage:
    python main.py
"""

from genetic_optimizer import GeneticPromptOptimizer, SEED_PROMPTS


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
