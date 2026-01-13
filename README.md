# Genetic Algorithm Prompt Optimizer

An evolutionary approach to prompt engineering. Uses genetic algorithms to automatically optimize LLM prompts for better performance on specific tasks.

## Overview

Instead of manually iterating on prompts, this tool evolves them automatically using:
- **Genetic representation**: Prompts as chromosomes with modular genes
- **Fitness evaluation**: LLM-based scoring against test cases
- **Evolution**: Selection, crossover, and mutation operators
- **Convergence**: Automatic stopping when optimal prompts are found

## How It Works

```
┌─────────────────────────────────────────────────────────────┐
│                    GENETIC ALGORITHM                        │
├─────────────────────────────────────────────────────────────┤
│  1. Initialize population from seed prompts                 │
│  2. Evaluate fitness using LLM responses                    │
│  3. Select best performers (tournament selection)           │
│  4. Apply crossover (combine parent prompts)                │
│  5. Apply mutations (word replacement, tone shift, etc.)    │
│  6. Repeat until convergence or max generations             │
└─────────────────────────────────────────────────────────────┘
```

## Features

### Prompt Representation

Prompts are decomposed into evolvable components:

| Component | Description | Example |
|-----------|-------------|---------|
| `role` | System persona | "You are a medical assistant" |
| `instruction` | Main task | "Answer health questions accurately" |
| `constraint` | Limitations | "Always recommend consulting a doctor" |
| `format` | Output structure | "Use bullet points for clarity" |
| `context` | Background info | "The user may be concerned about..." |
| `example` | Few-shot examples | "Q: ... A: ..." |

### Mutation Types

| Mutation | Effect |
|----------|--------|
| Word Replacement | Swap words with synonyms/modifiers |
| Sentence Reorder | Shuffle instruction order |
| Add Emphasis | Insert importance markers |
| Tone Shift | Formal/casual language adjustment |
| Specificity Change | Add/remove detail instructions |

### Fitness Evaluation

Responses are scored on multiple criteria:
- **Relevance** (30%): Keyword overlap with expected output
- **Completeness** (25%): Structural elements present
- **Clarity** (20%): Sentence length and readability
- **Conciseness** (15%): Optimal response length
- **Accuracy** (10%): Match with ground truth

## Installation

```bash
pip install -r requirements.txt
```

### Requirements
- NumPy >= 1.24.0
- Requests >= 2.28.0
- python-dotenv >= 1.0.0

### API Key

Set your Groq API key:
```bash
export GROQ_API_KEY="your-api-key-here"
```

Or create a `.env` file:
```
GROQ_API_KEY=your-api-key-here
```

## Project Structure

```
06-genetic-prompt-optimizer/
├── main.py                       # Entry point
├── genetic_optimizer/
│   ├── __init__.py              # Package exports
│   ├── models.py                # PromptGene, PromptChromosome, EvaluationResult
│   ├── operators.py             # GeneticOperators (mutation, crossover, selection)
│   ├── evaluator.py             # FitnessEvaluator with LLM integration
│   ├── optimizer.py             # GeneticPromptOptimizer main class
│   └── data/
│       ├── __init__.py
│       └── seed_prompts.py      # Sample seed prompts
├── requirements.txt
└── README.md
```

## Usage

### Quick Start

```bash
python main.py
```

### Custom Optimization

```python
from genetic_optimizer import (
    GeneticPromptOptimizer,
    FitnessEvaluator,
    SEED_PROMPTS
)

# Initialize with custom parameters
optimizer = GeneticPromptOptimizer(
    population_size=20,
    mutation_rate=0.3,
    crossover_rate=0.7,
    elite_size=2
)

# Define seed prompts
seed_prompts = [
    {
        'role': "You are a code reviewer.",
        'instruction': "Review the code for bugs and improvements.",
        'constraint': "Focus on security and performance.",
        'format': "List issues with severity levels."
    },
    # Add more variants...
]

# Initialize population
optimizer.initialize_population(seed_prompts)

# Run evolution
best_prompt = optimizer.evolve(
    test_input="Review this Python function: def add(a, b): return a + b",
    num_generations=10,
    expected_output="The function is simple and correct...",
    verbose=True
)

# Get results
print(best_prompt.to_prompt())
print(f"Fitness: {best_prompt.fitness}")
```

### Custom Fitness Evaluator

```python
from genetic_optimizer import FitnessEvaluator

evaluator = FitnessEvaluator(
    llm_provider="groq",
    api_key="your-key",
    evaluation_criteria={
        'relevance': 0.4,
        'accuracy': 0.3,
        'clarity': 0.2,
        'conciseness': 0.1
    }
)

optimizer = GeneticPromptOptimizer(evaluator=evaluator)
```

## Configuration

### Optimizer Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `population_size` | 20 | Number of prompts per generation |
| `mutation_rate` | 0.3 | Probability of mutation per gene |
| `crossover_rate` | 0.7 | Probability of crossover vs. cloning |
| `elite_size` | 2 | Best prompts preserved unchanged |

### Evolution Settings

```python
best = optimizer.evolve(
    test_input="...",           # Input to test prompts against
    num_generations=10,         # Max generations
    expected_output="...",      # Target output for fitness
    verbose=True                # Print progress
)
```

## Example Output

```
============================================================
GENETIC ALGORITHM PROMPT OPTIMIZER
============================================================

Initializing population...
Initialized population with 10 chromosomes

============================================================
STARTING EVOLUTION
============================================================

Generation 1/10
  Best fitness: 0.6234
  Avg fitness: 0.5127

Generation 2/10
  Best fitness: 0.7156
  Avg fitness: 0.5843

...

Generation 8/10
  Best fitness: 0.9523
  Avg fitness: 0.8234

Convergence reached!

============================================================
EVOLUTION RESULTS
============================================================

Total generations: 8
Best fitness: 0.9523
Fitness improvement: 0.3289

--- BEST OPTIMIZED PROMPT ---
You are a knowledgeable health advisor.

Provide accurate medical information to help users understand
health topics. This is crucial: Be specific and provide examples.

Include appropriate medical disclaimers. Focus on key details.

Structure your response with key points. Prioritize accuracy
over completeness.
```

## Algorithm Details

### Selection: Tournament Selection
```
For each parent needed:
  1. Randomly select k individuals
  2. Return the fittest among them
```

### Crossover: Uniform Crossover
```
For each gene type:
  1. Randomly select from parent1 or parent2
  2. Assign to child
```

### Mutation: Multi-type
```
For each mutable gene:
  1. With probability mutation_rate:
     - Randomly select mutation type
     - Apply mutation to gene content
```

## Use Cases

- **Task-specific optimization**: Fine-tune prompts for classification, summarization, Q&A
- **A/B testing at scale**: Automatically test prompt variants
- **Domain adaptation**: Evolve prompts for medical, legal, technical domains
- **Prompt compression**: Evolve shorter prompts with same performance

## Extending the Project

### Add New Mutation Types
```python
class MutationType(Enum):
    # ... existing types
    CUSTOM_MUTATION = "custom"

# In GeneticOperators._apply_mutation:
elif mutation_type == MutationType.CUSTOM_MUTATION:
    # Your mutation logic
    return modified_text
```

### Custom LLM Provider
```python
def _call_llm(self, system_prompt: str, user_input: str) -> str:
    if self.llm_provider == "openai":
        # OpenAI API call
    elif self.llm_provider == "anthropic":
        # Anthropic API call
```

## License

MIT License
