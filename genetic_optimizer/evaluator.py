"""
Fitness evaluation for prompt chromosomes.
"""

import os
from typing import Dict, Optional
import requests

from .models import PromptChromosome, EvaluationResult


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
