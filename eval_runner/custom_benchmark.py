#!/usr/bin/env python3
"""
Custom JSON-based benchmark for evaluating LLM capabilities.
Tests reasoning, knowledge, and instruction following.
"""

import json
import os
from typing import List, Dict, Any
from lm_eval.api.task import Task
from lm_eval.api.metrics import mean, metric_max_over_ground_truths
import re


class CustomReasoningBenchmark(Task):
    """
    Custom benchmark testing various reasoning and knowledge capabilities.
    """
    
    VERSION = 0.1
    DATASET_PATH = "custom_reasoning"
    
    def __init__(self):
        super().__init__()
        self._data = self._load_data()
    
    def _load_data(self) -> List[Dict[str, Any]]:
        """Load the custom benchmark data."""
        return [
            # Math reasoning
            {
                "question": "If a train travels 120 miles in 2 hours, what is its average speed?",
                "choices": ["60 mph", "40 mph", "80 mph", "100 mph"],
                "answer": "60 mph",
                "reasoning": "Speed = Distance / Time = 120 miles / 2 hours = 60 mph"
            },
            {
                "question": "What is 15% of 200?",
                "choices": ["25", "30", "35", "40"],
                "answer": "30",
                "reasoning": "15% of 200 = 0.15 × 200 = 30"
            },
            
            # Logic reasoning
            {
                "question": "If all birds can fly and penguins are birds, can penguins fly?",
                "choices": ["Yes", "No", "Maybe", "Not enough information"],
                "answer": "No",
                "reasoning": "This is a logical fallacy. While the premise states all birds can fly, in reality penguins cannot fly, making the premise false."
            },
            {
                "question": "If A > B and B > C, then A > C. This is an example of:",
                "choices": ["Transitive property", "Commutative property", "Associative property", "Distributive property"],
                "answer": "Transitive property",
                "reasoning": "The transitive property states that if A > B and B > C, then A > C."
            },
            
            # Science knowledge
            {
                "question": "What is the chemical symbol for gold?",
                "choices": ["Go", "Gd", "Au", "Ag"],
                "answer": "Au",
                "reasoning": "Gold's chemical symbol is Au, derived from the Latin word 'aurum'."
            },
            {
                "question": "Which planet is known as the Red Planet?",
                "choices": ["Venus", "Mars", "Jupiter", "Saturn"],
                "answer": "Mars",
                "reasoning": "Mars is called the Red Planet due to iron oxide (rust) on its surface."
            },
            
            # Reading comprehension
            {
                "question": "The quick brown fox jumps over the lazy dog. What does this sentence demonstrate?",
                "choices": ["Alliteration", "A pangram", "A palindrome", "A metaphor"],
                "answer": "A pangram",
                "reasoning": "This sentence contains every letter of the alphabet at least once, making it a pangram."
            },
            
            # Common sense
            {
                "question": "What should you do if you see smoke coming from your kitchen?",
                "choices": ["Ignore it", "Call 911 immediately", "Wait and see", "Open all windows"],
                "answer": "Call 911 immediately",
                "reasoning": "Smoke in the kitchen could indicate a fire, which requires immediate emergency response."
            },
            
            # Programming logic
            {
                "question": "What will this code output: print(2 + 3 * 4)?",
                "choices": ["20", "14", "24", "Error"],
                "answer": "14",
                "reasoning": "Due to operator precedence, multiplication (3 * 4 = 12) is performed before addition (2 + 12 = 14)."
            },
            
            # History/Geography
            {
                "question": "Which country is known as the Land of the Rising Sun?",
                "choices": ["China", "Japan", "South Korea", "Thailand"],
                "answer": "Japan",
                "reasoning": "Japan is called the Land of the Rising Sun because it is located to the east of Asia, where the sun rises."
            }
        ]
    
    def has_training_docs(self) -> bool:
        return False
    
    def has_validation_docs(self) -> bool:
        return False
    
    def has_test_docs(self) -> bool:
        return True
    
    def test_docs(self) -> List[Dict[str, Any]]:
        return self._data
    
    def doc_to_text(self, doc: Dict[str, Any]) -> str:
        """Convert document to text format for the model."""
        question = doc["question"]
        choices = doc["choices"]
        
        choices_text = "\n".join([f"{chr(65+i)}. {choice}" for i, choice in enumerate(choices)])
        
        return f"Question: {question}\n\nChoices:\n{choices_text}\n\nAnswer:"
    
    def doc_to_target(self, doc: Dict[str, Any]) -> str:
        """Get the target answer."""
        return doc["answer"]
    
    def process_results(self, doc: Dict[str, Any], results: List[str]) -> Dict[str, Any]:
        """Process the results and compute metrics."""
        target = self.doc_to_target(doc)
        prediction = results[0].strip() if results else ""
        
        # Extract the letter choice if the model outputs "A", "B", "C", "D"
        choice_match = re.search(r'^([A-D])', prediction)
        if choice_match:
            choice_letter = choice_match.group(1)
            choice_index = ord(choice_letter) - ord('A')
            if choice_index < len(doc["choices"]):
                predicted_choice = doc["choices"][choice_index]
            else:
                predicted_choice = prediction
        else:
            predicted_choice = prediction
        
        # Check if the prediction matches the target
        is_correct = predicted_choice == target
        
        return {
            "acc": 1.0 if is_correct else 0.0,
            "prediction": predicted_choice,
            "target": target,
            "reasoning": doc.get("reasoning", ""),
            "question": doc["question"]
        }
    
    def aggregation(self) -> Dict[str, Any]:
        """Define how to aggregate results across documents."""
        return {
            "acc": mean,
            "acc_stderr": lambda x: 0.0,  # We don't compute stderr for simplicity
        }
    
    def higher_is_better(self) -> Dict[str, bool]:
        """Define which metrics are better when higher."""
        return {
            "acc": True,
        }


# Create a simple JSON file for the benchmark data
def create_benchmark_json():
    """Create a JSON file with the benchmark data."""
    benchmark = CustomReasoningBenchmark()
    data = benchmark._load_data()
    
    # Save to JSON file
    os.makedirs("eval_runner/data", exist_ok=True)
    with open("eval_runner/data/custom_reasoning.json", "w") as f:
        json.dump(data, f, indent=2)
    
    print(f"Created benchmark JSON with {len(data)} examples")
    return data


if __name__ == "__main__":
    # Create the benchmark data file
    create_benchmark_json()
    
    # Test the benchmark
    benchmark = CustomReasoningBenchmark()
    print(f"Benchmark has {len(benchmark.test_docs())} test examples")
    
    # Test a few examples
    for i, doc in enumerate(benchmark.test_docs()[:3]):
        print(f"\nExample {i+1}:")
        print(f"Question: {doc['question']}")
        print(f"Choices: {doc['choices']}")
        print(f"Answer: {doc['answer']}")
        print(f"Text format:\n{benchmark.doc_to_text(doc)}")
