#!/usr/bin/env python3
"""
Prompt optimization for HellaSwag using various techniques.

Implements:
- Template rewriting and instruction design
- Automatic few-shot selection
- Chain-of-thought prompts
- Self-consistency with k-sample decoding
- Prompt ensembling
"""

import json
import asyncio
import aiohttp
import random
import numpy as np
from typing import List, Dict, Any, Tuple
from pathlib import Path
import argparse
from dataclasses import dataclass
import re
from collections import Counter


@dataclass
class OptimizationResult:
    """Result of a prompt optimization experiment."""
    prompt_template: str
    accuracy: float
    confidence: float
    num_samples: int
    method: str
    details: Dict[str, Any]


class PromptOptimizer:
    """Optimizes prompts for HellaSwag using various techniques."""
    
    def __init__(self, server_url: str = "http://127.0.0.1:8000"):
        self.server_url = server_url
        self.session: Optional[aiohttp.ClientSession] = None
        
        # Prompt templates
        self.templates = {
            "basic": "Complete the following sentence by choosing the most appropriate ending:\n\n{context}\n\nOptions:\nA) {choice_a}\nB) {choice_b}\nC) {choice_c}\nD) {choice_d}\n\nAnswer:",
            
            "cot": "Complete the following sentence by choosing the most appropriate ending. Think step by step:\n\n{context}\n\nOptions:\nA) {choice_a}\nB) {choice_b}\nC) {choice_c}\nD) {choice_d}\n\nLet me think about this:\n1. The context describes: {context}\n2. Looking at the options:\n   A) {choice_a}\n   B) {choice_b}\n   C) {choice_c}\n   D) {choice_d}\n3. The most logical continuation would be:\n\nAnswer:",
            
            "detailed": "You are an expert at understanding context and choosing the most appropriate continuation. Complete the following sentence by selecting the best ending:\n\nContext: {context}\n\nAvailable options:\nA) {choice_a}\nB) {choice_b}\nC) {choice_c}\nD) {choice_d}\n\nConsider the context carefully and choose the option that makes the most sense. Your answer should be just the letter (A, B, C, or D).\n\nAnswer:",
            
            "reasoning": "Analyze the following scenario and choose the most appropriate continuation:\n\nScenario: {context}\n\nPossible continuations:\nA) {choice_a}\nB) {choice_b}\nC) {choice_c}\nD) {choice_d}\n\nThink about what would naturally happen next in this situation. Consider the context, the people involved, and what makes logical sense.\n\nMy reasoning: [Think step by step]\n\nAnswer:",
            
            "commonsense": "Use your commonsense reasoning to complete this sentence:\n\n{context}\n\nWhich of these options makes the most sense?\nA) {choice_a}\nB) {choice_b}\nC) {choice_c}\nD) {choice_d}\n\nThink about what would realistically happen next in this situation.\n\nAnswer:"
        }
    
    async def __aenter__(self):
        """Async context manager entry."""
        self.session = aiohttp.ClientSession(
            timeout=aiohttp.ClientTimeout(total=60),
            connector=aiohttp.TCPConnector(limit=10)
        )
        return self
    
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """Async context manager exit."""
        if self.session:
            await self.session.close()
    
    async def make_request(self, prompt: str, temperature: float = 0.0, 
                          max_tokens: int = 50, num_samples: int = 1) -> List[Dict[str, Any]]:
        """Make request to vLLM server."""
        payload = {
            "prompt": prompt,
            "temperature": temperature,
            "top_p": 0.9,
            "max_tokens": max_tokens,
            "stop": ["\n\n", "Context:", "Options:", "Answer:"]
        }
        
        results = []
        for _ in range(num_samples):
            try:
                async with self.session.post(
                    f"{self.server_url}/generate",
                    json=payload
                ) as response:
                    if response.status == 200:
                        data = await response.json()
                        results.append({
                            "text": data.get("text", "").strip(),
                            "success": True
                        })
                    else:
                        results.append({
                            "text": "",
                            "success": False,
                            "error": f"HTTP {response.status}"
                        })
            except Exception as e:
                results.append({
                    "text": "",
                    "success": False,
                    "error": str(e)
                })
        
        return results
    
    def format_prompt(self, template: str, context: str, choices: List[str]) -> str:
        """Format prompt template with context and choices."""
        return template.format(
            context=context,
            choice_a=choices[0],
            choice_b=choices[1],
            choice_c=choices[2],
            choice_d=choices[3]
        )
    
    def add_few_shot_examples(self, template: str, examples: List[Dict[str, Any]]) -> str:
        """Add few-shot examples to prompt template."""
        few_shot_text = "Here are some examples:\n\n"
        
        for i, example in enumerate(examples):
            context = example['context']
            choices = example['choices']
            correct_choice = chr(ord('A') + example['label'])
            
            example_text = f"Example {i+1}:\n{context}\n\nOptions:\nA) {choices[0]}\nB) {choices[1]}\nC) {choices[2]}\nD) {choices[3]}\n\nAnswer: {correct_choice}\n\n"
            few_shot_text += example_text
        
        # Insert few-shot examples before the main question
        if "{context}" in template:
            template = template.replace("{context}", few_shot_text + "{context}")
        
        return template
    
    def extract_answer(self, response: str) -> str:
        """Extract answer choice from response."""
        response = response.strip().upper()
        
        # Look for A, B, C, D in the response
        choices = ['A', 'B', 'C', 'D']
        for choice in choices:
            if choice in response:
                return choice
        
        # If no clear choice found, return the first character
        if response:
            return response[0]
        
        return 'A'  # Default fallback
    
    def calculate_accuracy(self, predictions: List[str], labels: List[int]) -> float:
        """Calculate accuracy given predictions and labels."""
        if len(predictions) != len(labels):
            return 0.0
        
        correct = 0
        for pred, label in zip(predictions, labels):
            if pred == chr(ord('A') + label):
                correct += 1
        
        return correct / len(predictions)
    
    async def test_template(self, template: str, test_data: List[Dict[str, Any]], 
                           temperature: float = 0.0, num_samples: int = 1) -> OptimizationResult:
        """Test a prompt template on test data."""
        predictions = []
        labels = []
        
        for item in test_data:
            prompt = self.format_prompt(template, item['context'], item['choices'])
            
            # Make request
            responses = await self.make_request(prompt, temperature, num_samples=num_samples)
            
            # Extract answers
            answers = [self.extract_answer(r['text']) for r in responses if r['success']]
            
            if answers:
                # Use majority vote for multiple samples
                if len(answers) > 1:
                    answer_counts = Counter(answers)
                    prediction = answer_counts.most_common(1)[0][0]
                else:
                    prediction = answers[0]
            else:
                prediction = 'A'  # Default fallback
            
            predictions.append(prediction)
            labels.append(item['label'])
        
        accuracy = self.calculate_accuracy(predictions, labels)
        
        return OptimizationResult(
            prompt_template=template,
            accuracy=accuracy,
            confidence=accuracy,  # Simple confidence based on accuracy
            num_samples=num_samples,
            method="template_test",
            details={
                "predictions": predictions,
                "labels": labels,
                "temperature": temperature
            }
        )
    
    async def test_self_consistency(self, template: str, test_data: List[Dict[str, Any]], 
                                  k_samples: int = 5, temperature: float = 0.7) -> OptimizationResult:
        """Test self-consistency with k-sample decoding."""
        predictions = []
        labels = []
        confidences = []
        
        for item in test_data:
            prompt = self.format_prompt(template, item['context'], item['choices'])
            
            # Generate k samples
            responses = await self.make_request(prompt, temperature, num_samples=k_samples)
            
            # Extract answers
            answers = [self.extract_answer(r['text']) for r in responses if r['success']]
            
            if answers:
                # Majority vote
                answer_counts = Counter(answers)
                most_common = answer_counts.most_common(1)[0]
                prediction = most_common[0]
                confidence = most_common[1] / len(answers)  # Fraction of samples agreeing
            else:
                prediction = 'A'
                confidence = 0.0
            
            predictions.append(prediction)
            labels.append(item['label'])
            confidences.append(confidence)
        
        accuracy = self.calculate_accuracy(predictions, labels)
        avg_confidence = np.mean(confidences)
        
        return OptimizationResult(
            prompt_template=template,
            accuracy=accuracy,
            confidence=avg_confidence,
            num_samples=k_samples,
            method="self_consistency",
            details={
                "predictions": predictions,
                "labels": labels,
                "confidences": confidences,
                "temperature": temperature
            }
        )
    
    async def test_prompt_ensembling(self, templates: List[str], test_data: List[Dict[str, Any]], 
                                   temperature: float = 0.0) -> OptimizationResult:
        """Test prompt ensembling across multiple templates."""
        all_predictions = []
        
        for template in templates:
            result = await self.test_template(template, test_data, temperature)
            all_predictions.append(result.details['predictions'])
        
        # Ensemble predictions (majority vote across templates)
        ensemble_predictions = []
        labels = [item['label'] for item in test_data]
        
        for i in range(len(test_data)):
            template_votes = [preds[i] for preds in all_predictions]
            vote_counts = Counter(template_votes)
            ensemble_prediction = vote_counts.most_common(1)[0][0]
            ensemble_predictions.append(ensemble_prediction)
        
        accuracy = self.calculate_accuracy(ensemble_predictions, labels)
        
        return OptimizationResult(
            prompt_template="ensemble",
            accuracy=accuracy,
            confidence=accuracy,
            num_samples=len(templates),
            method="prompt_ensembling",
            details={
                "predictions": ensemble_predictions,
                "labels": labels,
                "template_predictions": all_predictions,
                "templates_used": templates
            }
        )
    
    async def optimize_hyperparameters(self, template: str, test_data: List[Dict[str, Any]], 
                                     optimization_data: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Optimize hyperparameters using optimization data."""
        best_accuracy = 0.0
        best_params = {}
        
        # Test different temperature values
        temperatures = [0.0, 0.1, 0.3, 0.5, 0.7]
        k_samples = [1, 3, 5, 7]
        
        for temp in temperatures:
            for k in k_samples:
                if k == 1:
                    result = await self.test_template(template, optimization_data, temp, k)
                else:
                    result = await self.test_self_consistency(template, optimization_data, k, temp)
                
                if result.accuracy > best_accuracy:
                    best_accuracy = result.accuracy
                    best_params = {
                        "temperature": temp,
                        "k_samples": k,
                        "accuracy": result.accuracy,
                        "method": result.method
                    }
        
        return best_params
    
    async def run_optimization_experiments(self, few_shot_examples: List[Dict[str, Any]], 
                                         optimization_data: List[Dict[str, Any]], 
                                         test_data: List[Dict[str, Any]]) -> List[OptimizationResult]:
        """Run all optimization experiments."""
        results = []
        
        print("🔬 Running prompt optimization experiments...")
        
        # Test basic templates
        print("  Testing basic templates...")
        for name, template in self.templates.items():
            result = await self.test_template(template, optimization_data)
            result.method = f"template_{name}"
            results.append(result)
            print(f"    {name}: {result.accuracy:.3f}")
        
        # Test few-shot templates
        print("  Testing few-shot templates...")
        for name, template in self.templates.items():
            few_shot_template = self.add_few_shot_examples(template, few_shot_examples)
            result = await self.test_template(few_shot_template, optimization_data)
            result.method = f"few_shot_{name}"
            results.append(result)
            print(f"    few_shot_{name}: {result.accuracy:.3f}")
        
        # Test self-consistency
        print("  Testing self-consistency...")
        best_template = max(results, key=lambda r: r.accuracy)
        sc_result = await self.test_self_consistency(best_template.prompt_template, optimization_data)
        results.append(sc_result)
        print(f"    self_consistency: {sc_result.accuracy:.3f}")
        
        # Test prompt ensembling
        print("  Testing prompt ensembling...")
        ensemble_templates = [result.prompt_template for result in results[:3]]  # Top 3 templates
        ensemble_result = await self.test_prompt_ensembling(ensemble_templates, optimization_data)
        results.append(ensemble_result)
        print(f"    prompt_ensembling: {ensemble_result.accuracy:.3f}")
        
        # Optimize hyperparameters for best method
        print("  Optimizing hyperparameters...")
        best_result = max(results, key=lambda r: r.accuracy)
        best_params = await self.optimize_hyperparameters(
            best_result.prompt_template, test_data, optimization_data
        )
        print(f"    Best params: {best_params}")
        
        return results, best_params


async def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(description="Optimize prompts for HellaSwag")
    parser.add_argument("--server", default="http://127.0.0.1:8000", help="Server URL")
    parser.add_argument("--data-dir", default="data", help="Data directory")
    
    args = parser.parse_args()
    
    # Load data
    data_dir = Path(args.data_dir)
    with open(data_dir / 'hellaswag_processed.json', 'r') as f:
        data = json.load(f)
    
    few_shot_examples = data['few_shot_examples']
    optimization_data = data['optimization_data']
    test_data = data['test_data']
    
    print(f"📊 Loaded {len(few_shot_examples)} few-shot examples")
    print(f"📊 Loaded {len(optimization_data)} optimization examples")
    print(f"📊 Loaded {len(test_data)} test examples")
    
    # Run optimization
    async with PromptOptimizer(args.server) as optimizer:
        results, best_params = await optimizer.run_optimization_experiments(
            few_shot_examples, optimization_data, test_data
        )
    
    # Save results
    results_data = {
        "results": [
            {
                "method": r.method,
                "accuracy": r.accuracy,
                "confidence": r.confidence,
                "num_samples": r.num_samples,
                "details": r.details
            }
            for r in results
        ],
        "best_params": best_params,
        "best_result": max(results, key=lambda r: r.accuracy).__dict__
    }
    
    with open(data_dir / 'optimization_results.json', 'w') as f:
        json.dump(results_data, f, indent=2)
    
    print(f"\n✅ Optimization complete!")
    print(f"📊 Best accuracy: {max(results, key=lambda r: r.accuracy).accuracy:.3f}")
    print(f"📁 Results saved to {data_dir}/optimization_results.json")


if __name__ == "__main__":
    asyncio.run(main())
