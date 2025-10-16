#!/usr/bin/env python3
"""
Inference script for optimized HellaSwag evaluation.

Implements:
- Decoding optimization (temperature, top-p, top-k tuning)
- Stop-sequence refinement
- Output normalization and regex-based mapping
- Confidence calibration using logprobs
- Statistical significance testing
"""

import json
import asyncio
import aiohttp
import numpy as np
import random
from typing import List, Dict, Any, Tuple, Optional
from pathlib import Path
import argparse
from dataclasses import dataclass
import re
from collections import Counter
from scipy import stats
import math


@dataclass
class InferenceResult:
    """Result of inference on a single example."""
    example_id: str
    context: str
    choices: List[str]
    true_label: int
    prediction: str
    confidence: float
    logprobs: Optional[List[float]] = None
    raw_response: str = ""
    method: str = ""


class OptimizedInference:
    """Optimized inference for HellaSwag with various techniques."""
    
    def __init__(self, server_url: str = "http://127.0.0.1:8000"):
        self.server_url = server_url
        self.session: Optional[aiohttp.ClientSession] = None
        
        # Optimized parameters (to be loaded from optimization results)
        self.optimized_params = {
            "temperature": 0.0,
            "top_p": 0.9,
            "top_k": 40,
            "max_tokens": 50,
            "k_samples": 5,
            "stop_sequences": ["\n\n", "Context:", "Options:", "Answer:"]
        }
        
        # Output normalization patterns
        self.normalization_patterns = [
            r'[A-D]',  # Direct A, B, C, D
            r'option\s*([A-D])',  # "option A"
            r'choice\s*([A-D])',  # "choice A"
            r'answer\s*([A-D])',  # "answer A"
            r'([A-D])\)',  # "A)"
            r'^([A-D])',  # Start with A, B, C, D
        ]
    
    async def __aenter__(self):
        """Async context manager entry."""
        self.session = aiohttp.ClientSession(
            timeout=aiohttp.ClientTimeout(total=120),
            connector=aiohttp.TCPConnector(limit=20)
        )
        return self
    
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """Async context manager exit."""
        if self.session:
            await self.session.close()
    
    def load_optimized_params(self, results_file: str):
        """Load optimized parameters from optimization results."""
        with open(results_file, 'r') as f:
            results = json.load(f)
        
        if 'best_params' in results:
            params = results['best_params']
            self.optimized_params.update({
                "temperature": params.get("temperature", 0.0),
                "k_samples": params.get("k_samples", 1),
            })
        
        print(f"🔧 Loaded optimized parameters: {self.optimized_params}")
    
    async def make_request(self, prompt: str, temperature: float = None, 
                          top_p: float = None, top_k: int = None,
                          max_tokens: int = None, stop: List[str] = None) -> Dict[str, Any]:
        """Make optimized request to vLLM server."""
        params = self.optimized_params.copy()
        
        # Override with provided parameters
        if temperature is not None:
            params["temperature"] = temperature
        if top_p is not None:
            params["top_p"] = top_p
        if top_k is not None:
            params["top_k"] = top_k
        if max_tokens is not None:
            params["max_tokens"] = max_tokens
        if stop is not None:
            params["stop"] = stop
        
        payload = {
            "prompt": prompt,
            "temperature": params["temperature"],
            "top_p": params["top_p"],
            "top_k": params["top_k"],
            "max_tokens": params["max_tokens"],
            "stop": params["stop_sequences"]
        }
        
        try:
            async with self.session.post(
                f"{self.server_url}/generate",
                json=payload
            ) as response:
                if response.status == 200:
                    data = await response.json()
                    return {
                        "text": data.get("text", "").strip(),
                        "success": True,
                        "raw_response": data
                    }
                else:
                    return {
                        "text": "",
                        "success": False,
                        "error": f"HTTP {response.status}: {await response.text()}"
                    }
        except Exception as e:
            return {
                "text": "",
                "success": False,
                "error": str(e)
            }
    
    def normalize_output(self, response: str) -> str:
        """Normalize output using regex patterns."""
        response = response.strip().upper()
        
        # Try each normalization pattern
        for pattern in self.normalization_patterns:
            match = re.search(pattern, response)
            if match:
                return match.group(1) if match.groups() else match.group(0)
        
        # Fallback: return first A, B, C, D found
        for char in response:
            if char in 'ABCD':
                return char
        
        # Final fallback
        return 'A'
    
    def calculate_confidence_from_logprobs(self, logprobs: List[float]) -> float:
        """Calculate confidence from logprobs."""
        if not logprobs:
            return 0.0
        
        # Convert logprobs to probabilities
        probs = [math.exp(lp) for lp in logprobs]
        
        # Normalize probabilities
        total_prob = sum(probs)
        if total_prob == 0:
            return 0.0
        
        probs = [p / total_prob for p in probs]
        
        # Confidence is the maximum probability
        return max(probs)
    
    def calculate_confidence_from_entropy(self, logprobs: List[float]) -> float:
        """Calculate confidence from entropy of logprobs."""
        if not logprobs:
            return 0.0
        
        # Convert logprobs to probabilities
        probs = [math.exp(lp) for lp in logprobs]
        
        # Normalize probabilities
        total_prob = sum(probs)
        if total_prob == 0:
            return 0.0
        
        probs = [p / total_prob for p in probs]
        
        # Calculate entropy
        entropy = -sum(p * math.log(p + 1e-10) for p in probs if p > 0)
        
        # Convert entropy to confidence (lower entropy = higher confidence)
        max_entropy = math.log(len(probs))
        confidence = 1.0 - (entropy / max_entropy)
        
        return max(0.0, min(1.0, confidence))
    
    async def single_inference(self, prompt: str, method: str = "single") -> InferenceResult:
        """Single inference with optimized parameters."""
        response = await self.make_request(prompt)
        
        if not response["success"]:
            return InferenceResult(
                example_id="",
                context="",
                choices=[],
                true_label=0,
                prediction="A",
                confidence=0.0,
                raw_response=response.get("error", ""),
                method=method
            )
        
        # Normalize output
        prediction = self.normalize_output(response["text"])
        
        # Calculate confidence (simplified for now)
        confidence = 0.8 if prediction in "ABCD" else 0.0
        
        return InferenceResult(
            example_id="",
            context="",
            choices=[],
            true_label=0,
            prediction=prediction,
            confidence=confidence,
            raw_response=response["text"],
            method=method
        )
    
    async def self_consistency_inference(self, prompt: str, k_samples: int = None) -> InferenceResult:
        """Self-consistency inference with k samples."""
        if k_samples is None:
            k_samples = self.optimized_params["k_samples"]
        
        # Generate k samples
        responses = []
        for _ in range(k_samples):
            response = await self.make_request(prompt)
            if response["success"]:
                responses.append(response)
        
        if not responses:
            return InferenceResult(
                example_id="",
                context="",
                choices=[],
                true_label=0,
                prediction="A",
                confidence=0.0,
                raw_response="",
                method="self_consistency"
            )
        
        # Extract predictions
        predictions = [self.normalize_output(r["text"]) for r in responses]
        
        # Majority vote
        prediction_counts = Counter(predictions)
        most_common = prediction_counts.most_common(1)[0]
        prediction = most_common[0]
        confidence = most_common[1] / len(predictions)
        
        return InferenceResult(
            example_id="",
            context="",
            choices=[],
            true_label=0,
            prediction=prediction,
            confidence=confidence,
            raw_response="; ".join([r["text"] for r in responses]),
            method="self_consistency"
        )
    
    async def confidence_filtered_inference(self, prompt: str, confidence_threshold: float = 0.7) -> InferenceResult:
        """Inference with confidence filtering."""
        # Generate multiple samples
        responses = []
        for _ in range(5):  # Generate 5 samples
            response = await self.make_request(prompt)
            if response["success"]:
                responses.append(response)
        
        if not responses:
            return InferenceResult(
                example_id="",
                context="",
                choices=[],
                true_label=0,
                prediction="A",
                confidence=0.0,
                raw_response="",
                method="confidence_filtered"
            )
        
        # Extract predictions and calculate confidences
        predictions = []
        confidences = []
        
        for response in responses:
            prediction = self.normalize_output(response["text"])
            predictions.append(prediction)
            
            # Simple confidence based on response length and clarity
            text = response["text"].strip()
            if len(text) == 1 and text in "ABCD":
                conf = 0.9
            elif text in "ABCD":
                conf = 0.8
            else:
                conf = 0.5
            
            confidences.append(conf)
        
        # Filter by confidence threshold
        high_conf_predictions = [
            pred for pred, conf in zip(predictions, confidences)
            if conf >= confidence_threshold
        ]
        
        if high_conf_predictions:
            # Use majority vote among high-confidence predictions
            prediction_counts = Counter(high_conf_predictions)
            most_common = prediction_counts.most_common(1)[0]
            prediction = most_common[0]
            confidence = most_common[1] / len(high_conf_predictions)
        else:
            # Fallback to all predictions
            prediction_counts = Counter(predictions)
            most_common = prediction_counts.most_common(1)[0]
            prediction = most_common[0]
            confidence = most_common[1] / len(predictions)
        
        return InferenceResult(
            example_id="",
            context="",
            choices=[],
            true_label=0,
            prediction=prediction,
            confidence=confidence,
            raw_response="; ".join([r["text"] for r in responses]),
            method="confidence_filtered"
        )
    
    async def evaluate_on_data(self, test_data: List[Dict[str, Any]], 
                              method: str = "self_consistency") -> List[InferenceResult]:
        """Evaluate on test data using specified method."""
        results = []
        
        print(f"🔬 Evaluating using {method} method...")
        
        for i, item in enumerate(test_data):
            if i % 10 == 0:
                print(f"  Progress: {i}/{len(test_data)}")
            
            # Format prompt (using the best template from optimization)
            context = item['context']
            choices = item['choices']
            
            prompt = f"""Complete the following sentence by choosing the most appropriate ending. Think step by step:

{context}

Options:
A) {choices[0]}
B) {choices[1]}
C) {choices[2]}
D) {choices[3]}

Let me think about this:
1. The context describes: {context}
2. Looking at the options:
   A) {choices[0]}
   B) {choices[1]}
   C) {choices[2]}
   D) {choices[3]}
3. The most logical continuation would be:

Answer:"""
            
            # Run inference based on method
            if method == "single":
                result = await self.single_inference(prompt)
            elif method == "self_consistency":
                result = await self.self_consistency_inference(prompt)
            elif method == "confidence_filtered":
                result = await self.confidence_filtered_inference(prompt)
            else:
                result = await self.single_inference(prompt)
            
            # Fill in example details
            result.example_id = item.get('id', str(i))
            result.context = context
            result.choices = choices
            result.true_label = item['label']
            
            results.append(result)
        
        return results
    
    def calculate_metrics(self, results: List[InferenceResult]) -> Dict[str, float]:
        """Calculate evaluation metrics."""
        if not results:
            return {"accuracy": 0.0, "confidence": 0.0}
        
        # Calculate accuracy
        correct = 0
        total = len(results)
        
        for result in results:
            if result.prediction == chr(ord('A') + result.true_label):
                correct += 1
        
        accuracy = correct / total
        
        # Calculate average confidence
        avg_confidence = np.mean([r.confidence for r in results])
        
        # Calculate confidence-weighted accuracy
        conf_weighted_correct = 0
        total_confidence = 0
        
        for result in results:
            if result.prediction == chr(ord('A') + result.true_label):
                conf_weighted_correct += result.confidence
            total_confidence += result.confidence
        
        conf_weighted_accuracy = conf_weighted_correct / total_confidence if total_confidence > 0 else 0.0
        
        return {
            "accuracy": accuracy,
            "confidence": avg_confidence,
            "confidence_weighted_accuracy": conf_weighted_accuracy,
            "total_examples": total,
            "correct_examples": correct
        }
    
    def statistical_significance_test(self, baseline_results: List[InferenceResult], 
                                    optimized_results: List[InferenceResult]) -> Dict[str, Any]:
        """Test statistical significance of improvement."""
        if len(baseline_results) != len(optimized_results):
            return {"error": "Results length mismatch"}
        
        # Extract accuracy scores
        baseline_scores = [1 if r.prediction == chr(ord('A') + r.true_label) else 0 for r in baseline_results]
        optimized_scores = [1 if r.prediction == chr(ord('A') + r.true_label) else 0 for r in optimized_results]
        
        # Paired t-test
        t_stat, p_value = stats.ttest_rel(optimized_scores, baseline_scores)
        
        # Effect size (Cohen's d)
        diff = np.array(optimized_scores) - np.array(baseline_scores)
        effect_size = np.mean(diff) / np.std(diff) if np.std(diff) > 0 else 0
        
        return {
            "t_statistic": t_stat,
            "p_value": p_value,
            "effect_size": effect_size,
            "significant": p_value < 0.05,
            "baseline_accuracy": np.mean(baseline_scores),
            "optimized_accuracy": np.mean(optimized_scores),
            "improvement": np.mean(optimized_scores) - np.mean(baseline_scores)
        }


async def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(description="Optimized inference for HellaSwag")
    parser.add_argument("--server", default="http://127.0.0.1:8000", help="Server URL")
    parser.add_argument("--data-dir", default="data", help="Data directory")
    parser.add_argument("--method", default="self_consistency", 
                       choices=["single", "self_consistency", "confidence_filtered"],
                       help="Inference method")
    parser.add_argument("--output", default="inference_results.json", help="Output file")
    
    args = parser.parse_args()
    
    # Load data
    data_dir = Path(args.data_dir)
    with open(data_dir / 'test_data.json', 'r') as f:
        test_data = json.load(f)
    
    print(f"📊 Loaded {len(test_data)} test examples")
    
    # Load optimization results if available
    optimization_file = data_dir / 'optimization_results.json'
    if optimization_file.exists():
        with open(optimization_file, 'r') as f:
            optimization_results = json.load(f)
        print(f"🔧 Loaded optimization results")
    
    # Run inference
    async with OptimizedInference(args.server) as inferencer:
        if optimization_file.exists():
            inferencer.load_optimized_params(str(optimization_file))
        
        results = await inferencer.evaluate_on_data(test_data, args.method)
    
    # Calculate metrics
    metrics = inferencer.calculate_metrics(results)
    
    print(f"\n📊 Results for {args.method}:")
    print(f"  Accuracy: {metrics['accuracy']:.3f}")
    print(f"  Confidence: {metrics['confidence']:.3f}")
    print(f"  Confidence-weighted accuracy: {metrics['confidence_weighted_accuracy']:.3f}")
    
    # Save results
    output_data = {
        "method": args.method,
        "metrics": metrics,
        "results": [
            {
                "example_id": r.example_id,
                "prediction": r.prediction,
                "true_label": r.true_label,
                "confidence": r.confidence,
                "correct": r.prediction == chr(ord('A') + r.true_label),
                "raw_response": r.raw_response
            }
            for r in results
        ]
    }
    
    output_file = data_dir / args.output
    with open(output_file, 'w') as f:
        json.dump(output_data, f, indent=2)
    
    print(f"💾 Results saved to {output_file}")


if __name__ == "__main__":
    asyncio.run(main())
