#!/usr/bin/env python3
"""
Simplified evaluation script that works without lm-eval-harness.
Tests the custom benchmark directly against the vLLM server.
"""

import argparse
import json
import os
import time
from datetime import datetime
from typing import Dict, List, Any
import requests
import re


class SimpleEvaluator:
    """Simple evaluator that tests the vLLM server directly."""
    
    def __init__(self, server_url: str = "http://127.0.0.1:8000", results_dir: str = "results"):
        self.server_url = server_url
        self.results_dir = results_dir
        os.makedirs(results_dir, exist_ok=True)
    
    def test_connection(self) -> bool:
        """Test connection to the vLLM server."""
        try:
            response = requests.get(f"{self.server_url}/health", timeout=10)
            return response.status_code == 200
        except:
            return False
    
    def query_server(self, prompt: str, max_tokens: int = 50, temperature: float = 0.0) -> str:
        """Query the vLLM server."""
        payload = {
            "prompt": prompt,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": 0.95
        }
        
        try:
            response = requests.post(
                f"{self.server_url}/generate",
                json=payload,
                timeout=60
            )
            
            if response.status_code == 200:
                return response.json().get("text", "").strip()
            else:
                return f"Error: {response.status_code}"
        except Exception as e:
            return f"Error: {e}"
    
    def run_custom_benchmark(self, limit: int = None) -> Dict[str, Any]:
        """Run the custom reasoning benchmark."""
        print("🧪 Running Custom Reasoning Benchmark")
        print("=" * 50)
        
        # Load benchmark data
        data_file = "eval_runner/data/custom_reasoning.json"
        with open(data_file, 'r') as f:
            test_data = json.load(f)
        
        if limit:
            test_data = test_data[:limit]
        
        print(f"Testing {len(test_data)} examples...")
        
        results = []
        correct = 0
        
        for i, item in enumerate(test_data):
            print(f"\nExample {i+1}/{len(test_data)}:")
            print(f"Question: {item['question']}")
            print(f"Choices: {item['choices']}")
            
            # Format prompt
            choices_text = "\n".join([f"{chr(65+j)}. {choice}" for j, choice in enumerate(item['choices'])])
            prompt = f"Question: {item['question']}\n\nChoices:\n{choices_text}\n\nAnswer:"
            
            # Query server
            start_time = time.time()
            response = self.query_server(prompt, max_tokens=20, temperature=0.0)
            duration = time.time() - start_time
            
            # Parse response
            choice_match = re.search(r'^([A-D])', response)
            if choice_match:
                choice_letter = choice_match.group(1)
                choice_index = ord(choice_letter) - ord('A')
                if choice_index < len(item['choices']):
                    predicted = item['choices'][choice_index]
                else:
                    predicted = response
            else:
                predicted = response
            
            # Check correctness
            is_correct = predicted == item['answer']
            if is_correct:
                correct += 1
            
            result = {
                'question': item['question'],
                'choices': item['choices'],
                'answer': item['answer'],
                'predicted': predicted,
                'correct': is_correct,
                'response': response,
                'duration': duration,
                'reasoning': item.get('reasoning', '')
            }
            
            results.append(result)
            
            print(f"Predicted: {predicted}")
            print(f"Answer: {item['answer']}")
            print(f"Correct: {'✅' if is_correct else '❌'}")
            print(f"Time: {duration:.2f}s")
        
        # Calculate metrics
        accuracy = correct / len(results) if results else 0.0
        total_time = sum(r['duration'] for r in results)
        
        summary = {
            'accuracy': accuracy,
            'total_examples': len(results),
            'correct_examples': correct,
            'total_time': total_time,
            'avg_time_per_example': total_time / len(results) if results else 0,
            'detailed_results': results
        }
        
        return summary
    
    def save_results(self, results: Dict[str, Any], filename: str = None):
        """Save results to JSON file."""
        if not filename:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"custom_benchmark_{timestamp}.json"
        
        filepath = os.path.join(self.results_dir, filename)
        with open(filepath, 'w') as f:
            json.dump(results, f, indent=2)
        
        print(f"\n💾 Results saved to {filepath}")
        return filepath
    
    def print_summary(self, results: Dict[str, Any]):
        """Print a summary of the results."""
        print("\n" + "=" * 60)
        print("📊 EVALUATION SUMMARY")
        print("=" * 60)
        print(f"Accuracy: {results['accuracy']:.3f} ({results['correct_examples']}/{results['total_examples']})")
        print(f"Total time: {results['total_time']:.2f}s")
        print(f"Avg time per example: {results['avg_time_per_example']:.2f}s")
        
        print(f"\n📋 Detailed Results:")
        for i, result in enumerate(results['detailed_results']):
            status = "✅" if result['correct'] else "❌"
            print(f"  {i+1:2d}. {status} {result['question'][:50]}...")
            print(f"      Predicted: {result['predicted']}")
            print(f"      Answer: {result['answer']}")
            print(f"      Time: {result['duration']:.2f}s")
            print()


def main():
    parser = argparse.ArgumentParser(description="Simple LLM evaluation")
    parser.add_argument("--server", default="http://127.0.0.1:8000", help="vLLM server URL")
    parser.add_argument("--limit", type=int, help="Limit number of examples")
    parser.add_argument("--results-dir", default="results", help="Results directory")
    
    args = parser.parse_args()
    
    # Create evaluator
    evaluator = SimpleEvaluator(server_url=args.server, results_dir=args.results_dir)
    
    # Test connection
    if not evaluator.test_connection():
        print(f"❌ Cannot connect to server at {args.server}")
        print("Make sure the server is running with: make serve")
        return
    
    print(f"✅ Connected to server at {args.server}")
    
    # Run evaluation
    results = evaluator.run_custom_benchmark(limit=args.limit)
    
    # Print summary
    evaluator.print_summary(results)
    
    # Save results
    evaluator.save_results(results)


if __name__ == "__main__":
    main()
