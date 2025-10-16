#!/usr/bin/env python3
"""
Evaluation runner script for running benchmarks with the vLLM model.
Supports MMLU, HellaSwag, and custom benchmarks.
"""

import argparse
import json
import os
import sys
import time
from datetime import datetime
from typing import Dict, List, Any
# import pandas as pd  # Optional for summary table
from pathlib import Path

# Add the current directory to Python path for imports
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from vllm_model import VLLMModel
from custom_benchmark import CustomReasoningBenchmark


class EvaluationRunner:
    """Main evaluation runner class."""
    
    def __init__(self, server_url: str = "http://127.0.0.1:8000", results_dir: str = "results"):
        self.server_url = server_url
        self.results_dir = Path(results_dir)
        self.results_dir.mkdir(exist_ok=True)
        
        # Initialize model
        self.model = VLLMModel(server_url=server_url)
        
        # Available benchmarks
        self.benchmarks = {
            "mmlu": {
                "name": "MMLU (Massive Multitask Language Understanding)",
                "tasks": ["mmlu"],
                "description": "57 academic subjects across STEM, humanities, social sciences, and more"
            },
            "hellaswag": {
                "name": "HellaSwag",
                "tasks": ["hellaswag"],
                "description": "Commonsense reasoning about physical situations"
            },
            "custom": {
                "name": "Custom Reasoning Benchmark",
                "tasks": ["custom_reasoning"],
                "description": "Custom benchmark testing math, logic, science, and reasoning"
            }
        }
    
    def run_benchmark(self, benchmark_name: str, limit: int = None) -> Dict[str, Any]:
        """Run a specific benchmark."""
        if benchmark_name not in self.benchmarks:
            raise ValueError(f"Unknown benchmark: {benchmark_name}")
        
        benchmark_info = self.benchmarks[benchmark_name]
        print(f"\n🧪 Running {benchmark_info['name']}")
        print(f"Description: {benchmark_info['description']}")
        print("=" * 60)
        
        start_time = time.time()
        
        try:
            if benchmark_name == "custom":
                # Run custom benchmark
                results = self._run_custom_benchmark(limit)
            else:
                # Run lm-eval-harness benchmarks
                results = self._run_lm_eval_benchmark(benchmark_info['tasks'], limit)
            
            end_time = time.time()
            duration = end_time - start_time
            
            # Add metadata
            results['metadata'] = {
                'benchmark': benchmark_name,
                'duration_seconds': duration,
                'timestamp': datetime.now().isoformat(),
                'server_url': self.server_url,
                'limit': limit
            }
            
            # Save results
            self._save_results(benchmark_name, results)
            
            print(f"\n✅ Completed {benchmark_info['name']} in {duration:.2f} seconds")
            return results
            
        except Exception as e:
            print(f"\n❌ Error running {benchmark_name}: {e}")
            return {'error': str(e)}
    
    def _run_custom_benchmark(self, limit: int = None) -> Dict[str, Any]:
        """Run the custom reasoning benchmark."""
        benchmark = CustomReasoningBenchmark()
        test_docs = benchmark.test_docs()
        
        if limit:
            test_docs = test_docs[:limit]
        
        print(f"Running custom benchmark with {len(test_docs)} examples...")
        
        results = []
        correct = 0
        
        for i, doc in enumerate(test_docs):
            print(f"Processing example {i+1}/{len(test_docs)}: {doc['question'][:50]}...")
            
            # Convert to request format
            request = {
                "prompt": benchmark.doc_to_text(doc),
                "max_tokens": 50,
                "temperature": 0.0
            }
            
            # Generate response
            response = self.model.generate_until([request])[0]
            
            # Process results
            result = benchmark.process_results(doc, [response])
            results.append(result)
            
            if result['acc'] > 0:
                correct += 1
            
            print(f"  Prediction: {result['prediction']}")
            print(f"  Target: {result['target']}")
            print(f"  Correct: {'✅' if result['acc'] > 0 else '❌'}")
            print()
        
        # Calculate overall metrics
        accuracy = correct / len(results) if results else 0.0
        
        return {
            'accuracy': accuracy,
            'total_examples': len(results),
            'correct_examples': correct,
            'detailed_results': results
        }
    
    def _run_lm_eval_benchmark(self, tasks: List[str], limit: int = None) -> Dict[str, Any]:
        """Run lm-eval-harness benchmarks."""
        try:
            from lm_eval import simple_evaluate
            
            # Build task list
            task_list = ",".join(tasks)
            
            # Run evaluation
            results = simple_evaluate(
                model="vllm",
                tasks=task_list,
                num_fewshot=0,
                limit=limit,
                model_args=f"server_url={self.server_url}"
            )
            
            return results
            
        except ImportError:
            print("❌ lm-eval-harness not installed. Install with: pip install lm-eval")
            return {'error': 'lm-eval-harness not available'}
        except Exception as e:
            print(f"❌ Error running lm-eval benchmark: {e}")
            return {'error': str(e)}
    
    def _save_results(self, benchmark_name: str, results: Dict[str, Any]):
        """Save results to JSON file."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{benchmark_name}_{timestamp}.json"
        filepath = self.results_dir / filename
        
        with open(filepath, 'w') as f:
            json.dump(results, f, indent=2)
        
        print(f"💾 Results saved to {filepath}")
    
    def run_all_benchmarks(self, limit: int = None) -> Dict[str, Any]:
        """Run all available benchmarks."""
        print("🚀 Starting comprehensive evaluation")
        print(f"Server: {self.server_url}")
        print(f"Limit: {limit if limit else 'No limit'}")
        print("=" * 60)
        
        all_results = {}
        
        for benchmark_name in self.benchmarks.keys():
            try:
                results = self.run_benchmark(benchmark_name, limit)
                all_results[benchmark_name] = results
            except Exception as e:
                print(f"❌ Failed to run {benchmark_name}: {e}")
                all_results[benchmark_name] = {'error': str(e)}
        
        # Generate summary
        self._generate_summary(all_results)
        
        return all_results
    
    def _generate_summary(self, all_results: Dict[str, Any]):
        """Generate a summary table of all results."""
        print("\n" + "=" * 80)
        print("📊 EVALUATION SUMMARY")
        print("=" * 80)
        
        summary_data = []
        
        for benchmark_name, results in all_results.items():
            if 'error' in results:
                summary_data.append({
                    'Benchmark': self.benchmarks[benchmark_name]['name'],
                    'Status': '❌ Error',
                    'Accuracy': 'N/A',
                    'Examples': 'N/A',
                    'Duration': 'N/A'
                })
            else:
                if benchmark_name == 'custom':
                    accuracy = results.get('accuracy', 0.0)
                    examples = results.get('total_examples', 0)
                else:
                    # Extract from lm-eval results
                    accuracy = self._extract_accuracy(results)
                    examples = self._extract_examples(results)
                
                duration = results.get('metadata', {}).get('duration_seconds', 0)
                
                summary_data.append({
                    'Benchmark': self.benchmarks[benchmark_name]['name'],
                    'Status': '✅ Complete',
                    'Accuracy': f"{accuracy:.3f}" if isinstance(accuracy, (int, float)) else str(accuracy),
                    'Examples': str(examples),
                    'Duration': f"{duration:.1f}s"
                })
        
        # Display summary table (simple format)
        print(f"{'Benchmark':<30} {'Status':<12} {'Accuracy':<10} {'Examples':<10} {'Duration':<10}")
        print("-" * 80)
        for row in summary_data:
            print(f"{row['Benchmark']:<30} {row['Status']:<12} {row['Accuracy']:<10} {row['Examples']:<10} {row['Duration']:<10}")
        
        # Save summary as JSON
        summary_file = self.results_dir / f"summary_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        with open(summary_file, 'w') as f:
            json.dump(summary_data, f, indent=2)
        print(f"\n💾 Summary saved to {summary_file}")
    
    def _extract_accuracy(self, results: Dict[str, Any]) -> float:
        """Extract accuracy from lm-eval results."""
        if 'results' in results:
            for task_results in results['results'].values():
                if 'acc' in task_results:
                    return task_results['acc']
        return 0.0
    
    def _extract_examples(self, results: Dict[str, Any]) -> int:
        """Extract number of examples from lm-eval results."""
        if 'results' in results:
            for task_results in results['results'].values():
                if 'total' in task_results:
                    return task_results['total']
        return 0


def main():
    parser = argparse.ArgumentParser(description="Run LLM evaluation benchmarks")
    parser.add_argument("--server", default="http://127.0.0.1:8000", help="vLLM server URL")
    parser.add_argument("--benchmark", choices=["mmlu", "hellaswag", "custom", "all"], 
                       default="all", help="Benchmark to run")
    parser.add_argument("--limit", type=int, help="Limit number of examples")
    parser.add_argument("--results-dir", default="results", help="Results directory")
    
    args = parser.parse_args()
    
    # Create runner
    runner = EvaluationRunner(server_url=args.server, results_dir=args.results_dir)
    
    # Run evaluation
    if args.benchmark == "all":
        runner.run_all_benchmarks(limit=args.limit)
    else:
        runner.run_benchmark(args.benchmark, limit=args.limit)


if __name__ == "__main__":
    main()
