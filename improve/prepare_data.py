#!/usr/bin/env python3
"""
Prepare HellaSwag data for inference-time optimization.

Downloads and processes HellaSwag dataset for optimization experiments.
"""

import json
import requests
import os
from pathlib import Path
from typing import List, Dict, Any, Tuple
import random
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import argparse


class HellaSwagDataProcessor:
    """Processes HellaSwag dataset for optimization experiments."""
    
    def __init__(self, data_dir: str = "data"):
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(exist_ok=True)
        
        # HellaSwag data URLs
        self.urls = {
            "train": "https://raw.githubusercontent.com/rowanz/hellaswag/master/data/hellaswag_train.jsonl",
            "val": "https://raw.githubusercontent.com/rowanz/hellaswag/master/data/hellaswag_val.jsonl",
            "test": "https://raw.githubusercontent.com/rowanz/hellaswag/master/data/hellaswag_test.jsonl"
        }
    
    def download_data(self) -> Dict[str, str]:
        """Download HellaSwag dataset files."""
        downloaded_files = {}
        
        for split, url in self.urls.items():
            filename = f"hellaswag_{split}.jsonl"
            filepath = self.data_dir / filename
            
            if filepath.exists():
                print(f"✅ {filename} already exists")
                downloaded_files[split] = str(filepath)
                continue
            
            print(f"📥 Downloading {filename}...")
            try:
                response = requests.get(url, timeout=30)
                response.raise_for_status()
                
                with open(filepath, 'w', encoding='utf-8') as f:
                    f.write(response.text)
                
                print(f"✅ Downloaded {filename}")
                downloaded_files[split] = str(filepath)
                
            except Exception as e:
                print(f"❌ Failed to download {filename}: {e}")
        
        return downloaded_files
    
    def load_jsonl(self, filepath: str) -> List[Dict[str, Any]]:
        """Load JSONL file."""
        data = []
        with open(filepath, 'r', encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    data.append(json.loads(line))
        return data
    
    def process_hellaswag_item(self, item: Dict[str, Any]) -> Dict[str, Any]:
        """Process a single HellaSwag item."""
        # Extract the context and choices
        context = item['ctx']
        choices = item['endings']
        label = item['label'] if 'label' in item else None
        
        # Create the full context for each choice
        choice_contexts = []
        for i, choice in enumerate(choices):
            full_context = f"{context} {choice}"
            choice_contexts.append({
                'context': context,
                'choice': choice,
                'full_context': full_context,
                'choice_id': i,
                'is_correct': i == label if label is not None else None
            })
        
        return {
            'id': item.get('ind', ''),
            'activity_label': item.get('activity_label', ''),
            'context': context,
            'choices': choices,
            'choice_contexts': choice_contexts,
            'label': label,
            'source': item.get('source', '')
        }
    
    def create_few_shot_examples(self, train_data: List[Dict[str, Any]], 
                                num_examples: int = 5) -> List[Dict[str, Any]]:
        """Create few-shot examples for prompt optimization."""
        # Filter for examples with labels
        labeled_examples = [item for item in train_data if item['label'] is not None]
        
        # Select diverse examples using TF-IDF similarity
        if len(labeled_examples) < num_examples:
            return labeled_examples
        
        # Use TF-IDF to find diverse examples
        contexts = [item['context'] for item in labeled_examples]
        vectorizer = TfidfVectorizer(max_features=1000, stop_words='english')
        context_vectors = vectorizer.fit_transform(contexts)
        
        # Select diverse examples
        selected_indices = [0]  # Start with first example
        remaining_indices = list(range(1, len(labeled_examples)))
        
        while len(selected_indices) < num_examples and remaining_indices:
            # Find the most dissimilar example to already selected ones
            selected_vectors = context_vectors[selected_indices]
            similarities = cosine_similarity(context_vectors[remaining_indices], selected_vectors)
            max_similarities = np.max(similarities, axis=1)
            
            # Select the example with minimum maximum similarity
            min_sim_idx = np.argmin(max_similarities)
            selected_idx = remaining_indices[min_sim_idx]
            selected_indices.append(selected_idx)
            remaining_indices.remove(selected_idx)
        
        return [labeled_examples[i] for i in selected_indices]
    
    def create_optimization_splits(self, val_data: List[Dict[str, Any]], 
                                  test_size: int = 100) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        """Create optimization and test splits."""
        # Use first test_size examples for optimization, rest for testing
        optimization_data = val_data[:test_size]
        test_data = val_data[test_size:]
        
        return optimization_data, test_data
    
    def save_processed_data(self, data: Dict[str, Any], filename: str):
        """Save processed data to JSON file."""
        filepath = self.data_dir / filename
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        print(f"💾 Saved processed data to {filepath}")
    
    def prepare_all_data(self, test_size: int = 100, few_shot_examples: int = 5):
        """Prepare all data for optimization experiments."""
        print("🚀 Preparing HellaSwag data for optimization...")
        
        # Download data
        downloaded_files = self.download_data()
        
        # Load and process data
        train_data = []
        val_data = []
        
        if 'train' in downloaded_files:
            train_raw = self.load_jsonl(downloaded_files['train'])
            train_data = [self.process_hellaswag_item(item) for item in train_raw]
            print(f"📊 Loaded {len(train_data)} training examples")
        
        if 'val' in downloaded_files:
            val_raw = self.load_jsonl(downloaded_files['val'])
            val_data = [self.process_hellaswag_item(item) for item in val_raw]
            print(f"📊 Loaded {len(val_data)} validation examples")
        
        # Create few-shot examples
        few_shot_examples_data = self.create_few_shot_examples(train_data, few_shot_examples)
        print(f"📊 Created {len(few_shot_examples_data)} few-shot examples")
        
        # Create optimization splits
        optimization_data, test_data = self.create_optimization_splits(val_data, test_size)
        print(f"📊 Created optimization split: {len(optimization_data)} examples")
        print(f"📊 Created test split: {len(test_data)} examples")
        
        # Save processed data
        processed_data = {
            'few_shot_examples': few_shot_examples_data,
            'optimization_data': optimization_data,
            'test_data': test_data,
            'metadata': {
                'total_train': len(train_data),
                'total_val': len(val_data),
                'few_shot_count': len(few_shot_examples_data),
                'optimization_count': len(optimization_data),
                'test_count': len(test_data)
            }
        }
        
        self.save_processed_data(processed_data, 'hellaswag_processed.json')
        
        # Save individual splits for easy access
        self.save_processed_data(few_shot_examples_data, 'few_shot_examples.json')
        self.save_processed_data(optimization_data, 'optimization_data.json')
        self.save_processed_data(test_data, 'test_data.json')
        
        return processed_data


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(description="Prepare HellaSwag data for optimization")
    parser.add_argument("--data-dir", default="data", help="Data directory")
    parser.add_argument("--test-size", type=int, default=100, help="Test set size")
    parser.add_argument("--few-shot-examples", type=int, default=5, help="Number of few-shot examples")
    
    args = parser.parse_args()
    
    processor = HellaSwagDataProcessor(args.data_dir)
    data = processor.prepare_all_data(args.test_size, args.few_shot_examples)
    
    print("\n✅ Data preparation complete!")
    print(f"📁 Data saved to {args.data_dir}/")
    print(f"📊 Few-shot examples: {len(data['few_shot_examples'])}")
    print(f"📊 Optimization data: {len(data['optimization_data'])}")
    print(f"📊 Test data: {len(data['test_data'])}")


if __name__ == "__main__":
    main()
