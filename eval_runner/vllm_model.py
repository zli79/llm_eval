#!/usr/bin/env python3
"""
vLLM model wrapper for lm-eval-harness integration.
Provides a standardized interface to query the vLLM server endpoint.
"""

import json
import time
import hashlib
import os
from typing import List, Dict, Any, Optional, Union
import requests
from lm_eval.api.model import LM
from lm_eval.api.registry import register_model
import logging

logger = logging.getLogger(__name__)


class VLLMModel(LM):
    """
    vLLM model wrapper for lm-eval-harness.
    Queries a running vLLM server via REST API.
    """
    
    def __init__(
        self,
        server_url: str = "http://127.0.0.1:8000",
        cache_dir: str = "./eval_runner/cache",
        max_retries: int = 3,
        timeout: int = 300,
        **kwargs
    ):
        super().__init__()
        self.server_url = server_url.rstrip('/')
        self.cache_dir = cache_dir
        self.max_retries = max_retries
        self.timeout = timeout
        
        # Create cache directory
        os.makedirs(cache_dir, exist_ok=True)
        
        # Test connection
        self._test_connection()
        
        logger.info(f"Initialized vLLM model wrapper for {self.server_url}")
    
    def _test_connection(self):
        """Test connection to the vLLM server."""
        try:
            response = requests.get(f"{self.server_url}/health", timeout=10)
            if response.status_code == 200:
                logger.info("Successfully connected to vLLM server")
            else:
                raise ConnectionError(f"Server returned status {response.status_code}")
        except Exception as e:
            raise ConnectionError(f"Failed to connect to vLLM server: {e}")
    
    def _get_cache_path(self, prompt: str, max_tokens: int, temperature: float) -> str:
        """Generate cache file path for a request."""
        # Create a hash of the request parameters
        request_data = {
            "prompt": prompt,
            "max_tokens": max_tokens,
            "temperature": temperature
        }
        request_str = json.dumps(request_data, sort_keys=True)
        request_hash = hashlib.md5(request_str.encode()).hexdigest()
        return os.path.join(self.cache_dir, f"{request_hash}.json")
    
    def _load_from_cache(self, cache_path: str) -> Optional[Dict]:
        """Load response from cache if available."""
        if os.path.exists(cache_path):
            try:
                with open(cache_path, 'r') as f:
                    return json.load(f)
            except Exception as e:
                logger.warning(f"Failed to load cache file {cache_path}: {e}")
        return None
    
    def _save_to_cache(self, cache_path: str, response: Dict):
        """Save response to cache."""
        try:
            with open(cache_path, 'w') as f:
                json.dump(response, f, indent=2)
        except Exception as e:
            logger.warning(f"Failed to save cache file {cache_path}: {e}")
    
    def _query_server(self, prompt: str, max_tokens: int = 256, temperature: float = 0.0) -> Dict:
        """Query the vLLM server with retry logic."""
        payload = {
            "prompt": prompt,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": 0.95
        }
        
        for attempt in range(self.max_retries):
            try:
                response = requests.post(
                    f"{self.server_url}/generate",
                    json=payload,
                    timeout=self.timeout
                )
                
                if response.status_code == 200:
                    return response.json()
                else:
                    logger.warning(f"Server returned status {response.status_code}: {response.text}")
                    
            except requests.exceptions.Timeout:
                logger.warning(f"Request timeout (attempt {attempt + 1}/{self.max_retries})")
            except requests.exceptions.RequestException as e:
                logger.warning(f"Request failed (attempt {attempt + 1}/{self.max_retries}): {e}")
            
            if attempt < self.max_retries - 1:
                time.sleep(2 ** attempt)  # Exponential backoff
        
        raise RuntimeError(f"Failed to get response after {self.max_retries} attempts")
    
    def generate_until(self, requests: List[Dict]) -> List[str]:
        """
        Generate text until stopping criteria are met.
        This is the main method called by lm-eval-harness.
        """
        responses = []
        
        for request in requests:
            # Extract parameters
            prompt = request["prompt"]
            max_tokens = request.get("max_tokens", 256)
            temperature = request.get("temperature", 0.0)
            stop_sequences = request.get("stop", [])
            
            # Check cache first
            cache_path = self._get_cache_path(prompt, max_tokens, temperature)
            cached_response = self._load_from_cache(cache_path)
            
            if cached_response:
                logger.debug("Using cached response")
                generated_text = cached_response.get("text", "")
            else:
                # Query server
                logger.debug(f"Querying server for prompt: {prompt[:50]}...")
                response = self._query_server(prompt, max_tokens, temperature)
                generated_text = response.get("text", "")
                
                # Cache the response
                self._save_to_cache(cache_path, response)
            
            # Apply stop sequences
            if stop_sequences:
                for stop_seq in stop_sequences:
                    if stop_seq in generated_text:
                        generated_text = generated_text.split(stop_seq)[0]
            
            responses.append(generated_text)
        
        return responses
    
    def loglikelihood(self, requests: List[Dict]) -> List[tuple]:
        """
        Compute log-likelihood of the next token.
        For simplicity, we'll return dummy values since vLLM doesn't provide logprobs.
        """
        # vLLM doesn't easily provide logprobs, so we return dummy values
        # In a production system, you'd want to modify the server to return logprobs
        return [(0.0, False) for _ in requests]
    
    def loglikelihood_rolling(self, requests: List[Dict]) -> List[tuple]:
        """
        Compute log-likelihood of rolling windows.
        Returns dummy values since vLLM doesn't provide logprobs.
        """
        return [(0.0, False) for _ in requests]
    
    def greedy_until(self, requests: List[Dict]) -> List[str]:
        """
        Generate greedily until stopping criteria are met.
        This is similar to generate_until but with temperature=0.
        """
        greedy_requests = []
        for request in requests:
            greedy_request = request.copy()
            greedy_request["temperature"] = 0.0
            greedy_requests.append(greedy_request)
        
        return self.generate_until(greedy_requests)


@register_model("vllm")
def create_vllm_model(**kwargs) -> VLLMModel:
    """Factory function to create vLLM model instance."""
    return VLLMModel(**kwargs)


# Example usage and testing
if __name__ == "__main__":
    # Test the model wrapper
    model = VLLMModel()
    
    # Test basic generation
    test_requests = [
        {
            "prompt": "The capital of France is",
            "max_tokens": 10,
            "temperature": 0.0
        }
    ]
    
    responses = model.generate_until(test_requests)
    print(f"Generated: {responses[0]}")
    
    # Test caching
    print("Testing cache...")
    start_time = time.time()
    responses_cached = model.generate_until(test_requests)
    cache_time = time.time() - start_time
    print(f"Cached response time: {cache_time:.3f}s")
    print(f"Generated: {responses_cached[0]}")
