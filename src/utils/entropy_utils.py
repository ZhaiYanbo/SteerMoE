"""
Entropy computation utilities for MoE models.

This module provides functions to compute:
1. Gating entropy: Uncertainty in expert selection
2. Prediction entropy: Uncertainty in token prediction
"""

import threading
import torch
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass


# Global registry for collecting entropy data during inference
ENTROPY_DATA_REGISTRY: Dict[int, Dict[str, torch.Tensor]] = {}
REGISTRY_LOCK = threading.Lock()


dataclass
class EntropyStats:
    """Statistics for entropy at a single layer."""
    layer_idx: int
    mean: float
    std: float
    min: float
    max: float
    median: float
    per_token: np.ndarray  # Shape: (num_tokens,)


def clear_entropy_registry():
    """Clear the global entropy data registry."""
    global ENTROPY_DATA_REGISTRY
    with REGISTRY_LOCK:
        ENTROPY_DATA_REGISTRY.clear()


def register_layer_data(
    layer_idx: int,
    hidden_states: Optional[torch.Tensor] = None,
    router_logits: Optional[torch.Tensor] = None
):
    """
    Register hidden states and router logits for a specific layer.
    
    Args:
        layer_idx: Index of the layer
        hidden_states: Hidden states tensor (num_tokens, hidden_dim)
        router_logits: Router logits tensor (num_tokens, num_experts)
    """
    global ENTROPY_DATA_REGISTRY
    with REGISTRY_LOCK:
        if layer_idx not in ENTROPY_DATA_REGISTRY:
            ENTROPY_DATA_REGISTRY[layer_idx] = {}
        
        if hidden_states is not None:
            ENTROPY_DATA_REGISTRY[layer_idx]["hidden_states"] = hidden_states.detach().cpu()
        
        if router_logits is not None:
            ENTROPY_DATA_REGISTRY[layer_idx]["router_logits"] = router_logits.detach().cpu()


def compute_gating_entropy(router_logits: torch.Tensor, eps: float = 1e-10) -> torch.Tensor:
    """
    Compute gating entropy from router logits.
    
    Args:
        router_logits: Tensor of shape (num_tokens, num_experts)
        eps: Small constant to avoid log(0)
    
    Returns:
        entropy: Tensor of shape (num_tokens,) containing entropy in nats
    """
    gate_probs = F.softmax(router_logits, dim=-1)
    gate_probs = torch.clamp(gate_probs, min=eps)
    entropy = -(gate_probs * torch.log(gate_probs)).sum(dim=-1)
    return entropy


def compute_prediction_entropy_chunked(
    hidden_states: torch.Tensor,
    lm_head_weight: torch.Tensor,
    lm_head_bias: Optional[torch.Tensor] = None,
    chunk_size: int = 2048,
    to_bits: bool = True
) -> torch.Tensor:
    """
    Compute prediction entropy from hidden states using chunked processing.
    
    Args:
        hidden_states: Tensor of shape (num_tokens, hidden_dim)
        lm_head_weight: Weight matrix of shape (vocab_size, hidden_dim)
        lm_head_bias: Optional bias of shape (vocab_size,)
        chunk_size: Number of vocabulary entries to process at once
        to_bits: If True, convert entropy from nats to bits
    
    Returns:
        entropy: Tensor of shape (num_tokens,) containing entropy
    """
    device = hidden_states.device
    num_tokens = hidden_states.shape[0]
    vocab_size = lm_head_weight.shape[0]
    
    hidden_states = hidden_states.float()
    lm_head_weight = lm_head_weight.float()
    if lm_head_bias is not None:
        lm_head_bias = lm_head_bias.float()
    
    # First pass: Find max logit per token
    max_logits = torch.full((num_tokens,), -1e30, device=device, dtype=torch.float32)
    
    for start in range(0, vocab_size, chunk_size):
        end = min(vocab_size, start + chunk_size)
        w_chunk = lm_head_weight[start:end, :].to(device)
        logits_chunk = torch.matmul(hidden_states, w_chunk.T)
        
        if lm_head_bias is not None:
            logits_chunk = logits_chunk + lm_head_bias[start:end].to(device).unsqueeze(0)
        
        chunk_max = logits_chunk.max(dim=1).values
        max_logits = torch.maximum(max_logits, chunk_max)
    
    # Second pass: Accumulate sum(exp) and sum(exp * logit)
    sum_exp = torch.zeros((num_tokens,), device=device, dtype=torch.float64)
    sum_exp_logits = torch.zeros((num_tokens,), device=device, dtype=torch.float64)
    
    for start in range(0, vocab_size, chunk_size):
        end = min(vocab_size, start + chunk_size)
        w_chunk = lm_head_weight[start:end, :].to(device)
        logits_chunk = torch.matmul(hidden_states, w_chunk.T)
        
        if lm_head_bias is not None:
            logits_chunk = logits_chunk + lm_head_bias[start:end].to(device).unsqueeze(0)
        
        logits_shifted = logits_chunk - max_logits.unsqueeze(1)
        exp_chunk = torch.exp(logits_shifted.double())
        
        sum_exp += exp_chunk.sum(dim=1)
        sum_exp_logits += (exp_chunk * logits_chunk.double()).sum(dim=1)
    
    log_z = max_logits.double() + torch.log(sum_exp)
    mean_logit = sum_exp_logits / sum_exp
    entropy = log_z - mean_logit
    
    if to_bits:
        entropy = entropy / np.log(2.0)
    
    return entropy.float()


def compute_entropy_stats(entropy_tensor: torch.Tensor, layer_idx: int) -> EntropyStats:
    """Compute statistics for an entropy tensor."""
    entropy_np = entropy_tensor.cpu().numpy()
    
    return EntropyStats(
        layer_idx=layer_idx,
        mean=float(np.mean(entropy_np)),
        std=float(np.std(entropy_np)),
        min=float(np.min(entropy_np)),
        max=float(np.max(entropy_np)),
        median=float(np.median(entropy_np)),
        per_token=entropy_np
    )


def compute_all_entropies(
    lm_head_weight: torch.Tensor,
    lm_head_bias: Optional[torch.Tensor] = None,
    vocab_chunk_size: int = 2048,
    compute_prediction: bool = True,
    compute_gating: bool = True
) -> Tuple[List[EntropyStats], List[EntropyStats]]:
    """Compute entropies for all layers in the registry."""
    global ENTROPY_DATA_REGISTRY
    
    gating_stats = []
    prediction_stats = []
    
    with REGISTRY_LOCK:
        layer_indices = sorted(ENTROPY_DATA_REGISTRY.keys())
    
    for layer_idx in layer_indices:
        layer_data = ENTROPY_DATA_REGISTRY[layer_idx]
        
        if compute_gating and "router_logits" in layer_data:
            router_logits = layer_data["router_logits"]
            gate_entropy = compute_gating_entropy(router_logits)
            gating_stats.append(compute_entropy_stats(gate_entropy, layer_idx))
        
        if compute_prediction and "hidden_states" in layer_data:
            hidden_states = layer_data["hidden_states"]
            pred_entropy = compute_prediction_entropy_chunked(
                hidden_states, lm_head_weight, lm_head_bias,
                chunk_size=vocab_chunk_size, to_bits=True
            )
            prediction_stats.append(compute_entropy_stats(pred_entropy, layer_idx))
    
    return gating_stats, prediction_stats
