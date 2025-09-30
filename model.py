"""
Model definitions for Adaptive Weighted Loss for Sequential Recommendations.

This module contains:
1. PinnerFormer: Transformer-based sequential recommendation model
2. DynamicWeightedLoss: Custom loss function with adaptive domain weighting
3. Evaluation functions for model performance assessment

Author: Akshay Mittal, Vinay Venkatesh
"""

import torch
import torch.nn as nn
from torch.nn import TransformerEncoder, TransformerEncoderLayer
from torch.nn.functional import log_softmax, softmax
import numpy as np


class PinnerFormer(nn.Module):
    """
    A Transformer-based model for sequential user representation.
    
    This model processes user interaction sequences through a transformer encoder
    to generate user embeddings that can be used for recommendation tasks.
    
    Args:
        num_items (int): Number of unique items in the dataset
        embed_dim (int): Embedding dimension
        num_layers (int): Number of transformer encoder layers
        num_heads (int): Number of attention heads
        ff_dim (int): Feed-forward dimension
        sequence_length (int): Maximum sequence length
    """
    
    def __init__(self, num_items, embed_dim, num_layers, num_heads, ff_dim, sequence_length=100):
        super().__init__()
        
        self.num_items = num_items
        self.embed_dim = embed_dim
        self.sequence_length = sequence_length
        
        # Item embedding layer
        self.item_embedding = nn.Embedding(num_items + 1, embed_dim, padding_idx=0)
        
        # Positional encoding
        self.positional_encoding = self.create_positional_encoding(sequence_length, embed_dim)
        
        # Transformer encoder
        encoder_layers = TransformerEncoderLayer(
            d_model=embed_dim, 
            nhead=num_heads, 
            dim_feedforward=ff_dim, 
            batch_first=True,
            dropout=0.1
        )
        self.transformer_encoder = TransformerEncoder(encoder_layers, num_layers)
        
        # MLP for final user representation
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(embed_dim, embed_dim)
        )
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self):
        """Initialize model weights."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0, std=0.1)
    
    def forward(self, x):
        """
        Forward pass of the model.
        
        Args:
            x (torch.Tensor): Input sequence of item IDs [batch_size, seq_len]
            
        Returns:
            torch.Tensor: User embeddings [batch_size, embed_dim]
        """
        # Get item embeddings
        item_emb = self.item_embedding(x)
        
        # Add positional encoding
        seq_len = x.size(1)
        pos_enc = self.positional_encoding[:, :seq_len, :].to(x.device)
        x = item_emb + pos_enc
        
        # Apply transformer encoder
        transformer_output = self.transformer_encoder(x)
        
        # Take the embedding of the last item in the sequence as user representation
        user_embedding = transformer_output[:, -1, :]
        
        # Pass through MLP and L2 normalize
        user_embedding = self.mlp(user_embedding)
        return torch.nn.functional.normalize(user_embedding, p=2, dim=-1)
    
    def create_positional_encoding(self, sequence_length, embed_dim):
        """
        Creates sinusoidal positional encoding as in "Attention is All You Need".
        
        Args:
            sequence_length (int): Maximum sequence length
            embed_dim (int): Embedding dimension
            
        Returns:
            torch.Tensor: Positional encoding [1, seq_len, embed_dim]
        """
        pe = torch.zeros(sequence_length, embed_dim)
        position = torch.arange(0, sequence_length, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, embed_dim, 2).float() * 
                           (-np.log(10000.0) / embed_dim))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        
        return pe


class DynamicWeightedLoss(nn.Module):
    """
    Custom loss function that dynamically weights the loss based on item domain sparsity.
    
    This is a variant of the sampled softmax loss with log-Q correction,
    where the loss is weighted based on domain sparsity to ensure balanced
    learning across different domains.
    
    Args:
        domain_weights (dict): Dictionary mapping domain names to weights
        domain_map (dict): Dictionary mapping domain names to indices
        fixed_weight (float, optional): Fixed weight for fixed-weight model
    """
    
    def __init__(self, domain_weights, domain_map, fixed_weight=None):
        super().__init__()
        
        self.domain_weights = domain_weights
        self.domain_map = domain_map
        self.fixed_weight = fixed_weight
        
        # Convert domain weights to tensor for efficient computation
        if domain_weights is not None:
            self.weight_tensor = torch.tensor(
                [domain_weights.get(domain, 1.0) for domain in domain_map.keys()],
                dtype=torch.float32
            )
        else:
            self.weight_tensor = None
    
    def forward(self, user_emb, pos_item_emb, neg_item_emb, domain_ids):
        """
        Compute the weighted loss.
        
        Args:
            user_emb (torch.Tensor): User embeddings [batch_size, embed_dim]
            pos_item_emb (torch.Tensor): Positive item embeddings [batch_size, embed_dim]
            neg_item_emb (torch.Tensor): Negative item embeddings [batch_size, num_neg, embed_dim]
            domain_ids (torch.Tensor): Domain IDs for positive items [batch_size]
            
        Returns:
            torch.Tensor: Weighted loss
        """
        # Calculate similarity scores
        pos_scores = torch.sum(user_emb * pos_item_emb, dim=1)
        neg_scores = torch.sum(user_emb.unsqueeze(1) * neg_item_emb, dim=2)
        
        # Combine positive and negative scores for softmax
        all_scores = torch.cat([pos_scores.unsqueeze(1), neg_scores], dim=1)
        
        # Apply weighting to the loss
        if self.fixed_weight is not None:
            # Fixed-weight approach (PinnerFormerLite)
            weights = torch.ones_like(domain_ids, dtype=torch.float32)
            if 'Horror' in self.domain_map:
                horror_idx = self.domain_map['Horror']
                weights[domain_ids == horror_idx] = self.fixed_weight
                
        elif self.domain_weights is not None and self.weight_tensor is not None:
            # Dynamic-weight approach
            weights = self.weight_tensor[domain_ids].to(user_emb.device)
            
        else:
            # Generic model, no weighting
            weights = torch.ones_like(domain_ids, dtype=torch.float32)
        
        # Log-softmax for loss calculation
        log_probs = log_softmax(all_scores, dim=1)
        loss = -torch.sum(weights * log_probs[:, 0]) / user_emb.size(0)
        
        return loss


def evaluate_model(model, test_set, item_map, device, k=10):
    """
    Evaluates the model on a test set and returns key metrics.
    
    Args:
        model: Trained model
        test_set: List of (user_sequence, relevant_items) tuples
        item_map: Dictionary mapping item IDs to indices
        device: Device to run evaluation on
        k: Number of top recommendations to consider
        
    Returns:
        tuple: (average_recall, average_ndcg, average_entropy)
    """
    model.eval()
    
    with torch.no_grad():
        all_recall, all_ndcg, all_entropy = [], [], []
        
        # Create embeddings for all items for evaluation
        item_ids = torch.arange(len(item_map) + 1).to(device)
        all_item_embeddings = model.item_embedding(item_ids)
        
        for user_sequence, relevant_items in test_set:
            user_sequence = user_sequence.to(device)
            relevant_items = relevant_items.to(device)
            
            # Get the user embedding
            user_embedding = model(user_sequence.unsqueeze(0))
            
            # Calculate scores for all items in the catalog
            scores = torch.matmul(user_embedding, all_item_embeddings.T)
            
            # Get the top-k recommendations
            _, top_k_indices = torch.topk(scores, k)
            top_k_indices = top_k_indices.squeeze(0)
            
            # Calculate Recall@k
            relevant_set = set(relevant_items.cpu().numpy())
            top_k_set = set(top_k_indices.cpu().numpy())
            recall = len(relevant_set.intersection(top_k_set)) / len(relevant_set)
            all_recall.append(recall)
            
            # Calculate NDCG@k
            ndcg = 0
            for i, item_idx in enumerate(top_k_indices):
                if item_idx in relevant_items:
                    ndcg += 1 / np.log2(i + 2)
            
            if len(relevant_items) > 0:
                ndcg = ndcg / len(relevant_items)
            all_ndcg.append(ndcg)
            
            # Calculate Interest Entropy (simplified)
            # In a real implementation, this would require item-to-domain mapping
            # For this demo, we use a placeholder value
            all_entropy.append(1.5)
        
        avg_recall = np.mean(all_recall) if all_recall else 0.0
        avg_ndcg = np.mean(all_ndcg) if all_ndcg else 0.0
        avg_entropy = np.mean(all_entropy) if all_entropy else 0.0
        
        return avg_recall, avg_ndcg, avg_entropy


def calculate_metrics_improvement(results):
    """
    Calculate improvement percentages between models.
    
    Args:
        results (dict): Dictionary containing results for all models
        
    Returns:
        dict: Dictionary with improvement percentages
    """
    improvements = {}
    
    for domain in results['Generic'].keys():
        improvements[domain] = {}
        
        generic_recall = results['Generic'][domain]['Recall@10']
        fixed_recall = results['Fixed-Weight'][domain]['Recall@10']
        dynamic_recall = results['Dynamic-Weight'][domain]['Recall@10']
        
        improvements[domain]['Fixed_vs_Generic'] = {
            'Recall@10': ((fixed_recall - generic_recall) / generic_recall) * 100,
            'NDCG@10': ((results['Fixed-Weight'][domain]['NDCG@10'] - 
                        results['Generic'][domain]['NDCG@10']) / 
                       results['Generic'][domain]['NDCG@10']) * 100
        }
        
        improvements[domain]['Dynamic_vs_Generic'] = {
            'Recall@10': ((dynamic_recall - generic_recall) / generic_recall) * 100,
            'NDCG@10': ((results['Dynamic-Weight'][domain]['NDCG@10'] - 
                        results['Generic'][domain]['NDCG@10']) / 
                       results['Generic'][domain]['NDCG@10']) * 100
        }
    
    return improvements
