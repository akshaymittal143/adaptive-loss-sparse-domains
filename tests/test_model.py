"""
Unit tests for the model components.

Author: Akshay Mittal, Vinay Venkatesh
"""

import unittest
import torch
import numpy as np
import sys
import os

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from model import PinnerFormer, DynamicWeightedLoss


class TestPinnerFormer(unittest.TestCase):
    """Test cases for PinnerFormer model."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.num_items = 1000
        self.embed_dim = 64
        self.num_layers = 2
        self.num_heads = 4
        self.ff_dim = 128
        self.sequence_length = 50
        self.batch_size = 32
        
        self.model = PinnerFormer(
            self.num_items, self.embed_dim, self.num_layers,
            self.num_heads, self.ff_dim, self.sequence_length
        )
        
        # Create dummy input
        self.dummy_input = torch.randint(1, self.num_items, (self.batch_size, self.sequence_length))
    
    def test_model_initialization(self):
        """Test model initialization."""
        self.assertIsInstance(self.model, PinnerFormer)
        self.assertEqual(self.model.num_items, self.num_items)
        self.assertEqual(self.model.embed_dim, self.embed_dim)
    
    def test_forward_pass(self):
        """Test forward pass of the model."""
        self.model.eval()
        with torch.no_grad():
            output = self.model(self.dummy_input)
            
            # Check output shape
            expected_shape = (self.batch_size, self.embed_dim)
            self.assertEqual(output.shape, expected_shape)
            
            # Check that output is normalized (L2 norm should be close to 1)
            norms = torch.norm(output, dim=1)
            self.assertTrue(torch.allclose(norms, torch.ones_like(norms), atol=1e-6))
    
    def test_positional_encoding(self):
        """Test positional encoding creation."""
        pe = self.model.create_positional_encoding(self.sequence_length, self.embed_dim)
        
        # Check shape
        expected_shape = (1, self.sequence_length, self.embed_dim)
        self.assertEqual(pe.shape, expected_shape)
        
        # Check that it's a tensor
        self.assertIsInstance(pe, torch.Tensor)
    
    def test_embedding_layer(self):
        """Test item embedding layer."""
        # Test with valid item IDs
        valid_items = torch.randint(1, self.num_items, (10,))
        embeddings = self.model.item_embedding(valid_items)
        
        expected_shape = (10, self.embed_dim)
        self.assertEqual(embeddings.shape, expected_shape)
        
        # Test with padding (should be zero)
        padding_embedding = self.model.item_embedding(torch.tensor([0]))
        self.assertTrue(torch.allclose(padding_embedding, torch.zeros_like(padding_embedding)))


class TestDynamicWeightedLoss(unittest.TestCase):
    """Test cases for DynamicWeightedLoss."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.batch_size = 16
        self.embed_dim = 64
        self.num_neg = 10
        
        # Create dummy data
        self.user_emb = torch.randn(self.batch_size, self.embed_dim)
        self.pos_item_emb = torch.randn(self.batch_size, self.embed_dim)
        self.neg_item_emb = torch.randn(self.batch_size, self.num_neg, self.embed_dim)
        self.domain_ids = torch.randint(0, 5, (self.batch_size,))
        
        # Domain configuration
        self.domain_map = {'Horror': 0, 'Action': 1, 'Comedy': 2, 'Drama': 3, 'Thriller': 4}
        self.domain_weights = {'Horror': 2.0, 'Action': 1.5, 'Comedy': 1.0, 'Drama': 1.2, 'Thriller': 1.8}
    
    def test_generic_loss(self):
        """Test generic loss (no weighting)."""
        criterion = DynamicWeightedLoss(domain_weights=None, domain_map=self.domain_map)
        loss = criterion(self.user_emb, self.pos_item_emb, self.neg_item_emb, self.domain_ids)
        
        self.assertIsInstance(loss, torch.Tensor)
        self.assertEqual(loss.shape, ())
        self.assertGreater(loss.item(), 0)
    
    def test_fixed_weight_loss(self):
        """Test fixed weight loss."""
        criterion = DynamicWeightedLoss(
            domain_weights=None, 
            domain_map=self.domain_map, 
            fixed_weight=2.0
        )
        loss = criterion(self.user_emb, self.pos_item_emb, self.neg_item_emb, self.domain_ids)
        
        self.assertIsInstance(loss, torch.Tensor)
        self.assertEqual(loss.shape, ())
        self.assertGreater(loss.item(), 0)
    
    def test_dynamic_weight_loss(self):
        """Test dynamic weight loss."""
        criterion = DynamicWeightedLoss(
            domain_weights=self.domain_weights, 
            domain_map=self.domain_map
        )
        loss = criterion(self.user_emb, self.pos_item_emb, self.neg_item_emb, self.domain_ids)
        
        self.assertIsInstance(loss, torch.Tensor)
        self.assertEqual(loss.shape, ())
        self.assertGreater(loss.item(), 0)
    
    def test_loss_gradient_flow(self):
        """Test that loss can be backpropagated."""
        criterion = DynamicWeightedLoss(
            domain_weights=self.domain_weights, 
            domain_map=self.domain_map
        )
        
        # Make embeddings require gradients
        user_emb = self.user_emb.clone().requires_grad_(True)
        pos_item_emb = self.pos_item_emb.clone().requires_grad_(True)
        neg_item_emb = self.neg_item_emb.clone().requires_grad_(True)
        
        loss = criterion(user_emb, pos_item_emb, neg_item_emb, self.domain_ids)
        loss.backward()
        
        # Check that gradients were computed
        self.assertIsNotNone(user_emb.grad)
        self.assertIsNotNone(pos_item_emb.grad)
        self.assertIsNotNone(neg_item_emb.grad)
    
    def test_different_batch_sizes(self):
        """Test loss computation with different batch sizes."""
        criterion = DynamicWeightedLoss(
            domain_weights=self.domain_weights, 
            domain_map=self.domain_map
        )
        
        # Test with batch size 1
        user_emb_1 = torch.randn(1, self.embed_dim)
        pos_item_emb_1 = torch.randn(1, self.embed_dim)
        neg_item_emb_1 = torch.randn(1, self.num_neg, self.embed_dim)
        domain_ids_1 = torch.tensor([0])
        
        loss_1 = criterion(user_emb_1, pos_item_emb_1, neg_item_emb_1, domain_ids_1)
        self.assertGreater(loss_1.item(), 0)
        
        # Test with larger batch size
        batch_size_large = 64
        user_emb_large = torch.randn(batch_size_large, self.embed_dim)
        pos_item_emb_large = torch.randn(batch_size_large, self.embed_dim)
        neg_item_emb_large = torch.randn(batch_size_large, self.num_neg, self.embed_dim)
        domain_ids_large = torch.randint(0, 5, (batch_size_large,))
        
        loss_large = criterion(user_emb_large, pos_item_emb_large, neg_item_emb_large, domain_ids_large)
        self.assertGreater(loss_large.item(), 0)


class TestModelIntegration(unittest.TestCase):
    """Integration tests for model components."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.num_items = 100
        self.embed_dim = 32
        self.num_layers = 2
        self.num_heads = 4
        self.ff_dim = 64
        self.sequence_length = 20
        self.batch_size = 8
        self.num_neg = 5
        
        # Create model
        self.model = PinnerFormer(
            self.num_items, self.embed_dim, self.num_layers,
            self.num_heads, self.ff_dim, self.sequence_length
        )
        
        # Create loss function
        self.domain_map = {'Horror': 0, 'Action': 1}
        self.domain_weights = {'Horror': 2.0, 'Action': 1.0}
        self.criterion = DynamicWeightedLoss(
            domain_weights=self.domain_weights,
            domain_map=self.domain_map
        )
        
        # Create dummy data
        self.user_sequences = torch.randint(1, self.num_items, (self.batch_size, self.sequence_length))
        self.domain_ids = torch.randint(0, 2, (self.batch_size,))
    
    def test_training_step(self):
        """Test a complete training step."""
        self.model.train()
        
        # Forward pass
        user_embeddings = self.model(self.user_sequences)
        
        # Create positive and negative item embeddings
        pos_items = torch.randint(1, self.num_items, (self.batch_size,))
        neg_items = torch.randint(1, self.num_items, (self.batch_size, self.num_neg))
        
        pos_item_emb = self.model.item_embedding(pos_items)
        neg_item_emb = self.model.item_embedding(neg_items)
        
        # Compute loss
        loss = self.criterion(user_embeddings, pos_item_emb, neg_item_emb, self.domain_ids)
        
        # Backward pass
        loss.backward()
        
        # Check that gradients were computed
        for param in self.model.parameters():
            if param.requires_grad:
                self.assertIsNotNone(param.grad)
        
        self.assertGreater(loss.item(), 0)


if __name__ == '__main__':
    unittest.main()
