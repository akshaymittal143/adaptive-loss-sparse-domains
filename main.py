"""
Adaptive Weighted Loss for Sequential Recommendations on Sparse Domains
Main script for training and evaluating the proposed dynamic weighted loss model.

This script implements three models:
1. Generic Model: Standard PinnerFormer with uniform loss
2. Fixed-Weight Model: PinnerFormerLite with fixed domain weighting
3. Dynamic-Weight Model: Proposed adaptive weighting based on domain sparsity

Author: Akshay Mittal, Vinay Venkatesh
"""

import torch
import torch.optim as optim
from torch.utils.data import DataLoader
import pandas as pd
import numpy as np
import argparse
import os
from datetime import datetime

from data_handler import preprocess_data, create_test_sets
from model import PinnerFormer, DynamicWeightedLoss, evaluate_model


def train_model(model, dataloader, criterion, optimizer, device, epochs, model_name):
    """
    Trains the model for a specified number of epochs.
    
    Args:
        model: The model to train
        dataloader: DataLoader for training data
        criterion: Loss function
        optimizer: Optimizer
        device: Device to train on
        epochs: Number of training epochs
        model_name: Name of the model for logging
    """
    model.train()
    print(f"\n--- Training {model_name} ---")
    
    for epoch in range(epochs):
        total_loss = 0
        num_batches = 0
        
        for user_sequences, positive_items, negative_items, domain_ids in dataloader:
            user_sequences = user_sequences.to(device)
            positive_items = positive_items.to(device)
            negative_items = negative_items.to(device)
            domain_ids = domain_ids.to(device)

            optimizer.zero_grad()
            
            user_embeddings = model(user_sequences)
            loss = criterion(user_embeddings, positive_items, negative_items, domain_ids)
            
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            num_batches += 1

        avg_loss = total_loss / num_batches
        print(f"Epoch {epoch+1}/{epochs}, Loss: {avg_loss:.4f}")


def main():
    # Configuration
    parser = argparse.ArgumentParser(description='Adaptive Weighted Loss for Sequential Recommendations')
    parser.add_argument('--data_path', type=str, default='data/', help='Path to data directory')
    parser.add_argument('--epochs', type=int, default=10, help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=256, help='Batch size')
    parser.add_argument('--learning_rate', type=float, default=0.001, help='Learning rate')
    parser.add_argument('--embed_dim', type=int, default=256, help='Embedding dimension')
    parser.add_argument('--num_layers', type=int, default=4, help='Number of transformer layers')
    parser.add_argument('--num_heads', type=int, default=8, help='Number of attention heads')
    parser.add_argument('--ff_dim', type=int, default=1024, help='Feed-forward dimension')
    parser.add_argument('--sequence_length', type=int, default=100, help='Sequence length')
    parser.add_argument('--fixed_weight', type=float, default=2.0, help='Fixed weight for fixed-weight model')
    parser.add_argument('--data_subset', type=int, default=100000, help='Number of ratings to use (for quick demo)')
    parser.add_argument('--device', type=str, default='auto', help='Device to use (cuda/cpu/auto)')
    
    args = parser.parse_args()
    
    # Device configuration
    if args.device == 'auto':
        DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        DEVICE = args.device
    
    print(f"Using device: {DEVICE}")
    print(f"PyTorch version: {torch.__version__}")
    
    # Data paths
    ratings_path = os.path.join(args.data_path, "ratings.csv")
    movies_path = os.path.join(args.data_path, "movies.csv")
    
    # Check if data files exist
    if not os.path.exists(ratings_path) or not os.path.exists(movies_path):
        print(f"Error: Data files not found in {args.data_path}")
        print("Please download MovieLens 25M dataset and place ratings.csv and movies.csv in the data/ directory")
        return
    
    # Data preprocessing
    print("Preprocessing data and calculating domain sparsity...")
    
    # Load data (use subset for demonstration)
    df_ratings = pd.read_csv(ratings_path, nrows=args.data_subset)
    df_movies = pd.read_csv(movies_path)
    
    print(f"Loaded {len(df_ratings)} ratings and {len(df_movies)} movies")
    
    # Preprocess data
    full_dataset, item_map, domain_weights = preprocess_data(
        df_ratings, df_movies, args.sequence_length
    )
    
    domain_map = {genre: i for i, genre in enumerate(domain_weights.keys())}
    full_dataset.domain_map = domain_map
    
    print(f"Created dataset with {len(full_dataset)} sequences")
    print(f"Number of unique items: {len(item_map)}")
    print(f"Number of domains: {len(domain_weights)}")
    
    # Create test sets for specific domains
    test_domains = ["Horror", "Film-Noir"]
    test_sets = create_test_sets(
        df_ratings, df_movies, test_domains, args.sequence_length, item_map
    )
    
    # Create data loader
    dataloader = DataLoader(
        full_dataset, 
        batch_size=args.batch_size, 
        shuffle=True,
        num_workers=2 if DEVICE == 'cuda' else 0
    )
    
    # Initialize models
    models = {}
    optimizers = {}
    criteria = {}
    
    # 1. Generic Model (Baseline)
    models["Generic"] = PinnerFormer(
        len(item_map), args.embed_dim, args.num_layers, 
        args.num_heads, args.ff_dim
    ).to(DEVICE)
    
    optimizers["Generic"] = optim.AdamW(
        models["Generic"].parameters(), lr=args.learning_rate
    )
    
    criteria["Generic"] = DynamicWeightedLoss(
        domain_weights=None, domain_map=domain_map
    )
    
    # 2. Fixed-Weight Model
    models["Fixed-Weight"] = PinnerFormer(
        len(item_map), args.embed_dim, args.num_layers, 
        args.num_heads, args.ff_dim
    ).to(DEVICE)
    
    optimizers["Fixed-Weight"] = optim.AdamW(
        models["Fixed-Weight"].parameters(), lr=args.learning_rate
    )
    
    criteria["Fixed-Weight"] = DynamicWeightedLoss(
        domain_weights=None, domain_map=domain_map, fixed_weight=args.fixed_weight
    )
    
    # 3. Dynamic-Weight Model (Proposed)
    models["Dynamic-Weight"] = PinnerFormer(
        len(item_map), args.embed_dim, args.num_layers, 
        args.num_heads, args.ff_dim
    ).to(DEVICE)
    
    optimizers["Dynamic-Weight"] = optim.AdamW(
        models["Dynamic-Weight"].parameters(), lr=args.learning_rate
    )
    
    criteria["Dynamic-Weight"] = DynamicWeightedLoss(
        domain_weights=domain_weights, domain_map=domain_map
    )
    
    # Training
    print(f"\nStarting training for {args.epochs} epochs...")
    start_time = datetime.now()
    
    for model_name in models.keys():
        train_model(
            models[model_name], dataloader, criteria[model_name], 
            optimizers[model_name], DEVICE, args.epochs, model_name
        )
    
    training_time = datetime.now() - start_time
    print(f"\nTotal training time: {training_time}")
    
    # Evaluation
    print("\n--- Evaluation Results ---")
    
    results = {}
    
    for model_name, model in models.items():
        print(f"\n--- Evaluating {model_name} ---")
        results[model_name] = {}
        
        for domain in test_domains:
            if domain in test_sets and len(test_sets[domain]) > 0:
                test_set = test_sets[domain]
                recall, ndcg, entropy = evaluate_model(model, test_set, item_map, DEVICE)
                
                results[model_name][domain] = {
                    'Recall@10': recall,
                    'NDCG@10': ndcg,
                    'Interest Entropy': entropy
                }
                
                print(f"Domain: {domain} | Recall@10: {recall:.4f}, NDCG@10: {ndcg:.4f}, Interest Entropy: {entropy:.4f}")
            else:
                print(f"Domain: {domain} | No test data available")
    
    # Save results
    results_df = pd.DataFrame([
        {
            'Model': model_name,
            'Domain': domain,
            'Recall@10': results[model_name][domain]['Recall@10'],
            'NDCG@10': results[model_name][domain]['NDCG@10'],
            'Interest Entropy': results[model_name][domain]['Interest Entropy']
        }
        for model_name in results.keys()
        for domain in results[model_name].keys()
    ])
    
    results_df.to_csv('results.csv', index=False)
    print(f"\nResults saved to results.csv")
    
    # Print summary
    print("\n--- Summary ---")
    for domain in test_domains:
        if domain in test_sets and len(test_sets[domain]) > 0:
            print(f"\n{domain} Domain Results:")
            generic_recall = results["Generic"][domain]['Recall@10']
            fixed_recall = results["Fixed-Weight"][domain]['Recall@10']
            dynamic_recall = results["Dynamic-Weight"][domain]['Recall@10']
            
            fixed_improvement = ((fixed_recall - generic_recall) / generic_recall) * 100
            dynamic_improvement = ((dynamic_recall - generic_recall) / generic_recall) * 100
            
            print(f"  Fixed-Weight vs Generic: {fixed_improvement:+.1f}%")
            print(f"  Dynamic-Weight vs Generic: {dynamic_improvement:+.1f}%")


if __name__ == "__main__":
    main()
