"""
Data handling utilities for Adaptive Weighted Loss for Sequential Recommendations.

This module contains functions for:
1. Data preprocessing and domain identification
2. Sparsity calculation for dynamic weighting
3. Dataset creation and test set generation
4. Custom PyTorch Dataset class for MovieLens data

Author: Akshay Mittal, Vinay Venkatesh
"""

import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset
from sklearn.model_selection import train_test_split
import os
from collections import defaultdict


class MovieLensDataset(Dataset):
    """
    Custom PyTorch Dataset for MovieLens data.
    
    This dataset handles user sequences, negative sampling, and domain mapping
    for training the sequential recommendation models.
    
    Args:
        sequences (list): List of (user_id, item_sequence) tuples
        item_map (dict): Dictionary mapping original item IDs to continuous indices
        item_to_domain (dict): Dictionary mapping item IDs to domain names
        domain_map (dict): Dictionary mapping domain names to indices
        neg_items_per_pos (int): Number of negative items to sample per positive item
    """
    
    def __init__(self, sequences, item_map, item_to_domain, domain_map, neg_items_per_pos=100):
        self.sequences = sequences
        self.item_map = item_map
        self.item_to_domain = item_to_domain
        self.domain_map = domain_map
        self.neg_items_per_pos = neg_items_per_pos
        self.all_item_ids = list(item_map.values())
        self.num_items = len(item_map)
        
        # Create reverse mapping for efficient lookup
        self.id_to_item = {v: k for k, v in item_map.items()}
    
    def __len__(self):
        return len(self.sequences)
    
    def __getitem__(self, idx):
        """
        Get a training sample.
        
        Returns:
            tuple: (user_sequence, positive_item, negative_items, domain_id)
        """
        # A sequence is a tuple: (user_id, [item_ids])
        user_id, item_sequence = self.sequences[idx]
        
        # Take the last item as the positive sample
        positive_item = item_sequence[-1]
        
        # The sequence is everything but the last item
        user_sequence = item_sequence[:-1]
        
        # Get the domain ID for the positive item
        domain_name = self.item_to_domain.get(positive_item, 'Unknown')
        domain_id = self.domain_map.get(domain_name, -1)
        
        # Sample negative items
        negative_items = self.sample_negatives(user_sequence, positive_item)
        
        return (
            torch.tensor(user_sequence, dtype=torch.long),
            torch.tensor(positive_item, dtype=torch.long),
            torch.tensor(negative_items, dtype=torch.long),
            torch.tensor(domain_id, dtype=torch.long)
        )
    
    def sample_negatives(self, user_sequence, positive_item):
        """
        Sample negative items that the user has not interacted with.
        
        Args:
            user_sequence (list): User's interaction sequence
            positive_item (int): Positive item ID
            
        Returns:
            list: List of negative item IDs
        """
        all_interacted_items = set(user_sequence) | {positive_item}
        neg_samples = []
        
        while len(neg_samples) < self.neg_items_per_pos:
            # Sample a random item ID
            neg_item = np.random.randint(1, self.num_items + 1)
            
            # Ensure it's not a positive or previously interacted item
            if neg_item not in all_interacted_items:
                neg_samples.append(neg_item)
        
        return neg_samples


def preprocess_data(df_ratings, df_movies, sequence_length, min_user_interactions=5):
    """
    Main function for data preprocessing and dataset creation.
    
    Args:
        df_ratings (pd.DataFrame): Ratings dataframe
        df_movies (pd.DataFrame): Movies dataframe
        sequence_length (int): Maximum sequence length
        min_user_interactions (int): Minimum interactions per user
        
    Returns:
        tuple: (dataset, item_map, domain_weights)
    """
    print("Starting data preprocessing...")
    
    # Merge datasets
    df = pd.merge(df_ratings, df_movies, on='movieId')
    print(f"Merged dataset shape: {df.shape}")
    
    # Filter for users with sufficient interactions
    user_counts = df['userId'].value_counts()
    active_users = user_counts[user_counts >= min_user_interactions].index
    df = df[df['userId'].isin(active_users)]
    print(f"After filtering active users: {df.shape}")
    
    # Map item IDs to a continuous range
    all_item_ids = sorted(df['movieId'].unique())
    item_map = {item_id: i + 1 for i, item_id in enumerate(all_item_ids)}
    df['item_id'] = df['movieId'].map(item_map)
    
    print(f"Number of unique items: {len(item_map)}")
    
    # Map genres to domains and create item-to-domain mapping
    all_genres = set()
    for genres in df['genres'].unique():
        if pd.notna(genres):
            all_genres.update(genres.split('|'))
    
    all_genres = sorted(list(all_genres))
    domain_map = {genre: i for i, genre in enumerate(all_genres)}
    
    print(f"Number of domains: {len(domain_map)}")
    print(f"Domains: {all_genres[:10]}...")  # Show first 10 domains
    
    # Create item-to-domain mapping
    item_to_domain = {}
    for movie_id, genres in zip(df_movies['movieId'], df_movies['genres']):
        mapped_id = item_map.get(movie_id)
        if mapped_id is not None and pd.notna(genres):
            # For simplicity, assign the first genre as the domain
            item_to_domain[mapped_id] = genres.split('|')[0]
    
    # Calculate domain sparsity for dynamic weighting
    domain_counts = defaultdict(int)
    for genres in df['genres']:
        if pd.notna(genres):
            for genre in genres.split('|'):
                domain_counts[genre] += 1
    
    # Calculate inverse frequency weights
    domain_weights = {}
    for genre, count in domain_counts.items():
        if count > 0:
            domain_weights[genre] = 1.0 / count
    
    # Normalize weights to avoid numerical instability
    if domain_weights:
        max_weight = max(domain_weights.values())
        domain_weights = {d: w / max_weight for d, w in domain_weights.items()}
    
    print(f"Domain weights calculated for {len(domain_weights)} domains")
    
    # Sort interactions chronologically
    df.sort_values(by=['userId', 'timestamp'], inplace=True)
    
    # Create user sequences
    user_sequences = df.groupby('userId')['item_id'].apply(list).tolist()
    print(f"Created {len(user_sequences)} user sequences")
    
    # Filter sequences to be of consistent length
    valid_sequences = [seq for seq in user_sequences if len(seq) > sequence_length]
    print(f"Valid sequences (length > {sequence_length}): {len(valid_sequences)}")
    
    # Create training sequences
    train_sequences = []
    for seq in valid_sequences:
        for i in range(1, len(seq) - sequence_length):
            train_sequences.append((0, seq[i:i+sequence_length+1]))  # +1 for positive item
    
    print(f"Created {len(train_sequences)} training sequences")
    
    return (
        MovieLensDataset(train_sequences, item_map, item_to_domain, domain_map),
        item_map,
        domain_weights
    )


def create_test_sets(df_ratings, df_movies, domains, sequence_length, item_map, min_interactions=100):
    """
    Creates specialized test sets for specific domains.
    
    Args:
        df_ratings (pd.DataFrame): Ratings dataframe
        df_movies (pd.DataFrame): Movies dataframe
        domains (list): List of domain names to create test sets for
        sequence_length (int): Sequence length
        item_map (dict): Item ID mapping
        min_interactions (int): Minimum interactions for power users
        
    Returns:
        dict: Dictionary mapping domain names to test sets
    """
    test_sets = {}
    df = pd.merge(df_ratings, df_movies, on='movieId')
    df['item_id'] = df['movieId'].map(item_map)
    df.sort_values(by=['userId', 'timestamp'], inplace=True)
    
    for domain in domains:
        print(f"Creating test set for domain: {domain}")
        
        # Identify movies in the domain
        domain_movies = df_movies[
            df_movies['genres'].str.contains(domain, na=False)
        ]['movieId'].unique()
        
        domain_movie_ids = {item_map[mid] for mid in domain_movies if mid in item_map}
        print(f"Found {len(domain_movie_ids)} movies in {domain} domain")
        
        if len(domain_movie_ids) == 0:
            print(f"Warning: No movies found for domain {domain}")
            test_sets[domain] = []
            continue
        
        # Get sequences for power users in this domain
        domain_df = df[df['genres'].str.contains(domain, na=False)]
        user_counts = domain_df['userId'].value_counts()
        power_users = user_counts[user_counts >= min_interactions].index
        
        print(f"Found {len(power_users)} power users for {domain} domain")
        
        if len(power_users) == 0:
            print(f"Warning: No power users found for domain {domain}")
            test_sets[domain] = []
            continue
        
        # Create test sequences
        test_sequences = []
        for user_id in power_users:
            user_seq_df = df[df['userId'] == user_id]
            user_seq_list = user_seq_df['item_id'].tolist()
            
            if len(user_seq_list) > sequence_length:
                # Take the last part of the sequence for testing
                test_sequence = user_seq_list[-(sequence_length + 1):]
                user_input = test_sequence[:-1]
                relevant_items = torch.tensor(test_sequence[-1:], dtype=torch.long)
                test_sequences.append((user_input, relevant_items))
        
        test_sets[domain] = test_sequences
        print(f"Created {len(test_sequences)} test sequences for {domain}")
    
    return test_sets


def load_movielens_data(data_path, subset_size=None):
    """
    Load MovieLens dataset from files.
    
    Args:
        data_path (str): Path to data directory
        subset_size (int, optional): Number of ratings to load (for quick demo)
        
    Returns:
        tuple: (df_ratings, df_movies)
    """
    ratings_path = os.path.join(data_path, "ratings.csv")
    movies_path = os.path.join(data_path, "movies.csv")
    
    if not os.path.exists(ratings_path):
        raise FileNotFoundError(f"Ratings file not found: {ratings_path}")
    if not os.path.exists(movies_path):
        raise FileNotFoundError(f"Movies file not found: {movies_path}")
    
    print(f"Loading ratings from {ratings_path}")
    df_ratings = pd.read_csv(ratings_path, nrows=subset_size)
    
    print(f"Loading movies from {movies_path}")
    df_movies = pd.read_csv(movies_path)
    
    print(f"Loaded {len(df_ratings)} ratings and {len(df_movies)} movies")
    
    return df_ratings, df_movies


def analyze_domain_sparsity(df_ratings, df_movies):
    """
    Analyze domain sparsity in the dataset.
    
    Args:
        df_ratings (pd.DataFrame): Ratings dataframe
        df_movies (pd.DataFrame): Movies dataframe
        
    Returns:
        dict: Domain sparsity statistics
    """
    df = pd.merge(df_ratings, df_movies, on='movieId')
    
    # Count interactions per domain
    domain_counts = defaultdict(int)
    for genres in df['genres']:
        if pd.notna(genres):
            for genre in genres.split('|'):
                domain_counts[genre] += 1
    
    # Sort by count
    sorted_domains = sorted(domain_counts.items(), key=lambda x: x[1])
    
    print("Domain sparsity analysis:")
    print("=" * 50)
    for domain, count in sorted_domains:
        percentage = (count / len(df)) * 100
        print(f"{domain:20} {count:8,} ({percentage:5.2f}%)")
    
    return dict(sorted_domains)


def create_data_summary(df_ratings, df_movies, item_map, domain_weights):
    """
    Create a summary of the processed data.
    
    Args:
        df_ratings (pd.DataFrame): Original ratings dataframe
        df_movies (pd.DataFrame): Original movies dataframe
        item_map (dict): Item ID mapping
        domain_weights (dict): Domain weights
        
    Returns:
        dict: Data summary statistics
    """
    summary = {
        'total_ratings': len(df_ratings),
        'total_movies': len(df_movies),
        'unique_items': len(item_map),
        'unique_domains': len(domain_weights),
        'sparsest_domain': min(domain_weights.items(), key=lambda x: x[1])[0],
        'densest_domain': max(domain_weights.items(), key=lambda x: x[1])[0],
        'domain_weights': domain_weights
    }
    
    return summary
