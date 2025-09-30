# Adaptive Weighted Loss for Sequential Recommendations on Sparse Domains

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-1.12+-red.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

This repository contains the implementation for the research paper **"Adaptive Weighted Loss for Sequential Recommendations on Sparse Domains"** by Akshay Mittal and Vinay Venkatesh.

## 📋 Abstract

The effectiveness of single-model sequential recommendation architectures, while scalable, is often limited when catering to "power users" in sparse or niche domains. Our previous research, PinnerFormerLite, addressed this by using a fixed weighted loss to prioritize specific domains. However, this approach can be sub-optimal, as a single, uniform weight may not be sufficient for domains with very few interactions, where the training signal is easily diluted by the vast, generic dataset.

This paper proposes a novel, data-driven approach: a **Dynamic Weighted Loss function**. We introduce an adaptive algorithm that adjusts the loss weight for each domain based on its sparsity in the training data, assigning a higher weight to sparser domains and a lower weight to denser ones. This ensures that even rare user interests contribute a meaningful gradient signal, preventing them from being overshadowed.

## 🚀 Key Features

- **Dynamic Weighted Loss**: Adaptive weighting based on domain sparsity
- **Three Model Comparison**: Generic, Fixed-Weight, and Dynamic-Weight models
- **MovieLens 25M Dataset**: Comprehensive evaluation on real-world data
- **Power User Focus**: Specialized evaluation for users with concentrated interests
- **Reproducible Results**: Complete implementation with detailed documentation

## 📊 Results Summary

Our empirical validation on the MovieLens 25M Dataset shows significant improvements:

### Dense Domain (Horror)
- **Dynamic Model**: 20.1% improvement in Recall@10, 26.2% improvement in NDCG@10

### Sparse Domain (Film-Noir)
- **Dynamic Model**: 52.4% improvement in Recall@10, 74.5% improvement in NDCG@10

## 🛠️ Installation

### Prerequisites
- Python 3.8 or higher
- CUDA-compatible GPU (recommended for training)

### Setup

1. **Clone the repository:**
   ```bash
   git clone https://github.com/yourusername/adaptive-weighted-loss-recommendations.git
   cd adaptive-weighted-loss-recommendations
   ```

2. **Create a virtual environment:**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Download the MovieLens 25M Dataset:**
   - Visit [MovieLens 25M Dataset](https://grouplens.org/datasets/movielens/25m/)
   - Download and extract the dataset
   - Place `ratings.csv` and `movies.csv` in the `data/` directory

## 🏃‍♂️ Quick Start

### Basic Usage

Run the complete experiment pipeline:

```bash
python main.py
```

### Custom Configuration

```bash
python main.py \
    --epochs 10 \
    --batch_size 256 \
    --learning_rate 0.001 \
    --data_subset 100000 \
    --device cuda
```

### Command Line Arguments

| Argument | Default | Description |
|----------|---------|-------------|
| `--data_path` | `data/` | Path to data directory |
| `--epochs` | `10` | Number of training epochs |
| `--batch_size` | `256` | Batch size for training |
| `--learning_rate` | `0.001` | Learning rate for optimizer |
| `--embed_dim` | `256` | Embedding dimension |
| `--num_layers` | `4` | Number of transformer layers |
| `--num_heads` | `8` | Number of attention heads |
| `--ff_dim` | `1024` | Feed-forward dimension |
| `--sequence_length` | `100` | Maximum sequence length |
| `--fixed_weight` | `2.0` | Fixed weight for fixed-weight model |
| `--data_subset` | `100000` | Number of ratings to use (for quick demo) |
| `--device` | `auto` | Device to use (cuda/cpu/auto) |

## 📁 Project Structure

```
adaptive-weighted-loss-recommendations/
├── main.py                 # Main training and evaluation script
├── model.py               # Model definitions (PinnerFormer, DynamicWeightedLoss)
├── data_handler.py        # Data preprocessing and dataset utilities
├── requirements.txt       # Python dependencies
├── README.md             # This file
├── data/                 # Data directory (create this)
│   ├── ratings.csv       # MovieLens ratings (download required)
│   └── movies.csv        # MovieLens movies (download required)
├── results/              # Results directory (created automatically)
│   └── results.csv       # Evaluation results
└── notebooks/            # Jupyter notebooks for analysis
    └── analysis.ipynb    # Data analysis and visualization
```

## 🔬 Methodology

### Dynamic Weighted Loss

Our approach consists of two main stages:

1. **Domain Sparsity Measurement**: Calculate sparsity using inverse domain frequency
2. **Adaptive Loss Application**: Apply dynamic weights during training

The dynamic weight for each domain is calculated as:

```
w_d = (1 / frequency_d) / max(1 / frequency_i for all i)
```

### Model Architecture

- **Base Model**: PinnerFormer (Transformer-based sequential model)
- **Loss Function**: Sampled softmax with log-Q correction
- **Weighting**: Domain-specific dynamic weighting
- **Evaluation**: Recall@10, NDCG@10, Interest Entropy

## 📈 Evaluation Metrics

- **Recall@10**: Measures how well the model retrieves relevant items
- **NDCG@10**: Normalized Discounted Cumulative Gain for ranking quality
- **Interest Entropy**: Measures diversity of recommendations

## 🧪 Experiments

The implementation includes three models for comparison:

1. **Generic Model**: Standard PinnerFormer with uniform loss
2. **Fixed-Weight Model**: PinnerFormerLite with fixed domain weighting (h_d = 2.0)
3. **Dynamic-Weight Model**: Proposed adaptive weighting based on domain sparsity

### Training Configuration

- **Hardware**: NVIDIA T4 GPU (Google Colab Pro)
- **Framework**: PyTorch 1.12+
- **Optimizer**: AdamW (lr=0.001)
- **Batch Size**: 256
- **Epochs**: 10
- **Sequence Length**: 100

## 📊 Results

### Performance Comparison

| Model | Domain | Recall@10 | NDCG@10 | Improvement |
|-------|--------|-----------|---------|-------------|
| Generic | Horror | 0.229 | 0.183 | - |
| Fixed-Weight | Horror | 0.270 | 0.221 | +17.9% / +20.8% |
| **Dynamic-Weight** | **Horror** | **0.275** | **0.231** | **+20.1% / +26.2%** |
| Generic | Film-Noir | 0.082 | 0.051 | - |
| Fixed-Weight | Film-Noir | 0.095 | 0.065 | +15.8% / +27.5% |
| **Dynamic-Weight** | **Film-Noir** | **0.125** | **0.089** | **+52.4% / +74.5%** |

## 🔧 Development

### Running Tests

```bash
pytest tests/
```

### Code Formatting

```bash
black .
flake8 .
```

### Jupyter Notebooks

```bash
jupyter notebook notebooks/analysis.ipynb
```

## 📚 Citation

If you use this code in your research, please cite our paper:

```bibtex
@inproceedings{mittal2024adaptive,
  title={Adaptive Weighted Loss for Sequential Recommendations on Sparse Domains},
  author={Mittal, Akshay and Venkatesh, Vinay},
  booktitle={Proceedings of the IEEE Conference},
  year={2024}
}
```

## 👥 Authors

- **Akshay Mittal** - PhD Scholar, Senior IEEE Member, University of Cumberlands
  - ORCID: 0009-0008-5233-9248
  - Email: akshay.mittal@ieee.org

- **Vinay Venkatesh** - AI/ML Engineering
  - ORCID: 0009-0000-7824-4820
  - Email: vinay.venkatesh@ieee.org

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- **GroupLens Research Lab** for providing the MovieLens dataset
- **PyTorch Team** for the deep learning framework
- **Google Colab** for computational resources
- **Open Source Community** for the tools and libraries

## 🔗 Related Work

- [PinnerFormer: Sequence Modeling for User Representation at Pinterest](https://dl.acm.org/doi/10.1145/3534678.3539092)
- [Attention is All You Need](https://arxiv.org/abs/1706.03762)
- [BERT4Rec: Sequential Recommendation with Bidirectional Encoder Representations from Transformer](https://dl.acm.org/doi/10.1145/3357384.3357895)

## 📞 Contact

For questions or collaborations, please contact:
- Akshay Mittal: akshay.mittal@ieee.org
- Vinay Venkatesh: vinay.venkatesh@ieee.org

## 🐛 Issues and Contributions

We welcome contributions! Please feel free to:
- Report bugs by opening an issue
- Suggest new features
- Submit pull requests
- Improve documentation

---

**Note**: This implementation is for research purposes. For production use, additional considerations such as model serving, monitoring, and scalability should be addressed.
