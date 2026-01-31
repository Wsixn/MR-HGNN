
---

# MR-HGNN: Multi-Relational Heterogeneous Graph Neural Network

This repository contains the official PyTorch implementation of the proposed
MR-HGNN framework described in the paper.

**"Multi-Relational Heterogeneous Graph Neural Network for Dynamic Relations and Hierarchical Interactions"**

**MR-HGNN** is a novel framework designed to address dynamic semantic awareness and hierarchical feature interactions in heterogeneous graphs. It integrates:

1. **DRAN (Dynamic Relation Aggregation Network)**: Captures dynamic relation weights using LSTM-based attention.
2. **MIM (Multi-level Interaction Module)**: Fuses node, relation, and semantic-level features.
3. **RSP (Residual-enhanced Semantic Propagation)**: Residual-enhanced Semantic Propagation.
4. **Structural Contrastive Learning**: A cold-start enhancement mechanism using Louvain-based structural sampling.

---

## 📂 Project Structure

```text
MR-HGNN/
├── data/
│   ├── Amazon-M/          # Processed Amazon-M dataset files
│   ├── Yelp/              # Processed Yelp dataset files
│   └── DBLP/              # Directory for DBLP (Raw files go to data/DBLP/raw/)
├── src/
│   ├── layers/            # Model layers (DRAN, MIM, RSP)
│   ├── models/            # MRHGNN model assembly
│   └── utils/             # Data loaders and utilities
├── main.py                # Main entry point for training and testing,and Contrastive Learning(Louvain)
├── requirements.txt       # Python dependencies
└── README.md              # Project documentation

```

---

## 🛠️ Environment Requirements

To reproduce the experimental pipeline, please create a virtual environment and install the required packages.

**Core Dependencies:**

* Python >= 3.8
* PyTorch >= 1.10 (CUDA recommended)
* NumPy
* SciPy
* NetworkX
* scikit-learn
* python-louvain (for Structural Sampling)

**Installation:**

```bash
# 1. Create a virtual environment (optional but recommended)
conda create -n mrhgnn python=3.8
conda activate mrhgnn

# 2. Install dependencies
pip install -r requirements.txt

```

*Note: Ensure your PyTorch version matches your CUDA version.*

---

## 📊 Datasets & Preprocessing

We use three heterogeneous graph datasets: **Amazon-M**, **Yelp**, and **DBLP**.

The experimental results reported in the paper were obtained using the full datasets collected from their official sources, together with carefully tuned hyperparameters.
### 1. Processed Datasets (Amazon-M & Yelp)

For Yelp and Amazon-M, we provide processed data and representative subsets in
this repository. Due to storage limitations and data usage/privacy policies, the
full datasets used in the experiments cannot be directly redistributed.

Processed `.npz` and `.npy` files for **Amazon-M** and **Yelp** are included in the `data/` directory. You can run experiments on these datasets directly.


### 2. DBLP Dataset 

Due to data distribution policies, we cannot directly redistribute the processed DBLP files. However, we provide a **preprocessing script** to generate the required format from raw data.

**Steps to Reproduce  Data**

The preprocessing pipeline includes the following steps:

1.Raw data collection from official dataset sources.

2.Heterogeneous graph construction, including:

(1)Adjacency construction

(2)Community discovery preprocessing:

3.The Louvain algorithm is applied to the original graph as a preprocessing step to extract community-level structural information.

4.Feature extraction and normalization.

5.Train/validation/test split generation.

Example preprocessing for DBLP:
```bash
python data/DBLP/preprocess_dblp.py --raw_dir data/DBLP/raw --output_dir data/DBLP --dim 64
```

*This script performs ID mapping, global adjacency construction, and feature initialization as described in the paper.*

---

## ⚙️ Configuration & Hyperparameters

The default hyperparameters are chosen based on empirical validation on the validation set. Below is the rationale for key hyperparameter selections:

| Hyperparameter | Value | Rationale / Selection Basis |
| --- | --- | --- |
| **Hidden Dimension** (`d`) | 64 | Balances model capacity and computational efficiency. `d=64` was sufficient to capture semantic nuances without overfitting on these datasets. |
| **Number of Hops** (`K`) | 2 | Captures 2-hop structural information. Setting `K>2` led to over-smoothing, while `K=1` failed to capture higher-order semantics. |
| **Temperature** (`tau`) | 0.1 | Standard value for Contrastive Learning (e.g., SimCLR). A lower temperature (`0.1`) sharpens the distribution, forcing the model to distinguish hard negatives better. |
| **Contrastive Weight** (`lambda`) | 0.1 | Controls the contribution of the auxiliary self-supervised task. `0.1` provided a stable regularization effect without dominating the main classification task. |
| **Dropout** | 0.5 | Applied to attention weights and hidden layers to prevent overfitting, especially given the high dimensionality of sparse graph features. |
| **Optimizer** | Adam | Chosen for its adaptive learning rate capabilities, effective for sparse data optimization. |
| **Learning Rate** | 0.005 | Found via grid search in `{0.001, 0.005, 0.01}`. |

---

## 🚀 Usage

The `main.py` script handles training, validation, and testing. It automatically detects the dataset configuration and aligns the global node indices.

### Generic Command

```bash
python main.py --dataset <DATASET_NAME>

```

### 1. Run on Amazon-M

```bash
python main.py --dataset Amazon-M

```

### 2. Run on Yelp

```bash
python main.py --dataset Yelp

```

### 3. Run on DBLP

(Ensure you have run `scripts/preprocess_dblp.py` first)

```bash
python main.py --dataset DBLP

```


---

## 📈 Expected Results

The code will print training loss and validation metrics (Macro-F1 and Micro-F1)
for each epoch. After training, the best-performing model on the validation set
will be evaluated on the test set.

---
##  Data Availability

* The released code faithfully follows the model architecture and training pipeline described in the paper.

* Minor discrepancies between the default execution results and the reported results may arise due to:

  * Dataset scale differences

  * Random initialization

  * Hyperparameter tuning

  * Such discrepancies are common in graph neural network models.

* The repository is provided to improve transparency, reproducibility of the experimental workflow, and clarity of implementation.



## 📧 Contact

For any questions regarding the code or datasets, please open an issue or contact the corresponding author at: `2019220572@cqsxzy.edu.cn`.
