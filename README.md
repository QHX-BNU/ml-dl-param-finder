# ml-dl-param-finder

Automatic hyperparameter search for both machine learning and deep learning models.

## Features

- **Machine Learning**: scikit-learn with Optuna-based hyperparameter optimization
- **Deep Learning**: PyTorch TabularMLP with Optuna search
- **Reproducibility**: Seed management, experiment tracking, artifact saving
- **No Data Leakage**: Preprocessing inside sklearn Pipeline / ColumnTransformer
- **Structured Outputs**: Config, logs, trials, metrics, and model artifacts per run

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Generate sample data
python scripts/make_sample_data.py

# 3. Run ML pipeline (RandomForestClassifier)
python -m src.main --config configs/ml_random_forest.yaml

# 4. Run DL pipeline (TabularMLP)
python -m src.main --config configs/dl_mlp.yaml

# 5. Run smoke tests
pytest
```

Or run everything at once:

```bash
bash scripts/run_smoke.sh
```

## Installation

```bash
# Clone the repository
git clone <repo-url>
cd ml-dl-param-finder

# Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # Linux/macOS
# or: venv\Scripts\activate  # Windows

# Install dependencies
pip install -r requirements.txt
```

### Requirements

- Python >= 3.9
- scikit-learn >= 1.3.0
- pandas >= 2.0.0
- numpy >= 1.24.0
- optuna >= 3.3.0
- torch >= 2.0.0
- pyyaml >= 6.0
- joblib >= 1.3.0
- pytest >= 7.4.0

## Project Structure

```
ml-dl-param-finder/
├── configs/
│   ├── ml_random_forest.yaml   # ML config
│   └── dl_mlp.yaml             # DL config
├── scripts/
│   ├── make_sample_data.py     # Generate synthetic data
│   └── run_smoke.sh            # End-to-end smoke test
├── src/
│   ├── main.py                 # CLI entry point & orchestrator
│   ├── data/                   # Data loading, preprocessing, splitting
│   ├── models/                 # Model registries & search spaces
│   ├── optimization/           # Optuna search logic
│   ├── training/               # ML & DL training loops
│   ├── evaluation/             # Metrics computation
│   ├── experiments/            # Experiment tracking & artifacts
│   └── utils/                  # Config, seed, logging, I/O, device
├── tests/
│   ├── test_config.py          # Config loading tests
│   ├── test_smoke_ml.py        # ML pipeline smoke tests
│   └── test_smoke_dl.py        # DL pipeline smoke tests
├── data/                       # Dataset storage
├── outputs/                    # Experiment outputs (git-ignored)
└── requirements.txt
```

## Configuration

Configs are YAML files with the following structure:

```yaml
data:
  path: data/sample_classification.csv   # Path to CSV dataset
  target: target                          # Target column name

task:
  type: classification                    # Task type
  metric: accuracy                        # Optimization metric

model:
  family: ml                              # "ml" or "dl"
  name: random_forest                     # Model name

search:
  algorithm: optuna                       # Search algorithm
  n_trials: 20                            # Number of Optuna trials

split:
  train_size: 0.7                         # Train split ratio
  val_size: 0.15                          # Validation split ratio
  test_size: 0.15                         # Test split ratio

runtime:
  seed: 42                                # Random seed
  output_dir: outputs                     # Output directory
```

### Supported Models

**Machine Learning** (`family: ml`):
- `random_forest` — RandomForestClassifier with hyperparameter search

**Deep Learning** (`family: dl`):
- `tabular_mlp` — Multi-layer perceptron for tabular data

## Output Structure

Each run creates a timestamped experiment directory:

```
outputs/{experiment_id}/
├── config.yaml              # Copy of run configuration
├── run.log                  # Execution log
├── trials.csv               # All Optuna trials
├── best_params.json         # Best hyperparameters found
├── metrics.json             # Final evaluation metrics
├── best_model.joblib        # Saved sklearn model (ML)
├── best_model.pt            # Saved PyTorch model (DL)
└── training_history.csv     # Training history (DL only)
```

## Adding Custom Data

Prepare a CSV file with features and a target column, then update the config:

```yaml
data:
  path: data/your_dataset.csv
  target: your_target_column
```

The pipeline automatically handles:
- Numerical features: imputation + scaling
- Categorical features: imputation + one-hot encoding

## Running Tests

```bash
# Run all tests
pytest

# Run only fast tests (skip slow smoke tests)
pytest -m "not slow"

# Run specific test file
pytest tests/test_config.py
```

## License

MIT
