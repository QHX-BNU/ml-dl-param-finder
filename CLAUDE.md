## Project

Project name: `ml-dl-param-finder`

Goal: build a Python project that automatically searches good hyperparameters for both machine learning and deep learning models.

The project should support:
- traditional machine learning with scikit-learn
- deep learning with PyTorch
- Optuna-based hyperparameter optimization
- reproducible experiment tracking
- smoke tests

Prioritize a minimal runnable MVP before adding advanced features.

---

## Agent Team Workflow

Use Agent Team mode when available.

Team lead should coordinate these agents:

1. `architect`
   - project architecture
   - config format
   - module boundaries
   - file ownership

2. `ml`
   - scikit-learn ML pipeline
   - RandomForestClassifier
   - preprocessing with Pipeline and ColumnTransformer

3. `dl`
   - PyTorch TabularMLP
   - Dataset / DataLoader
   - training loop
   - checkpoint
   - early stopping

4. `optimization`
   - Optuna search
   - search space definitions
   - trials export

5. `experiment`
   - experiment_id
   - output directory
   - config, logs, metrics, params, model saving

6. `tester-reviewer`
   - smoke tests
   - basic review
   - detect data leakage and reproducibility issues

If Agent Team mode is unavailable, simulate the same roles in a single Claude Code session.

---

## Work Rules

Before editing code:
- each agent must provide a plan
- each agent must list files it intends to modify
- avoid multiple agents editing the same file
- resolve file conflicts before implementation

Implementation rules:
- build MVP first
- do not add complex distributed AutoML features initially
- do not put all logic into `src/main.py`
- keep modules small and clear
- use random seeds
- avoid hardcoded absolute paths
- use type hints where reasonable
- prefer readable research-style code

---

## MVP Scope

The MVP must support:

### Data

- CSV input
- user-specified target column
- automatic train / validation / test split
- numerical and categorical feature detection
- numerical preprocessing:
  - missing value imputation
  - scaling
- categorical preprocessing:
  - missing value imputation
  - one-hot encoding

### Machine Learning

- `RandomForestClassifier`
- Optuna hyperparameter search
- sklearn Pipeline to avoid data leakage
- save best model as `best_model.joblib`

### Deep Learning

- PyTorch `TabularMLP`
- Optuna hyperparameter search
- CPU / GPU automatic device selection
- early stopping
- checkpoint saving
- save best model as `best_model.pt`

### Experiment Outputs

Each run should create:

```text
outputs/{experiment_id}/
  config.yaml
  run.log
  trials.csv
  best_params.json
  metrics.json
  best_model.joblib or best_model.pt
  training_history.csv if applicable
```

---

## Required Project Structure

```text
ml-dl-param-finder/
  README.md
  requirements.txt
  CLAUDE.md
  configs/
    ml_random_forest.yaml
    dl_mlp.yaml
  scripts/
    make_sample_data.py
    run_smoke.sh
  data/
    README.md
  outputs/
    .gitkeep
  src/
    __init__.py
    main.py
    data/
      __init__.py
      loader.py
      preprocessing.py
      splitter.py
      torch_dataset.py
    models/
      __init__.py
      ml_registry.py
      dl_registry.py
      torch_models.py
      search_spaces.py
    optimization/
      __init__.py
      optuna_search.py
      sklearn_search.py
      search_runner.py
    training/
      __init__.py
      ml_train.py
      dl_train.py
      early_stopping.py
    evaluation/
      __init__.py
      metrics.py
    experiments/
      __init__.py
      tracker.py
      artifacts.py
    utils/
      __init__.py
      config.py
      seed.py
      logging.py
      io.py
      device.py
  tests/
    test_smoke_ml.py
    test_smoke_dl.py
    test_config.py
```

---

## Required Commands

The following commands must run successfully:

```bash
python scripts/make_sample_data.py
python -m src.main --config configs/ml_random_forest.yaml
python -m src.main --config configs/dl_mlp.yaml
pytest
```

Do not add advanced features until these pass.

---

## Suggested Configs

Provide at least:

```text
configs/ml_random_forest.yaml
configs/dl_mlp.yaml
```

Each config should include:

```yaml
data:
  path: data/sample_classification.csv
  target: target

task:
  type: classification
  metric: accuracy

model:
  family: ml  # ml or dl
  name: random_forest

search:
  algorithm: optuna
  n_trials: 20

split:
  train_size: 0.7
  val_size: 0.15
  test_size: 0.15

runtime:
  seed: 42
  output_dir: outputs
```

---

## Review Checklist

Before considering the project complete, check:

* no data leakage from preprocessing
* configs are saved with each run
* random seed is used
* model artifacts are saved
* trials are exported
* tests pass
* README explains setup and usage
