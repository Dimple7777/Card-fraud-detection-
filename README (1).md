# Credit Card Fraud Detection System

**INSE 6450 · Fall 2026**

This project uses an autoencoder to rank credit card transactions by reconstruction error so a fraud analyst can review the highest-scoring cases. Isolation Forest is the comparison model. The score is a measure of unusual behaviour. The binary label tracks the actual outcome and supports evaluation and simulated analyst feedback.

Fraud is rare in this dataset, so the experiments emphasize average precision (reported as PR-AUC), precision, F1, and Recall@1%. Recall@1% measures fraud caught in the highest-scoring 1% of transactions. The alert rate at the fixed validation cutoff is reported separately.

## Dataset

Download the [Credit Card Transactions Fraud Detection Dataset](https://www.kaggle.com/datasets/kartik2112/fraud-detection) by Kartik Shenoy. It contains simulated Sparkov transactions.

| File | Transactions | Use |
|---|---:|---|
| `fraudTrain.csv` | 1,296,675 | Historical training and chronological validation |
| `fraudTest.csv` | 555,719 | Later test transactions and simulated update/evaluation windows |

The key fields include timestamps, transaction amounts, merchant categories, card identifiers, customer and merchant coordinates, and `is_fraud` (0 for legitimate, 1 for fraud). Preprocessing parses dates, checks missing values and duplicates, constructs features from prior card activity, and fits feature transforms using training data. Keep the two raw CSVs local.

## Setup and run

From the repository root, use the same Python environment for package installation and the Jupyter kernel.

```bash
python -m pip install numpy pandas scikit-learn matplotlib seaborn imbalanced-learn jupyterlab joblib psutil kagglehub torch
cd notebook
python -m jupyterlab
```

Use the installation command above with the current checkout. The root `requirements.txt` has an invalid `PyTorch 2.11.0` entry. Use `torch==2.11.0` if pinning to that reported version and it is available for your environment. Add `joblib`, `psutil`, and `kagglehub` to the requirements file for the corresponding notebook cells.

Put `fraudTrain.csv` and `fraudTest.csv` alongside the notebooks. Launching from `notebook/` keeps the notebook working directory separate from the repository-root `data` file, which contains dataset links. The exploration notebook creates its own `data/processed/` under the working directory. Several notebooks also offer a KaggleHub download when the CSVs are missing.

Start each notebook in a fresh kernel and run its cells in order. With local Jupyter, skip the cells that only mount Google Drive in the robustness and replay notebooks. The replay experiment uses models and arrays initialized in earlier cells of that notebook. The HITL notebook uses `DATA_DIR = "."`, `OUTPUT_DIR = "outputs"`, and `RUN_SEEDS = "42,43,44"` by default.

## Notebook pipeline

| Stage | Notebook | What it does |
|---|---|---|
| Milestone 1 | [Data exploration](notebook/01_data_exploration_161026.ipynb) | Checks class imbalance and data quality, prepares features, and saves processed data and figures. |
| Milestone 2 | [Model training](notebook/02_model_training.ipynb) | Trains the autoencoder and Isolation Forest, runs ablations, and reports accuracy and efficiency metrics. |
| Milestone 3 | [Stress tests](notebook/Milestone3_stress_tests.ipynb) | Tests corrupted inputs, missing feature groups, out-of-distribution transactions, and changing fraud prevalence. |
| Milestone 3 | [Robustness evaluation](notebook/Milestone3_robustness_test.ipynb) | Evaluates the denoising ensemble and input sanitization under controlled perturbations. |
| Milestone 4 | [Experience replay and continual learning](notebook/Milestone4_Experience_Replay_Continual_learning.ipynb) | Simulates drift across chronological windows and compares a frozen model, recent-only fine-tuning, and experience replay. |
| Milestone 4 | [Human-in-the-loop simulation](notebook/Milestone_4_Human_in_the_loop.ipynb) | Uses simulated analyst labels in the known-anomaly experiment and evaluates the updated ensemble. |

The [HITL Python script](for%20gurleen/hitl_redteam.py) is also checked in. Run it from the repository root after placing the CSVs under `notebook/`:

```bash
python "for gurleen/hitl_redteam.py" --data notebook --out notebook/outputs --seeds 42,43,44
```

### Monitoring, active learning, and end-to-end demo

The stress tests include temporal drift evaluation, and the replay notebook implements controlled drift and model adaptation. To reproduce the dedicated monitoring dashboard and the random-versus-margin active-learning experiment from the report, the corresponding source files and run steps need to be added to the repository.

The separate classroom demo follows **load → score → detect drift → query a simulated analyst → update → validate**. It uses synthetic transactions to illustrate the workflow without a Sparkov download. Once `demo.py` and its dependencies are added to the repository, run `python demo.py` for the drift scenario and `python demo.py --stable` for the stable control. The demo's verified results are separate from the Sparkov experiments.

## Outputs

Paths below are relative to the working directory, which is `notebook/` for the setup above.

| Path | Contents |
|---|---|
| `data/processed/` | Processed training and test CSVs from the exploration notebook |
| `outputs/results/` | Training and stress-test metrics, plus HITL summaries and noise results |
| `outputs/figures/` | EDA, model comparison, and stress-test figures |
| `outputs/models/` | Saved checkpoints and model artifacts |
| `outputs/question4/` | Replay before/after metrics, update efficiency, and trajectory plots |

The repository already includes [the class distribution](output/class_distribution.png), [learning curves](output/learning_curves.png), [the test precision–recall curve](output/test_pr_curve.png), and [stress-test results](Stress%20tests/outputs/figures/stress_tests_summary.csv). The checked-in folder is `output/` (singular), while the notebooks generate `outputs/` (plural).

## Reproducibility

Use the original chronological data split, the seed settings recorded in each notebook, and the same Python and dependency versions when comparing runs. The exploration and baseline training notebooks use seed 42, the replay section uses seed 2026, and the HITL notebook defaults to seeds 42, 43, and 44. Record your environment alongside the results. Latency depends on hardware and batch size.

## Citation

Shenoy, K. [Credit Card Transactions Fraud Detection Dataset](https://www.kaggle.com/datasets/kartik2112/fraud-detection). Kaggle.
