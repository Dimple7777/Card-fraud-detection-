# Credit Card Fraud Detection System

**INSE 6450 – Fall 2026 **


GitHub: [(https://github.com/Zarchi1992/INSE-6450-Fall-Sem-credit-card-fraud-detection)]

---

## Project Overview

This project develops an AI/ML-based system for detecting fraudulent credit card transactions. 

The task is formulated as a **binary classification problem**:

- `0` (`is_fraud = 0`) — legitimate transaction
- `1` (`is_fraud = 1`) — fraudulent transaction

The main challenge is **extreme class imbalance**: fraud makes up well under 1% of all transactions, so accuracy alone is misleading. Evaluation focuses on precision, recall, F1 and PR-AUC.

## Dataset

| Item | Details |
|---|---|
| Name | Credit Card Transactions Fraud Detection Dataset |
| Source | [Kaggle (kartik2112/fraud-detection)](https://www.kaggle.com/datasets/kartik2112/fraud-detection) |
| Type | Simulated transactions generated with the Sparkov tool |
| Period | 1 Jan 2019 – 31 Dec 2020 |
| Train file | `fraudTrain.csv` (≈ 1.3M transactions, Jan 2019 – Jun 2020) |
| Test file | `fraudTest.csv` (≈ 556K transactions, Jun – Dec 2020) |
| Target | `is_fraud` |

### Key fields

- **Transaction:** timestamp, amount (`amt`), merchant, merchant category, transaction ID
- **Customer:** card number, gender, job, date of birth, address, city population, coordinates
- **Merchant location:** `merch_lat`, `merch_long`
- **Label:** `is_fraud`

---

---

## Data Processing Pipeline

1. **Load** raw train and test CSV files
2. **Clean:** parse timestamps and dates of birth, remove duplicate transactions, check missing values
3. **Engineer features** 
4. **Encode** merchant category using one-hot encoding fit on the training set only
5. **Save** processed datasets and EDA figures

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

---



## Repository Structure

```
credit-card-fraud-detection-project/
├── README.md
├── requirements.txt
├── .gitignore
├── data/
│   ├── README.md                
│   ├── raw/                     
│   └── processed/               
├── notebooks/
│   └── 01_data_exploration.ipynb
└── outputs/
    └── figures/
        ├── class_distribution.png
        └── correlation_heatmap.png
```

**Outputs**

- `data/processed/train_processed.csv`, `data/processed/test_processed.csv`
- `outputs/figures/*.png`

---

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

Dataset: Shenoy, K. *Credit Card Transactions Fraud Detection Dataset*. Kaggle.
https://www.kaggle.com/datasets/kartik2112/fraud-detection

[1] P. Vincent, H. Larochelle, Y. Bengio, and P.-A. Manzagol, “Extracting and composing robust features with denoising autoencoders,” in Proc. ICML, 2008, pp. 1096–1103. 

[2] A. Dal Pozzolo, G. Boracchi, O. Caelen, C. Alippi, and G. Bontempi, “Credit card fraud detection: A realistic modeling and a novel learning strategy,” IEEE Trans. Neural Netw. Learn. Syst., vol. 29, no. 8, pp. 3784–3797, 2018. 

[3] B. Settles, “Active learning literature survey,” Univ. of Wisconsin–Madison, Comput. Sci. Tech. Rep. 1648, 2009. 

[4] L. Ruff et al., “Deep semi-supervised anomaly detection,” in Proc. ICLR, 2020. 


---

