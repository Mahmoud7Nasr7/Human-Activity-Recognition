# Human Activity Recognition (HAR) — CNN-LSTM Multi-Class Classification

Multi-class classification of 6 human activities (**Walking, Walking Upstairs, Walking Downstairs, Sitting, Standing, Laying**) using **1D-CNN + LSTM** on the **UCI HAR Dataset** (`Inertial Signals`).

## Setup
```bash
git clone <YOUR_REPO_URL>
cd HAR-CNN-LSTM
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

Download dataset into `data/UCI HAR Dataset/`:
[https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones)

## Team Branches (branch off `dev`)
| Member | Branch | Files |
| :--- | :--- | :--- |
| Member 1 | `feature/data-eda` | `src/data_loader.py`, `notebooks/01_eda.ipynb` |
| Member 2 | `feature/preprocessing` | `src/preprocessing.py` |
| Member 3 | `feature/baseline-models` | `src/models.py` (Baselines) |
| Member 4 | `feature/cnn-lstm` | `src/models.py` (CNN-LSTM), `src/train.py` |
| Member 5 | `feature/evaluation` | `src/evaluate.py`, `notebooks/02_final_pipeline.ipynb` |
