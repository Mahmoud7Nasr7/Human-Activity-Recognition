# Human Activity Recognition with CNN, LSTM and CNN-LSTM

A reproducible PyTorch implementation for the UCI HAR smartphone inertial-signal dataset.

## 1. Project structure

```text
Human-Activity-Recognition/
├── data/
│   └── UCI HAR Dataset/
│       ├── train/
│       │   ├── Inertial Signals/
│       │   ├── subject_train.txt
│       │   └── y_train.txt
│       └── test/
│           ├── Inertial Signals/
│           ├── subject_test.txt
│           └── y_test.txt
├── notebooks/
│   ├── 01_eda.ipynb
│   └── 02_final_pipeline.ipynb
├── results/
│   ├── figures/
│   └── saved_models/
└── src/
    ├── data_loader.py
    ├── preprocessing.py
    ├── models.py
    ├── train.py
    └── evaluate.py
```

The dataset files are not bundled. Extract the official UCI HAR archive so that the `UCI HAR Dataset` directory is directly inside `data/`.

## 2. Environment

Python 3.10 or 3.11 is recommended.

```bash
python -m venv .venv
.venv\\Scripts\\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 3. Experiments

Four experiments are implemented independently in `src/models.py`:

1. `cnn`: Conv1D baseline.
2. `lstm`: recurrent baseline.
3. `cnn_lstm`: proposed CNN feature extractor + standard LSTM.
4. `improved`: same CNN feature extractor + bidirectional LSTM.

Input is a sequence of 128 time steps and 9 inertial channels. The six UCI HAR activity labels are mapped to zero-based class indices internally.

## 4. Train

From the project root:

```bash
python src/train.py --model all --epochs 50 --batch-size 64
```

Train one architecture only:

```bash
python src/train.py --model cnn_lstm
```

Training uses a subject-grouped train/validation split from the official training partition. The official test partition is not used for fitting or model selection. Channel-wise mean and standard deviation are fitted on the training subset only, then applied to validation and test data. Early stopping monitors validation loss.

## 5. Evaluate

After training completes:

```bash
python src/evaluate.py --model all
```

Outputs include accuracy, macro precision, macro recall, macro F1, per-class classification reports, confusion matrices, learning curves and a comparison chart. Results are written to `results/`.

## 6. Important methodological notes

- Do not randomly mix windows from the same subject across training and validation. The implementation uses `GroupShuffleSplit` on subject IDs.
- Do not use the official test set for hyperparameter tuning.
- Macro metrics give each activity equal weight.
- Confusion matrices use true labels as rows and predicted labels as columns.
- The improved model is an experimental comparison, not guaranteed to outperform the proposed model.
- No numerical result is claimed until the training and evaluation commands have actually been run on the dataset.

## 7. Expected outputs

```text
results/
├── evaluation_metrics.json
├── preprocessing_stats.npz
├── data_split_indices_and_labels.npz
├── cnn_history.json
├── lstm_history.json
├── cnn_lstm_history.json
├── improved_history.json
├── figures/
│   ├── *_confusion_matrix.png
│   ├── *_learning_curves.png
│   └── model_comparison.png
└── saved_models/
    ├── cnn_best.pt
    ├── lstm_best.pt
    ├── cnn_lstm_best.pt
    └── improved_best.pt
```
