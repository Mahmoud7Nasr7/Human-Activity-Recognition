"""Train one or all required HAR architectures."""
import argparse, json, random
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import TensorDataset, DataLoader
from data_loader import load_uci_har
from preprocessing import ChannelStandardizer, subject_train_val_split
from models import build_model

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "UCI HAR Dataset"
RESULTS = ROOT / "results"
MODEL_DIR = RESULTS / "saved_models"
FIG_DIR = RESULTS / "figures"
EXPERIMENTS = ["cnn", "lstm", "cnn_lstm", "improved"]

def seed_everything(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)

def make_loader(X, y, batch_size, shuffle):
    ds = TensorDataset(torch.from_numpy(X), torch.from_numpy(y).long())
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=0)

def train_one(name, train_data, val_data, args, device):
    Xtr, ytr = train_data; Xv, yv = val_data
    model = build_model(name).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    criterion = nn.CrossEntropyLoss()
    tr_loader = make_loader(Xtr, ytr, args.batch_size, True)
    va_loader = make_loader(Xv, yv, args.batch_size, False)
    history = {"train_loss": [], "val_loss": [], "train_accuracy": [], "val_accuracy": []}
    best_val, patience_left = float("inf"), args.patience
    best_path = MODEL_DIR / f"{name}_best.pt"
    for epoch in range(1, args.epochs + 1):
        model.train(); loss_sum = correct = count = 0
        for xb, yb in tr_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            logits = model(xb); loss = criterion(logits, yb)
            loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); optimizer.step()
            loss_sum += loss.item() * len(yb); correct += (logits.argmax(1) == yb).sum().item(); count += len(yb)
        train_loss, train_acc = loss_sum/count, correct/count
        model.eval(); val_loss_sum = val_correct = val_count = 0
        with torch.no_grad():
            for xb, yb in va_loader:
                xb, yb = xb.to(device), yb.to(device)
                logits = model(xb); loss = criterion(logits, yb)
                val_loss_sum += loss.item()*len(yb)
                val_correct += (logits.argmax(1) == yb).sum().item(); val_count += len(yb)
        val_loss, val_acc = val_loss_sum/val_count, val_correct/val_count
        for key, value in [("train_loss",train_loss),("val_loss",val_loss),
                           ("train_accuracy",train_acc),("val_accuracy",val_acc)]:
            history[key].append(float(value))
        print(f"{name} | epoch {epoch:02d}/{args.epochs} | loss {train_loss:.4f} | val_loss {val_loss:.4f} | val_acc {val_acc:.4f}")
        if val_loss < best_val:
            best_val, patience_left = val_loss, args.patience
            torch.save({"model_name":name, "model_state_dict":model.state_dict(),
                        "history":history, "best_val_loss":best_val}, best_path)
        else:
            patience_left -= 1
            if patience_left <= 0:
                print(f"Early stopping at epoch {epoch}."); break
    (RESULTS / f"{name}_history.json").write_text(json.dumps(history, indent=2))
    return history

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=EXPERIMENTS+["all"], default="all")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--patience", type=int, default=8)
    p.add_argument("--val-size", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    seed_everything(args.seed)
    MODEL_DIR.mkdir(parents=True, exist_ok=True); FIG_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS).mkdir(parents=True, exist_ok=True)
    (train_raw, y_train, subjects), (X_test, y_test, _) = load_uci_har(DATA_DIR)
    (Xtr, ytr, _), (Xv, yv, _) = subject_train_val_split(train_raw, y_train, subjects, args.val_size, args.seed)
    scaler = ChannelStandardizer().fit(Xtr)
    Xtr, Xv, X_test = scaler.transform(Xtr), scaler.transform(Xv), scaler.transform(X_test)
    np.savez_compressed(RESULTS/"preprocessing_stats.npz", mean=scaler.mean_, std=scaler.std_)
    np.savez_compressed(RESULTS/"data_split_indices_and_labels.npz", y_train=ytr, y_val=yv, y_test=y_test)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}; train={len(Xtr)}, validation={len(Xv)}, test={len(X_test)}")
    selected = EXPERIMENTS if args.model == "all" else [args.model]
    for name in selected:
        train_one(name, (Xtr,ytr), (Xv,yv), args, device)
    print("Training complete. Run: python src/evaluate.py")

if __name__ == "__main__":
    main()
