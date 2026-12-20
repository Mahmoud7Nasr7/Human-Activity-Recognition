"""Evaluate saved best checkpoints on the untouched official test split."""
import argparse, json
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import TensorDataset, DataLoader
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support,
                             classification_report, confusion_matrix)
from data_loader import load_uci_har, ACTIVITY_NAMES
from preprocessing import ChannelStandardizer
from models import build_model

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT/"data"/"UCI HAR Dataset"
RESULTS = ROOT/"results"; MODEL_DIR=RESULTS/"saved_models"; FIG_DIR=RESULTS/"figures"
NAMES = [ACTIVITY_NAMES[i] for i in range(1,7)]

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--model", choices=["all","cnn","lstm","cnn_lstm","improved"], default="all")
    p.add_argument("--batch-size",type=int,default=128)
    args=p.parse_args()
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    (_,_,_), (X_test,y_test,_) = load_uci_har(DATA_DIR)
    stats=np.load(RESULTS/"preprocessing_stats.npz")
    X_test=((X_test-stats["mean"])/stats["std"]).astype(np.float32)
    loader=DataLoader(TensorDataset(torch.from_numpy(X_test),torch.from_numpy(y_test).long()),
                      batch_size=args.batch_size,shuffle=False)
    selected=["cnn","lstm","cnn_lstm","improved"] if args.model=="all" else [args.model]
    summaries={}
    for name in selected:
        checkpoint=torch.load(MODEL_DIR/f"{name}_best.pt",map_location=device,weights_only=False)
        model=build_model(name).to(device); model.load_state_dict(checkpoint["model_state_dict"]); model.eval()
        predictions=[]
        with torch.no_grad():
            for xb,_ in loader: predictions.extend(model(xb.to(device)).argmax(1).cpu().numpy().tolist())
        pred=np.asarray(predictions)
        precision,recall,f1,_=precision_recall_fscore_support(y_test,pred,average="macro",zero_division=0)
        summary={"accuracy":accuracy_score(y_test,pred),"macro_precision":precision,
                 "macro_recall":recall,"macro_f1":f1,
                 "classification_report":classification_report(y_test,pred,target_names=NAMES,zero_division=0,output_dict=True)}
        summaries[name]=summary
        cm=confusion_matrix(y_test,pred)
        plt.figure(figsize=(9,7)); sns.heatmap(cm,annot=True,fmt="d",cmap="Blues",
            xticklabels=NAMES,yticklabels=NAMES)
        plt.xlabel("Predicted label"); plt.ylabel("True label"); plt.title(f"{name}: Test Confusion Matrix")
        plt.xticks(rotation=35,ha="right"); plt.tight_layout()
        plt.savefig(FIG_DIR/f"{name}_confusion_matrix.png",dpi=160); plt.close()
        print(f"{name}: accuracy={summary['accuracy']:.4f}, macro-F1={f1:.4f}")
    (RESULTS/"evaluation_metrics.json").write_text(json.dumps(summaries,indent=2))
   
    metric_names=["accuracy","macro_precision","macro_recall","macro_f1"]
    labels=list(summaries)
    x=np.arange(len(labels)); width=0.19
    plt.figure(figsize=(10,6))
    for i,m in enumerate(metric_names):
        plt.bar(x+(i-1.5)*width,[summaries[n][m] for n in labels],width,label=m)
    plt.xticks(x,labels); plt.ylim(0,1.05); plt.ylabel("Score"); plt.title("Official Test Set Comparison")
    plt.legend(); plt.tight_layout(); plt.savefig(FIG_DIR/"model_comparison.png",dpi=160); plt.close()
  
    for name in labels:
        hist=json.loads((RESULTS/f"{name}_history.json").read_text())
        fig,axes=plt.subplots(1,2,figsize=(12,4))
        axes[0].plot(hist["train_loss"],label="Train"); axes[0].plot(hist["val_loss"],label="Validation")
        axes[0].set_title("Loss"); axes[0].set_xlabel("Epoch"); axes[0].legend()
        axes[1].plot(hist["train_accuracy"],label="Train"); axes[1].plot(hist["val_accuracy"],label="Validation")
        axes[1].set_title("Accuracy"); axes[1].set_xlabel("Epoch"); axes[1].legend()
        fig.suptitle(name); fig.tight_layout(); fig.savefig(FIG_DIR/f"{name}_learning_curves.png",dpi=160); plt.close(fig)
    print(f"Saved metrics and figures under {RESULTS}")

if __name__=="__main__": main()
