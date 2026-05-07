import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import argparse
import numpy as np
import torch
from config import (
    OUT_DIR, N_ARRHY, N_MI,
    ARRHYTHMIA_classes, MI_classes,
    ABLATION_CONFIGS,
)
from data import ECGDataset, make_ptb_loaders
from torch.utils.data import DataLoader
from model import ECGResNet, ECGResNetTransfer
from metrics import (
    get_predictions,
    plot_confusion_matrix,
    plot_training_history,
    extract_representations,
    plot_tsne_openTSNE,
    plot_tsne_two_panels,
)


def main(cfg):
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {DEVICE}")

    X_test  = np.load(os.path.join(OUT_DIR, "X_test_arrhy.npy"))
    Y_test  = np.load(os.path.join(OUT_DIR, "Y_test_arrhy.npy"))
    X_ptb_te    = np.load(os.path.join(OUT_DIR, "X_ptb_te.npy"))
    Y_ptb_te_oh = np.load(os.path.join(OUT_DIR, "Y_ptb_te_oh.npy"))

    test_loader = DataLoader(ECGDataset(X_test, Y_test),
                             batch_size=128, shuffle=False, num_workers=0)
    _, ptb_test_loader = make_ptb_loaders(
        X_ptb_te, Y_ptb_te_oh, 
        X_ptb_te, Y_ptb_te_oh,
        device=DEVICE, batch=128, num_workers=0
    )

    print("\n" + "="*55)
    print("Arrhythmia Classifier — Evaluation")
    print("="*55)

    arrhy_model = ECGResNet(num_classes=N_ARRHY, n_res_blocks=cfg["n_res_blocks"]).to(DEVICE)
    arrhy_ckpt_path = os.path.join(OUT_DIR, cfg["arrhy_ckpt"])
    ckpt = torch.load(arrhy_ckpt_path, map_location=DEVICE)
    arrhy_model.load_state_dict(ckpt["model_state"])
    print(f"Loaded best model (val_acc={ckpt['best_val_acc']:.4f} @ epoch {ckpt['epoch']})")
    y_true, y_pred = get_predictions(arrhy_model, test_loader, DEVICE)
    test_acc = (y_true == y_pred).mean()
    print(f"\nTest Accuracy: {test_acc*100:.2f}%  (paper target: ~93.4%)")

    history_path = os.path.join(OUT_DIR, f"arrhy_history_{cfg['arrhy_ckpt']}.npy")
    if os.path.exists(history_path):
        arrhy_history = np.load(history_path, allow_pickle=True).item()
        plot_training_history(arrhy_history, "Arrhythmia Classifier — Training")

    plot_confusion_matrix(y_true, y_pred, ARRHYTHMIA_classes, "Arrhythmia Confusion Matrix")

    print("\n" + "="*55)
    print("MI Classifier (Transfer) — Evaluation")
    print("="*55)

    
    ckpt = torch.load(arrhy_ckpt_path, map_location=DEVICE)
    arrhy_model.load_state_dict(ckpt["model_state"])

    transfer_model = ECGResNetTransfer(arrhy_model, num_classes=N_MI).to(DEVICE)
    transfer_ckpt_path = os.path.join(OUT_DIR, cfg["transfer_ckpt"])
    ckpt_mi = torch.load(transfer_ckpt_path, map_location=DEVICE)
    transfer_model.load_state_dict(ckpt_mi["model_state"])
    print(f"Best Test Accuracy: {ckpt_mi['best_acc']*100:.2f}%  (paper target: ~95.9%)")

    y_true_mi, y_pred_mi = get_predictions(transfer_model, ptb_test_loader, DEVICE)
    mi_acc = (y_true_mi == y_pred_mi).mean()
    print(f"Test Accuracy: {mi_acc*100:.2f}%")

    t_history_path = os.path.join(OUT_DIR, f"transfer_history_{cfg['transfer_ckpt']}.npy")
    if os.path.exists(t_history_path):
        transfer_history = np.load(t_history_path, allow_pickle=True).item()
        plot_training_history(
            {"tr_acc": transfer_history["tr_acc"], "val_acc": transfer_history["te_acc"]},
            "MI Classifier (Transfer) — Training"
        )

    plot_confusion_matrix(y_true_mi, y_pred_mi, MI_classes, "MI Classification Confusion Matrix")
    arrhy_ckpt_data = torch.load(arrhy_ckpt_path,    map_location="cpu")
    mi_ckpt_data    = torch.load(transfer_ckpt_path, map_location="cpu")

    print("\n" + "="*55)
    print("Paper Reproduction Results")
    print("="*55)
    print(f"Arrhythmia classification (MIT-BIH)")
    print(f"Ours  : {arrhy_ckpt_data['best_val_acc']*100:.1f}%")
    print(f"Paper : 93.4%")
    print()
    print(f"MI classification (PTB — Transfer Learning)")
    print(f"Ours  : {mi_ckpt_data['best_acc']*100:.1f}%")
    print(f"Paper : 95.9%")
    print("="*55)
    print()
    print("Transfer learning setup (paper Section III-C):")
    print("  - Backbone (conv layers): FROZEN from arrhythmia task")
    print("  - New FC head: trained on PTB with same Adam/LR schedule")
    print("  - Input representation: 32-d GAP vector from last conv layer")

  
    print("\n" + "="*55)
    print("t-SNE Visualisation (Fig. 4)")
    print("="*55)
    reps_arrhy, labels_arrhy = extract_representations(arrhy_model, test_loader, DEVICE)

    reps_mi, labels_mi = extract_representations(transfer_model, ptb_test_loader, DEVICE)

    plot_tsne_two_panels(
        reps_arrhy, labels_arrhy,
        reps_mi,labels_mi,
        arrhy_classes=ARRHYTHMIA_classes,
        MI_classes=MI_classes,
        n_samples=3000,
        perplexity=40,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ECG Classification — Evaluation")
    parser.add_argument(
        "--config",
        choices=list(ABLATION_CONFIGS.keys()),
        default="baseline",
        help="Which config to evaluate  (default: baseline)"
    )
    args = parser.parse_args()
    cfg = ABLATION_CONFIGS[args.config]
    print(f"\nEvaluating config: '{args.config}'")
    main(cfg)
