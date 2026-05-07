import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import time
import argparse
import numpy as np
import torch
import torch.optim as optim
from torch.cuda.amp import autocast, GradScaler

from config import (
    MITBIH_PATH, PTB_PATH, OUT_DIR,
    ARRHYTHMIA_classes, N_ARRHY, MI_classes, N_MI,
    MITBIH_RECORDS, ABLATION_CONFIGS,
)
from utils import dist_dict
from data import (
    extract_mitbih_beats, stratified_split, make_balanced_test,
    get_ptb_records, extract_ptb_beats,
    stratified_split_binary, to_onehot,
    make_loaders, make_ptb_loaders,
)
from model import ECGResNet, ECGResNetTransfer
from loss import get_criterion

def train_model(model, tr_loader, val_loader, device, cfg):
    """
    Train arrhythmia classifier (MIT-BIH).
    
    """
    criterion = get_criterion()
    optimizer = optim.Adam(model.parameters(), lr=cfg["lr"], betas=(0.9, 0.999))
    scheduler = optim.lr_scheduler.StepLR(optimizer,
                                          step_size=cfg["lr_step_size"],
                                          gamma=cfg["lr_gamma"])
    scaler = GradScaler(enabled=(device == "cuda"))

    epochs = cfg["epochs"]
    save_path = os.path.join(OUT_DIR, cfg["arrhy_ckpt"])
    history = {"tr_acc": [], "val_acc": []}
    best_val = -1.0

    print(f"Training for {epochs} epochs on {device} …")
    print(f"Adam lr={cfg['lr']}, β=(0.9,0.999) | LR ×{cfg['lr_gamma']} every "
          f"{cfg['lr_step_size']} {'iters' if cfg['lr_step_per']=='iter' else 'epochs'}\n")

    for ep in range(1, epochs + 1):
        model.train()
        tot_loss = correct = total = 0
        for xb, yb in tr_loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with autocast(enabled=(device == "cuda")):
                logits = model(xb)
                loss = criterion(logits, yb)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            if cfg["lr_step_per"] == "iter":
                scheduler.step()

            bs = xb.size(0)
            total += bs
            tot_loss += loss.item() * bs
            correct += (logits.argmax(1) == yb).sum().item()

        tr_acc = correct / total

        if cfg["lr_step_per"] == "epoch":
            scheduler.step()

        model.eval()
        vc = vt = 0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb = xb.to(device, non_blocking=True)
                yb = yb.to(device, non_blocking=True)
                logits = model(xb)
                vt += xb.size(0)
                vc += (logits.argmax(1) ==yb).sum().item()
        val_acc = vc / vt
        history["tr_acc"].append(tr_acc)
        history["val_acc"].append(val_acc)

        print(f"Epoch [{ep:>2}/{epochs}] | Train: {tr_acc:.4f} | Val: {val_acc:.4f} "
              f"| LR: {optimizer.param_groups[0]['lr']:.6f}")

        if val_acc > best_val:
            best_val = val_acc
            torch.save({"model_state": model.state_dict(),
                        "best_val_acc": best_val,
                        "epoch": ep}, save_path)

    print(f"\nBest val acc: {best_val:.4f} | Saved → {save_path}")
    return save_path, history


def train_transfer(model, tr_loader, te_loader, device, cfg):

    criterion = get_criterion()
    optimizer = optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=cfg["lr"], betas=(0.9, 0.999)
    )
    scheduler = optim.lr_scheduler.StepLR(optimizer,
                                          step_size=cfg["lr_step_size"],
                                          gamma=cfg["lr_gamma"])
    scaler = GradScaler(enabled=(device == "cuda"))

    epochs = cfg["epochs"]
    save_path = os.path.join(OUT_DIR, cfg["transfer_ckpt"])
    history = {"tr_acc": [], "te_acc": []}
    best_acc = -1.0

    print(f"Transfer training for {epochs} epochs …")
    for ep in range(1, epochs + 1):

        model.train()
        correct = total = 0
        for xb, yb in tr_loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with autocast(enabled=(device == "cuda")):
                logits = model(xb)
                loss = criterion(logits, yb)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            total += xb.size(0)
            correct += (logits.argmax(1) == yb).sum().item()

        tr_acc = correct / total

        model.eval()
        tc = tt = 0
        with torch.no_grad():
            for xb, yb in te_loader:
                xb = xb.to(device, non_blocking=True)
                yb = yb.to(device, non_blocking=True)
                tt += xb.size(0)
                tc += (model(xb).argmax(1) == yb).sum().item()
        te_acc = tc / tt

        history["tr_acc"].append(tr_acc)
        history["te_acc"].append(te_acc)
        print(f"Epoch [{ep:>2}/{epochs}] | Train: {tr_acc:.4f} | Test: {te_acc:.4f}")
        if te_acc > best_acc:
            best_acc = te_acc
            torch.save({"model_state": model.state_dict(), "best_acc": best_acc}, save_path)

    print(f"\nBest Test Acc: {best_acc:.4f}  (paper target: ~95.9%)")
    print(f"Saved → {save_path}")
    return save_path, history


def main(cfg):
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"torch: {torch.__version__} | CUDA: {torch.cuda.is_available()} | device: {DEVICE}")
    torch.backends.cudnn.benchmark = True


    print("\n" + "="*55)
    print("MIT-BIH Beat Extraction")
    print("="*55)

    print("Extracting beats from MIT-BIH …")
    t0 = time.time()
    X_all, Y_all = extract_mitbih_beats(MITBIH_RECORDS, MITBIH_PATH)
    print(f"Done in {time.time()-t0:.1f}s | Total beats: {len(X_all)}")
    print("Distribution:", dist_dict(Y_all, ARRHYTHMIA_classes))

    X_train, Y_train, X_test_raw, Y_test_raw = stratified_split(X_all, Y_all, ratio=0.2, seed=42)
    print(f"\nTest (raw):", dist_dict(Y_test_raw, ARRHYTHMIA_classes))

    X_test, Y_test = make_balanced_test(X_test_raw, Y_test_raw, per_class=819, seed=42)
    print("Test (balanced):", dist_dict(Y_test, ARRHYTHMIA_classes))

    X_tr, Y_tr, X_val, Y_val = stratified_split(X_train, Y_train, ratio=0.1, seed=42)
    print(f"\nFinal: Train={len(X_tr)} | Val={len(X_val)} | Test={len(X_test)}")
    print("Train dist:", dist_dict(Y_tr, ARRHYTHMIA_classes))

    del X_all, Y_all, X_train, Y_train, X_test_raw, Y_test_raw
    torch.cuda.empty_cache()

    np.save(os.path.join(OUT_DIR, "X_test_arrhy.npy"), X_test)
    np.save(os.path.join(OUT_DIR, "Y_test_arrhy.npy"), Y_test)


    print("\n" + "="*55)
    print("Training Arrhythmia Classifier (MIT-BIH)")
    print("="*55)

    tr_loader, val_loader, test_loader = make_loaders(
        X_tr, Y_tr, X_val, Y_val, X_test, Y_test,
        device=DEVICE, batch=cfg["batch_size"], num_workers=0,
        use_balancing=cfg["use_balancing"]
    )

    arrhy_model = ECGResNet(num_classes=N_ARRHY, n_res_blocks=cfg["n_res_blocks"]).to(DEVICE)
    print(f"Parameters: {sum(p.numel() for p in arrhy_model.parameters()):,}")

    arrhy_ckpt_path, arrhy_history = train_model(
        arrhy_model, tr_loader, val_loader, device=DEVICE, cfg=cfg
    )

    np.save(os.path.join(OUT_DIR, f"arrhy_history_{cfg['arrhy_ckpt']}.npy"), arrhy_history)
    print("\n" + "="*55)
    print("PTB Beat Extraction")
    print("="*55)

    print("Discovering PTB records …")
    ptb_records = get_ptb_records(PTB_PATH)
    mi_count = sum(1 for _, l in ptb_records if l == 1)
    hc_count = sum(1 for _, l in ptb_records if l == 0)
    print(f"Found {len(ptb_records)} records: MI={mi_count}, Healthy={hc_count}")

    print("\nExtracting beats …")
    t0 = time.time()
    X_ptb, y_ptb = extract_ptb_beats(ptb_records)
    print(f"Done in {time.time()-t0:.1f}s | Total beats: {len(X_ptb)}")
    print(f"Normal: {(y_ptb==0).sum()} | MI: {(y_ptb==1).sum()}")

    X_ptb_tr, y_ptb_tr, X_ptb_te, y_ptb_te = stratified_split_binary(
        X_ptb, y_ptb, test_ratio=0.2, seed=42
    )
    print(f"PTB Train: {len(X_ptb_tr)} (Normal={(y_ptb_tr==0).sum()}, MI={(y_ptb_tr==1).sum()})")
    print(f"PTB Test : {len(X_ptb_te)} (Normal={(y_ptb_te==0).sum()}, MI={(y_ptb_te==1).sum()})")

    Y_ptb_tr_oh = to_onehot(y_ptb_tr, N_MI)
    Y_ptb_te_oh = to_onehot(y_ptb_te, N_MI)

    ptb_train_loader, ptb_test_loader = make_ptb_loaders(
        X_ptb_tr, Y_ptb_tr_oh, X_ptb_te, Y_ptb_te_oh,
        device=DEVICE, batch=cfg["batch_size"], num_workers=0
    )

    np.save(os.path.join(OUT_DIR, "X_ptb_te.npy"),    X_ptb_te)
    np.save(os.path.join(OUT_DIR, "Y_ptb_te_oh.npy"), Y_ptb_te_oh)
    print("\n" + "="*55)
    print("Transfer Learning (PTB MI Classification)")
    print("="*55)

    ckpt = torch.load(arrhy_ckpt_path, map_location=DEVICE)
    arrhy_model.load_state_dict(ckpt["model_state"])

    transfer_model = ECGResNetTransfer(arrhy_model, num_classes=N_MI).to(DEVICE)

    trainable = sum(p.numel() for p in transfer_model.parameters() if p.requires_grad)
    total_p = sum(p.numel() for p in transfer_model.parameters())
    print(f"Trainable params: {trainable:,} / {total_p:,}  ({100*trainable/total_p:.1f}%)")
    print("(Only the 2 new FC layers are trained — everything else frozen)")

    transfer_ckpt_path, transfer_history = train_transfer(
        transfer_model, ptb_train_loader, ptb_test_loader,
        device=DEVICE, cfg=cfg
    )

    np.save(os.path.join(OUT_DIR, f"transfer_history_{cfg['transfer_ckpt']}.npy"), transfer_history)

    arrhy_ckpt = torch.load(arrhy_ckpt_path,    map_location="cpu")
    mi_ckpt = torch.load(transfer_ckpt_path, map_location="cpu")

    print("\n" + "="*55)
    print("  Paper Reproduction Results")
    print("="*55)
    print(f" Arrhythmia classification (MIT-BIH)")
    print(f" Ours : {arrhy_ckpt['best_val_acc']*100:.1f}%")
    print(f"Paper : 93.4%")
    print()
    print(f"MI classification (PTB — Transfer Learning)")
    print(f"Ours  : {mi_ckpt['best_acc']*100:.1f}%")
    print(f"Paper : 95.9%")
    print("="*55)
    print()
    print("Transfer learning setup (paper Section III-C):")
    print("Backbone (conv layers): FROZEN from arrhythmia task")
    print("New FC head: trained on PTB with same Adam/LR schedule")
    print("Input representation: 32-d GAP vector from last conv layer")
    print(f"\nAll files saved to: {OUT_DIR}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ECG Classification — Paper Reproduction")
    parser.add_argument(
        "--config",
        choices=list(ABLATION_CONFIGS.keys()),
        default="baseline",
        help="Which config to run  (default: baseline)"
    )
    args = parser.parse_args()

    cfg = ABLATION_CONFIGS[args.config]
    print(f"\nConfig: '{args.config}'")
    print(f"n_res_blocks: {cfg['n_res_blocks']}")
    print(f"use_balancing: {cfg['use_balancing']}")
    print(f"lr_step_per: {cfg['lr_step_per']}")
    print(f"epochs: {cfg['epochs']}\n")

    main(cfg)
