import numpy as np
import torch
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report
from openTSNE import TSNE

@torch.no_grad()
def get_predictions(model, loader, device):
    model.eval()
    y_true, y_pred = [], []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        pred = model(x).argmax(1).cpu().numpy()
        y_true.extend(y.numpy())
        y_pred.extend(pred)
    return np.array(y_true), np.array(y_pred)


def plot_confusion_matrix(y_true, y_pred, class_names, title="Confusion Matrix"):
    
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_norm = cm.astype(np.float32) / np.maximum(row_sums, 1)
    yticks = [f"{c}\n({row_sums[i,0]:.0f})" for i, c in enumerate(class_names)]

    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_xticks(range(len(class_names))); ax.set_xticklabels(class_names)
    ax.set_yticks(range(len(class_names))); ax.set_yticklabels(yticks)
    ax.set_xlabel("Predicted Label"); ax.set_ylabel("True Label")
    ax.set_title(title)

    for i in range(len(class_names)):
        for j in range(len(class_names)):
            v = cm_norm[i, j]
            clr = "white" if v > 0.5 else "black"
            ax.text(j,i, f"{v:.2f}", ha="center", va="center", color=clr, fontsize=11)

    plt.tight_layout(); plt.show()
    print(classification_report(y_true, y_pred, target_names=class_names, digits=4))


def plot_training_history(history, title="Training History"):
    plt.figure(figsize=(8, 4))
    plt.plot(history["tr_acc"], label="Train Acc")
    plt.plot(history["val_acc"], label="Val Acc")
    plt.xlabel("Epoch"); plt.ylabel("Accuracy")
    plt.title(title); plt.legend(); plt.grid(True)
    plt.tight_layout(); plt.show()
    
@torch.no_grad()
def extract_representations(model, loader, device):
    model.eval()
    reps, labels = [], []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        if hasattr(model,'conv_representation'):
            rep = model.conv_representation(x)
        else:
            feat = model.first(x)
            feat = model.blocks(feat)
            rep = model.gap(feat).squeeze(-1)
        reps.append(rep.cpu().numpy())
        labels.append(y.numpy())

    return (np.concatenate(reps, axis=0).astype(np.float64),
            np.concatenate(labels, axis=0))

def plot_tsne_openTSNE(reps, labels, class_names,
                       title="t-SNE of Learned Representation",
                       n_samples=3000, perplexity=40, random_state=42):
    
    n_classes = len(class_names)
    
    if len(reps) > n_samples:
        rng = np.random.RandomState(random_state)
        idx_all = []
        per_cls = n_samples // n_classes
        for c in range(n_classes):
            idx_c = np.where(labels == c)[0]
            chosen = rng.choice(idx_c, size=min(per_cls, len(idx_c)), replace=False)
            idx_all.extend(chosen.tolist())
        rng.shuffle(idx_all)
        reps = reps[idx_all]
        labels = labels[idx_all]
        print(f"Subsampled to {len(reps)} points ({per_cls}/class)")
    reps = reps.astype(np.float32)

    print(f"Running t-SNE on {len(reps)} points (dim={reps.shape[1]}) …")
    tsne = TSNE(n_components=2, perplexity=perplexity,
                  metric="euclidean", n_jobs=1,
                  random_state=random_state, verbose=True)
    
    coords = tsne.fit(reps)
    print("t-SNE done.")

    colors = plt.cm.tab10(np.linspace(0, 0.9, n_classes))
    fig, ax = plt.subplots(figsize=(7, 6))
    for c, (cname, color) in enumerate(zip(class_names, colors)):
        mask = labels == c
        ax.scatter(coords[mask, 0], coords[mask, 1],
                   label=cname, color=color, s=8, alpha=0.7, linewidths=0)
    ax.set_title(title, fontsize=13)
    ax.set_xlabel("t-SNE dim 1"); ax.set_ylabel("t-SNE dim 2")
    ax.legend(markerscale=3, fontsize=10, loc="best")
    ax.grid(True, alpha=0.2)
    plt.tight_layout(); plt.show()

def plot_tsne_two_panels(reps_arrhy, labels_arrhy, reps_mi, labels_mi,
                         arrhy_classes, MI_classes,
                         n_samples=3000, perplexity=40, random_state=42):

    from openTSNE import TSNE

    def subsample(reps, labels, n_samples, n_classes):
        if len(reps) > n_samples:
            rng = np.random.RandomState(random_state)
            idx_all = []
            per_cls = n_samples // n_classes
            for c in range(n_classes):
                idx_c = np.where(labels == c)[0]
                chosen = rng.choice(idx_c, size=min(per_cls, len(idx_c)), replace=False)
                idx_all.extend(chosen.tolist())
            rng.shuffle(idx_all)
            return reps[idx_all], labels[idx_all]
        return reps, labels

    reps_arrhy_s, labels_arrhy_s = subsample(reps_arrhy, labels_arrhy, n_samples, len(arrhy_classes))
    reps_mi_s, labels_mi_s = subsample(reps_mi, labels_mi,n_samples, len(MI_classes))

    # Run openTSNE
    print("Running t-SNE for MIT-BIH …")
    tsne_arrhy = TSNE(n_components=2, perplexity=perplexity,
                        random_state=random_state, n_jobs=-1)
    coords_arrhy = tsne_arrhy.fit(reps_arrhy_s.astype(np.float32))

    print("Running t-SNE for PTB MI …")
    tsne_mi = TSNE(n_components=2, perplexity=perplexity,
                     random_state=random_state, n_jobs=-1)
    coords_mi = tsne_mi.fit(reps_mi_s.astype(np.float32))
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    colors_a = plt.cm.tab10(np.linspace(0, 0.9, len(arrhy_classes)))
    for c, (cname, color) in enumerate(zip(arrhy_classes, colors_a)):
        mask = labels_arrhy_s == c
        axes[0].scatter(coords_arrhy[mask, 0], coords_arrhy[mask, 1],
                        label=cname, color=color, s=8, alpha=0.7, linewidths=0)
    axes[0].set_title("(a) MIT-BIH Arrhythmia", fontsize=13)
    axes[0].set_xlabel("t-SNE dim 1"); axes[0].set_ylabel("t-SNE dim 2")
    axes[0].legend(markerscale=3, fontsize=10); axes[0].grid(True, alpha=0.2)
    colors_b = ['#2196F3', '#FF5722']
    for c, (cname, color) in enumerate(zip(MI_classes, colors_b)):
        mask = labels_mi_s == c
        axes[1].scatter(coords_mi[mask, 0], coords_mi[mask, 1],
                        label=cname, color=color, s=8, alpha=0.7, linewidths=0)
    axes[1].set_title("(b) PTB MI via Transfer", fontsize=13)
    axes[1].set_xlabel("t-SNE dim 1"); axes[1].set_ylabel("t-SNE dim 2")
    axes[1].legend(markerscale=3, fontsize=10); axes[1].grid(True, alpha=0.2)

    plt.tight_layout(); plt.show()
