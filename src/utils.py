"""Funciones auxiliares compartidas por los notebooks del proyecto."""

import copy
import os
import random
import time

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
from sklearn.metrics import confusion_matrix


def set_seed(seed: int = 42) -> None:
    """Fija las semillas de random, numpy y torch para reproducibilidad."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def get_device() -> torch.device:
    """Devuelve CUDA (Colab), MPS (Apple Silicon) o CPU, en ese orden."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def run_epoch(model, loader, loss_fn, device, optimizer=None, task="classification"):
    """Ejecuta una época. Si recibe optimizer entrena, si no solo evalúa.

    Devuelve (loss promedio, accuracy). En regresión la accuracy es None.
    """
    training = optimizer is not None
    model.train(training)
    total_loss, correct, n = 0.0, 0, 0

    with torch.set_grad_enabled(training):
        for X, y in loader:
            X, y = X.to(device), y.to(device)
            out = model(X)
            loss = loss_fn(out, y)

            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * X.size(0)
            n += X.size(0)
            if task == "classification":
                correct += (out.argmax(dim=1) == y).sum().item()

    acc = correct / n if task == "classification" else None
    return total_loss / n, acc


def fit(model, train_loader, val_loader, loss_fn, optimizer, device, epochs=30,
        task="classification", scheduler=None, patience=7, checkpoint_path=None,
        log_every=5):
    """Entrena el modelo con early stopping sobre la loss de validación.

    Guarda el mejor estado en checkpoint_path (si se indica) y lo deja cargado
    en el modelo al terminar. Imprime el progreso cada log_every épocas.
    Devuelve un diccionario con el historial.
    """
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best_loss, best_state, wait = float("inf"), None, 0

    for epoch in range(1, epochs + 1):
        start = time.time()
        tr_loss, tr_acc = run_epoch(model, train_loader, loss_fn, device, optimizer, task)
        va_loss, va_acc = run_epoch(model, val_loader, loss_fn, device, None, task)

        if scheduler is not None:
            if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                scheduler.step(va_loss)
            else:
                scheduler.step()

        history["train_loss"].append(tr_loss)
        history["val_loss"].append(va_loss)
        history["train_acc"].append(tr_acc)
        history["val_acc"].append(va_acc)

        msg = f"Época {epoch:3d} | train loss {tr_loss:.4f} | val loss {va_loss:.4f}"
        if task == "classification":
            msg += f" | train acc {tr_acc:.4f} | val acc {va_acc:.4f}"
        improved = va_loss < best_loss
        stopping = not improved and wait + 1 >= patience
        if epoch == 1 or epoch % log_every == 0 or epoch == epochs or stopping:
            print(f"{msg} | {time.time() - start:.1f}s")

        if improved:
            best_loss, wait = va_loss, 0
            best_state = copy.deepcopy(model.state_dict())
            if checkpoint_path:
                torch.save(best_state, checkpoint_path)
        else:
            wait += 1
            if wait >= patience:
                print(f"Early stopping en la época {epoch}. Mejor val loss: {best_loss:.4f}")
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return history


@torch.no_grad()
def predict(model, loader, device, task="classification"):
    """Devuelve (y_true, y_pred) como arreglos de numpy."""
    model.eval()
    y_true, y_pred = [], []
    for X, y in loader:
        out = model(X.to(device)).cpu()
        y_pred.append(out.argmax(dim=1) if task == "classification" else out)
        y_true.append(y)
    return torch.cat(y_true).numpy(), torch.cat(y_pred).numpy()


def plot_history(history, title="", save_path=None):
    """Grafica loss (y accuracy si existe) de entrenamiento y validación."""
    has_acc = history["train_acc"][0] is not None
    n_plots = 2 if has_acc else 1
    fig, axes = plt.subplots(1, n_plots, figsize=(6 * n_plots, 4))
    axes = np.atleast_1d(axes)

    axes[0].plot(history["train_loss"], label="Entrenamiento")
    axes[0].plot(history["val_loss"], label="Validación")
    axes[0].set(xlabel="Época", ylabel="Loss", title=f"Loss {title}".strip())

    if has_acc:
        axes[1].plot(history["train_acc"], label="Entrenamiento")
        axes[1].plot(history["val_acc"], label="Validación")
        axes[1].set(xlabel="Época", ylabel="Accuracy", title=f"Accuracy {title}".strip())

    for ax in axes:
        ax.legend()
        ax.grid(True, alpha=0.3)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()


def plot_confusion_matrix(y_true, y_pred, class_names, normalize=False,
                          title="Matriz de confusión", save_path=None):
    """Matriz de confusión con seaborn. normalize=True muestra proporciones por fila."""
    cm = confusion_matrix(y_true, y_pred)
    fmt = "d"
    if normalize:
        cm = cm.astype(float) / cm.sum(axis=1, keepdims=True)
        fmt = ".2f"

    size = max(6, len(class_names) * 0.8)
    plt.figure(figsize=(size, size * 0.8))
    sns.heatmap(cm, annot=True, fmt=fmt, cmap="Blues",
                xticklabels=class_names, yticklabels=class_names)
    plt.title(title)
    plt.ylabel("Clase real")
    plt.xlabel("Clase predicha")
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()


def count_parameters(model) -> int:
    """Número de parámetros entrenables."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
