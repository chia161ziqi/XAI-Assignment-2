# %% 1. Imports
import torch
import torch.nn as nn
import torchvision
import torchvision.models as models
import torchvision.transforms as transforms
import numpy as np
import matplotlib.pyplot as plt
import torch.optim as optim
import copy
import pandas as pd
import argparse
import json
import os
import platform
import random
from pathlib import Path


# %% 2. Configuration and constants
SEED = 2021
batch_size = 32
epochs = 30
learning_rate = 0.00001
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
EARLY_STOPPING_PATIENCE = 5
MIN_DELTA = 0.0001
REGION_GRID = 15
REGIONS_PER_STEP = 15
CONSERVATION_EPSILON = 1e-8
EXPECTED_COUNTS = (2045, 511, 314)
OUTPUT_ROOT = Path(__file__).resolve().parent / "results/lrp"
CHECKPOINT_PATH = OUTPUT_ROOT / "checkpoints/best_vgg16.pth"


# %% 3. Random seed and device setup

def set_seed(seed=SEED):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)


def get_device():
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Selected device: {device} | CPU: {platform.processor() or 'unknown'}")
    print(f"Python: {platform.python_version()} | PyTorch: {torch.__version__} | torchvision: {torchvision.__version__}")
    if device.type == "cuda":
        info = torch.cuda.get_device_properties(device)
        print(f"GPU: {info.name} | Memory: {info.total_memory / 2**30:.1f} GiB | CUDA: {torch.version.cuda}")
    print(f"Seed: {SEED}; deterministic algorithms requested; unsupported operations warn.")
    print("Identical results across hardware and library versions are not guaranteed.")
    return device


# %% 4. Dataset loading and verification

def load_datasets():
    TRAIN_ROOT = "data/brain_mri_clean/Training"
    VAL_ROOT = "data/brain_mri_clean/Validation"
    TEST_ROOT = "data/brain_mri_clean/Testing"
    train_dataset = torchvision.datasets.ImageFolder(root=TRAIN_ROOT)
    val_dataset = torchvision.datasets.ImageFolder(root=VAL_ROOT)
    test_dataset = torchvision.datasets.ImageFolder(root=TEST_ROOT)

    for split, root, dataset in (
        ("Training", TRAIN_ROOT, train_dataset),
        ("Validation", VAL_ROOT, val_dataset),
        ("Testing", TEST_ROOT, test_dataset),
    ):
        print(f"{split} location: {root}")
        print(f"{split} images: {len(dataset)}")
        print(f"{split} class_to_idx: {dataset.class_to_idx}")

    if not (train_dataset.class_to_idx == val_dataset.class_to_idx == test_dataset.class_to_idx):
        raise ValueError("Training, Validation and Testing class mappings do not agree.")
    print("Class mappings agree: True")
    return train_dataset, val_dataset, test_dataset


def create_loaders(train_dataset, val_dataset, test_dataset):
    generator = torch.Generator().manual_seed(SEED)
    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, generator=generator, num_workers=0)
    val_loader = torch.utils.data.DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader = torch.utils.data.DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    return train_loader, val_loader, test_loader


def verify_datasets(train_dataset, val_dataset, test_dataset):
    class_names = ("glioma_tumor", "meningioma_tumor", "no_tumor", "pituitary_tumor")
    expected_mapping = {name: index for index, name in enumerate(class_names)}
    file_sets = []
    for split, dataset, expected in zip(("Training", "Validation", "Testing"),
                                       (train_dataset, val_dataset, test_dataset), EXPECTED_COUNTS):
        if len(dataset) != expected:
            raise ValueError(f"Expected {expected} {split} images, found {len(dataset)}.")
        if dataset.class_to_idx != expected_mapping or set(dataset.targets) != set(range(4)):
            raise ValueError(f"Unexpected or empty classes in {split}.")
        file_sets.append({Path(path).resolve() for path, _ in dataset.samples})
    if any(file_sets[i] & file_sets[j] for i in range(3) for j in range(i + 1, 3)):
        raise ValueError("The same file path appears in multiple splits.")
    print("Expected image counts verified; split file paths are disjoint.")
    print("Pixel-duplicate checks are performed separately in 00_data_cleaning.py.")


# %% 5. Preprocessing and training-only augmentation

def configure_preprocessing(train_dataset, val_dataset, test_dataset):
    train_dataset.transform = transforms.Compose([
        transforms.Resize((255, 255)),
        transforms.RandomRotation(10),
        transforms.RandomAffine(degrees=0, translate=(0.05, 0.05)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)
    ])
    evaluation_transform = transforms.Compose([
        transforms.Resize((255, 255)), transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)
    ])
    val_dataset.transform = evaluation_transform
    test_dataset.transform = evaluation_transform


def inverse_normalize(image):
    mean = image.new_tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = image.new_tensor(IMAGENET_STD).view(3, 1, 1)
    return (image * std + mean).clamp(0, 1)


# %% 6. Class weight calculation

def calculate_class_weights(train_dataset, device):
    counts = torch.bincount(torch.as_tensor(train_dataset.targets), minlength=len(train_dataset.classes))
    if torch.any(counts == 0):
        raise ValueError("Cannot calculate balanced weights for an empty training class.")
    weights = len(train_dataset) / (len(counts) * counts.float())
    print("\nTraining-only class distribution and balanced loss weights:")
    print(pd.DataFrame({"Class": train_dataset.classes, "Training images": counts.tolist(),
                        "Weight": weights.tolist()}).to_string(index=False))
    return weights.to(device)


# %% 7. Model definition and initialisation

class CNNModel(nn.Module):
    def __init__(self, weights=models.VGG16_Weights.IMAGENET1K_V1):
        super(CNNModel, self).__init__()
        self.vgg16 = models.vgg16(weights=weights)

        # Replace output layer according to our problem
        in_feats = self.vgg16.classifier[6].in_features
        self.vgg16.classifier[6] = nn.Linear(in_feats, 4)
        # Same ReLU values, without overwriting activations needed by XAI.
        for layer in self.vgg16.modules():
            if isinstance(layer, nn.ReLU):
                layer.inplace = False

    def forward(self, x):
        x = self.vgg16(x)
        return x


# %% 8. Training and validation functions

def train_one_epoch(model, train_loader, cross_entropy_loss, optimizer, device):
    model.train()
    total_loss, total_weight, correct, count = 0.0, 0.0, 0, 0
    # Reuse the starter's training and parameter-update sequence.
    for i, batch in enumerate(train_loader, 0):
        inputs, labels = batch
        inputs = inputs.to(device)
        labels = labels.to(device)
        optimizer.zero_grad(set_to_none=True)
        outputs = model(inputs)
        # CrossEntropyLoss accepts integer class indices, not one-hot labels.
        loss = cross_entropy_loss(outputs, labels)
        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite training loss.")
        loss.backward()
        optimizer.step()
        # Weighted CE divides by the sum of target weights, not the batch size.
        denominator = (cross_entropy_loss.weight[labels].sum().item()
                       if cross_entropy_loss.weight is not None else labels.size(0))
        total_loss += loss.item() * denominator
        total_weight += denominator
        correct += (outputs.argmax(dim=1) == labels).sum().item()
        count += labels.size(0)
    if count == 0 or count != len(train_loader.dataset):
        raise RuntimeError("Training did not cover the complete training dataset.")
    return total_loss / total_weight, correct / count


def validate_model(model, val_loader, cross_entropy_loss, device):
    if cross_entropy_loss.weight is not None:
        raise ValueError("Validation must use unweighted CrossEntropyLoss.")
    model.eval()
    total_loss, correct, count = 0.0, 0, 0
    with torch.no_grad():
        for inputs, labels in val_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            loss = cross_entropy_loss(outputs, labels)
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite validation loss.")
            total_loss += loss.item() * labels.size(0)
            correct += (outputs.argmax(dim=1) == labels).sum().item()
            count += labels.size(0)
    if count == 0 or count != len(val_loader.dataset):
        raise RuntimeError("Validation did not cover the complete validation dataset.")
    return total_loss / count, correct / count


# %% 9. Early stopping and learning-rate scheduler

class EarlyStopping:
    def __init__(self, patience=EARLY_STOPPING_PATIENCE, min_delta=MIN_DELTA):
        self.patience = patience
        self.min_delta = min_delta
        self.best_significant_loss = float("inf")
        self.bad_epochs = 0

    def step(self, validation_loss):
        if not np.isfinite(validation_loss):
            raise ValueError("Early stopping received non-finite validation loss.")
        if validation_loss < self.best_significant_loss - self.min_delta:
            self.best_significant_loss = validation_loss
            self.bad_epochs = 0
        else:
            self.bad_epochs += 1
        return self.bad_epochs >= self.patience


def create_scheduler(optimizer):
    return optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=2, min_lr=1e-7)


# %% 10. Checkpoint saving and loading

def atomic_save_checkpoint(checkpoint, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    try:
        torch.save(checkpoint, temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def save_checkpoint(model, path, epoch, results, class_to_idx, history, training_state=None):
    checkpoint = {"model_state_dict": model.state_dict(), "epoch": epoch,
                "checkpoint_type": "best",
                "validation_loss": results["validation_loss"],
                "validation_accuracy": results["validation_accuracy"],
                "training_loss": results["training_loss"], "training_accuracy": results["training_accuracy"],
                "class_to_idx": class_to_idx, "history": list(history),
                "configuration": {"seed": SEED, "batch_size": batch_size, "epochs": epochs,
                                  "learning_rate": learning_rate, "input_size": [255, 255], "channels": 3,
                                  "pretrained_weights": "VGG16_IMAGENET1K_V1",
                                  "normalization_mean": IMAGENET_MEAN, "normalization_std": IMAGENET_STD,
                                  "rotation_degrees": 10, "translation_fraction": 0.05,
                                  "training_loss": "balanced weighted cross entropy",
                                  "evaluation_loss": "unweighted cross entropy",
                                  "early_stopping_patience": EARLY_STOPPING_PATIENCE, "min_delta": MIN_DELTA,
                                  "scheduler": {"mode": "min", "factor": 0.5, "patience": 2, "min_lr": 1e-7}}}
    if training_state is not None:
        checkpoint.update(training_state)
    atomic_save_checkpoint(checkpoint, path)


def load_checkpoint(model, path, device, class_to_idx, checkpoint_type="best"):
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    if checkpoint.get("checkpoint_type", "best") != checkpoint_type:
        raise ValueError(f"Expected a {checkpoint_type} checkpoint: {path}")
    if checkpoint["class_to_idx"] != class_to_idx:
        raise ValueError("Checkpoint and dataset class mappings disagree.")
    configuration = checkpoint.get("configuration", {})
    if (configuration.get("normalization_mean") != IMAGENET_MEAN
            or configuration.get("normalization_std") != IMAGENET_STD):
        raise ValueError("Checkpoint preprocessing is incompatible with ImageNet normalisation. Train a new checkpoint.")
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device).eval()
    label = "Best epoch" if checkpoint_type == "best" else "Last completed epoch"
    print(f"\nLoaded checkpoint: {path}\n{label}: {checkpoint['epoch']} | "
          f"Validation Loss: {checkpoint['validation_loss']:.6f} | "
          f"Validation Accuracy: {checkpoint['validation_accuracy']:.2%}")
    return checkpoint


def save_last_checkpoint(model, path, epoch, results, class_to_idx, history,
                         optimizer, scheduler, early_stopping, train_loader,
                         best_val_loss, best_epoch, training_complete):
    numpy_state = np.random.get_state()
    training_state = {
        "checkpoint_type": "last", "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "early_stopping_state_dict": vars(early_stopping).copy(),
        "best_validation_loss": best_val_loss, "best_epoch": best_epoch,
        "training_complete": training_complete,
        "rng_state": {"python": random.getstate(), "torch": torch.get_rng_state(),
                      "numpy": {"name": numpy_state[0], "keys": numpy_state[1].tolist(),
                                "position": numpy_state[2], "has_gauss": numpy_state[3],
                                "cached_gaussian": numpy_state[4]},
                      "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []},
        "loader_generator_state": train_loader.generator.get_state()
    }
    save_checkpoint(model, path, epoch, results, class_to_idx, history, training_state)


def load_last_checkpoint(model, path, device, class_to_idx, optimizer, scheduler,
                         early_stopping, train_loader):
    checkpoint = load_checkpoint(model, path, device, class_to_idx, checkpoint_type="last")
    required = ("optimizer_state_dict", "scheduler_state_dict", "early_stopping_state_dict",
                "rng_state", "loader_generator_state", "best_validation_loss", "best_epoch", "history")
    if any(key not in checkpoint for key in required):
        raise ValueError("Last checkpoint is missing state required to resume training.")
    if [row["epoch"] for row in checkpoint["history"]] != list(range(1, checkpoint["epoch"] + 1)):
        raise ValueError("Checkpoint history is inconsistent with its completed epoch.")
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
    for name in ("patience", "min_delta", "best_significant_loss", "bad_epochs"):
        setattr(early_stopping, name, checkpoint["early_stopping_state_dict"][name])
    state = checkpoint["rng_state"]
    random.setstate(state["python"])
    numpy_state = state["numpy"]
    np.random.set_state((numpy_state["name"], np.asarray(numpy_state["keys"], dtype=np.uint32),
                         numpy_state["position"], numpy_state["has_gauss"], numpy_state["cached_gaussian"]))
    torch.set_rng_state(state["torch"].cpu())
    train_loader.generator.set_state(checkpoint["loader_generator_state"].cpu())
    if torch.cuda.is_available() and state["cuda"]:
        if len(state["cuda"]) == torch.cuda.device_count():
            torch.cuda.set_rng_state_all([value.cpu() for value in state["cuda"]])
        else:
            print("CUDA device count changed; saved CUDA random states could not be restored.")
    print(f"Resuming after epoch {checkpoint['epoch']} with optimizer, scheduler, early stopping and random states restored.")
    return checkpoint


def restore_best_checkpoint(model, path, resumed, class_to_idx):
    # The last checkpoint is written first. Repair best if an interruption occurred
    # between writing a newly best last checkpoint and updating best_vgg16.pth.
    if Path(path).is_file():
        best = torch.load(path, map_location="cpu", weights_only=True)
        matches = (best.get("checkpoint_type", "best") == "best"
                   and best.get("epoch") == resumed["best_epoch"]
                   and best.get("validation_loss") == resumed["best_validation_loss"]
                   and best.get("class_to_idx") == class_to_idx)
        del best
        if matches:
            return
    if resumed["best_epoch"] != resumed["epoch"]:
        raise ValueError("The best checkpoint does not match the resumed run and cannot be recovered from its last epoch.")
    save_checkpoint(model, path, resumed["epoch"], resumed["history"][-1], class_to_idx, resumed["history"])
    print("Recovered best checkpoint from the latest completed epoch:", path)


# %% 11. Training history and visualisation

def display_figure(fig, path, show=True):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)


def save_training_history(history, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(history)
    path = output_dir / "training_history.csv"
    temporary = path.with_name(path.name + ".tmp")
    try:
        table.to_csv(temporary, index=False)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    return table


def plot_training_history(history, output_dir, show=True):
    table = save_training_history(history, output_dir)
    output_dir = Path(output_dir)
    fig, axes = plt.subplots(1, 3, figsize=(17, 5))
    for split in ("training", "validation"):
        axes[0].plot(table.epoch, table[f"{split}_loss"], marker="o", label=split.capitalize())
        axes[1].plot(table.epoch, table[f"{split}_accuracy"], marker="o", label=split.capitalize())
    axes[0].set(title="Loss (training weighted; validation unweighted)", xlabel="Epoch", ylabel="Cross-entropy loss")
    axes[1].set(title="Training and validation accuracy", xlabel="Epoch", ylabel="Accuracy", ylim=(0, 1))
    axes[2].plot(table.epoch, table.learning_rate, marker="o", label="Learning rate used")
    axes[2].set(title="Learning-rate history", xlabel="Epoch", ylabel="Learning rate", yscale="log")
    for ax in axes:
        ax.legend()
        ax.grid(alpha=0.3)
    display_figure(fig, output_dir / "training_curves.png", show=show)


# %% 12. Complete test evaluation

def classification_metrics(confusion_matrix, class_names):
    support = confusion_matrix.sum(axis=1)
    predicted = confusion_matrix.sum(axis=0)
    correct = confusion_matrix.diagonal()
    precision = np.divide(correct, predicted, out=np.zeros(len(class_names)), where=predicted != 0)
    recall = np.divide(correct, support, out=np.zeros(len(class_names)), where=support != 0)
    f1 = np.divide(2 * precision * recall, precision + recall,
                   out=np.zeros(len(class_names)), where=precision + recall != 0)
    if confusion_matrix.sum() == 0:
        raise ValueError("No predictions to evaluate.")
    metrics = {"Accuracy": float(correct.sum() / confusion_matrix.sum()),
               "Balanced Accuracy": float(recall[support > 0].mean()),
               "Macro Precision": float(precision.mean()), "Macro Recall": float(recall.mean()),
               "Macro F1-score": float(f1.mean())}
    report = pd.DataFrame({"Precision": precision, "Recall": recall, "F1-score": f1,
                           "Support": support}, index=class_names)
    return metrics, report


def plot_confusion_matrix(confusion_matrix, class_names, path):
    fig, ax = plt.subplots(figsize=(9, 7))
    fig.colorbar(ax.imshow(confusion_matrix, cmap="Blues"), ax=ax)
    ax.set(xticks=range(4), yticks=range(4), xticklabels=class_names, yticklabels=class_names,
           xlabel="Predicted class", ylabel="Actual class", title="Confusion matrix: complete test set (n=314)")
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    for row in range(4):
        for column in range(4):
            ax.text(column, row, str(confusion_matrix[row, column]), ha="center", va="center",
                    color="white" if confusion_matrix[row, column] > confusion_matrix.max() / 2 else "black")
    display_figure(fig, path)


def evaluate_model(model, test_loader, device, output_dir):
    if (len(test_loader.dataset) != EXPECTED_COUNTS[2]
            or not isinstance(test_loader.sampler, torch.utils.data.SequentialSampler)
            or test_loader.drop_last):
        raise ValueError("Testing requires all 314 images, sequential sampling and no dropped batch.")
    model.eval()
    all_labels, all_outputs = [], []
    total_loss = 0.0
    evaluation_loss = nn.CrossEntropyLoss(reduction="sum")
    with torch.no_grad():
        for inputs, labels in test_loader:
            scores = model(inputs.to(device))
            total_loss += evaluation_loss(scores, labels.to(device)).item()
            outputs = scores.argmax(dim=1)
            all_labels.extend(labels.cpu().tolist())
            all_outputs.extend(outputs.cpu().tolist())
    if len(all_labels) != EXPECTED_COUNTS[2]:
        raise RuntimeError(f"Expected 314 test predictions, got {len(all_labels)}.")
    comparison = pd.DataFrame({"labels": all_labels, "outputs": all_outputs})
    confusion_matrix = np.zeros((4, 4), dtype=np.int64)
    np.add.at(confusion_matrix, (all_labels, all_outputs), 1)
    class_names = test_loader.dataset.classes
    metrics, report = classification_metrics(confusion_matrix, class_names)
    metrics["Test Loss (unweighted CE)"] = total_loss / len(all_labels)
    print("\nComplete test evaluation: 314 images")
    for name, value in metrics.items():
        print(f"{name}: {value:.4f}")
    print("\nClassification report (undefined scores use 0):\n", report.round(4).to_string())
    print("\nConfusion matrix (rows: actual; columns: predicted):\n",
          pd.DataFrame(confusion_matrix, index=class_names, columns=class_names).to_string())
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "test_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    comparison.to_csv(output_dir / "test_predictions.csv", index=False)
    report.to_csv(output_dir / "classification_report.csv")
    pd.DataFrame(confusion_matrix, index=class_names, columns=class_names).to_csv(output_dir / "confusion_matrix.csv")
    plot_confusion_matrix(confusion_matrix, class_names, output_dir / "confusion_matrix.png")
    return metrics, report, confusion_matrix, all_outputs


# %% 13. Layerwise relevance propagation for VGG16
# For other CNN architectures this code might become more complex
# Source: https://git.tu-berlin.de/gmontavon/lrp-tutorial
# http://iphome.hhi.de/samek/pdf/MonXAI19.pdf

def new_layer(layer, g):
    layer = copy.deepcopy(layer)
    for name in ("weight", "bias"):
        parameter = getattr(layer, name, None)
        if parameter is not None:
            setattr(layer, name, nn.Parameter(g(parameter.detach()), requires_grad=False))
    return layer


def dense_to_conv(layers):
    newlayers = []
    for i, layer in enumerate(layers):
        if isinstance(layer, nn.Linear):
            if i == 0:
                m, n = layer.in_features // 49, layer.out_features
                newlayer = nn.Conv2d(m, n, 7, device=layer.weight.device, dtype=layer.weight.dtype)
                newlayer.weight = nn.Parameter(layer.weight.detach().reshape(n, m, 7, 7), requires_grad=False)
            else:
                m, n = layer.in_features, layer.out_features
                newlayer = nn.Conv2d(m, n, 1, device=layer.weight.device, dtype=layer.weight.dtype)
                newlayer.weight = nn.Parameter(layer.weight.detach().reshape(n, m, 1, 1), requires_grad=False)
            newlayer.bias = nn.Parameter(layer.bias.detach(), requires_grad=False) if layer.bias is not None else None
            newlayers += [newlayer]
        else:
            newlayers += [layer]
    return newlayers


def get_linear_layer_indices(model):
    offset = len(model.vgg16._modules['features']) + 1
    indices = []
    for i, layer in enumerate(model.vgg16._modules['classifier']):
        if isinstance(layer, nn.Linear):
            indices.append(i)
    indices = [offset + val for val in indices]
    return indices


def propagate_input_relevance(layer, activation, relevance):
    # Bounded zB rule in normalised coordinates: raw RGB bounds remain [0, 1].
    activation = activation.detach().requires_grad_(True)
    mean = activation.new_tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
    std = activation.new_tensor(IMAGENET_STD).view(1, 3, 1, 1)
    lower = ((0 - mean) / std).expand_as(activation).detach().requires_grad_(True)
    upper = ((1 - mean) / std).expand_as(activation).detach().requires_grad_(True)
    original = new_layer(layer, lambda p: p)
    positive = new_layer(layer, lambda p: p.clamp(min=0))
    negative = new_layer(layer, lambda p: p.clamp(max=0))
    # Biases are excluded from the input-bound redistribution.
    for current in (original, positive, negative):
        if current.bias is not None:
            current.bias = None
    z = original(activation) - positive(lower) - negative(upper)
    denominator = z + torch.where(z >= 0, 1e-9, -1e-9)
    gradients = torch.autograd.grad(z, (activation, lower, upper),
                                    grad_outputs=(relevance / denominator).detach())
    return sum(value * gradient for value, gradient in zip((activation, lower, upper), gradients)).detach()


@torch.enable_grad()
def apply_lrp_on_vgg16(model, image, target_class=None, return_initial=False):
    model.eval()
    image = torch.unsqueeze(image.detach().to(next(model.parameters()).device), 0)
    if image.ndim != 4 or image.size(0) != 1:
        raise ValueError("LRP expects one CHW image.")
    # >>> Step 1: Extract layers
    layers = (list(model.vgg16._modules['features'])
              + [model.vgg16._modules['avgpool']]
              + dense_to_conv(list(model.vgg16._modules['classifier'])))
    linear_layer_indices = get_linear_layer_indices(model)
    # >>> Step 2: Propagate image through layers and store activations
    n_layers = len(layers)
    activations = [image] + [None] * n_layers
    with torch.no_grad():
        for layer in range(n_layers):
            # Converted classifier stays NCHW; no flatten/reshape round-trip is required.
            if layer in linear_layer_indices and activations[layer].ndim != 4:
                raise RuntimeError("Converted classifier requires four-dimensional activations.")
            current = layers[layer]
            activation = torch.relu(activations[layer]) if isinstance(current, nn.ReLU) else current(activations[layer])
            activations[layer + 1] = activation.detach()
    # >>> Step 3: Seed only the selected target class with its output score
    output_activation = activations[-1]
    if target_class is None:
        target_class = int(output_activation.flatten(1).argmax(dim=1).item())
    if not 0 <= int(target_class) < output_activation.size(1):
        raise ValueError("Invalid LRP target class.")
    one_hot_output = torch.zeros_like(output_activation)
    one_hot_output[:, int(target_class)] = output_activation[:, int(target_class)]
    # >>> Step 4: Backpropagate relevance scores
    relevances = [None] * n_layers + [one_hot_output]
    for layer in range(0, n_layers)[::-1]:
        current = layers[layer]
        # Treat max pooling layers as avg pooling, as in the starter implementation.
        if isinstance(current, nn.MaxPool2d):
            current = nn.AvgPool2d(current.kernel_size, current.stride, current.padding,
                                   ceil_mode=current.ceil_mode)
        if isinstance(current, (nn.Conv2d, nn.AvgPool2d, nn.AdaptiveAvgPool2d, nn.Linear)):
            if layer == 0 and isinstance(current, nn.Conv2d):
                relevances[layer] = propagate_input_relevance(current, activations[layer], relevances[layer + 1])
                continue
            activations[layer] = activations[layer].detach().requires_grad_(True)
            # Lower layers: LRP-gamma; middle: LRP-epsilon; upper: stabilised LRP-0.
            rho = (lambda p: p + 0.25 * p.clamp(min=0)) if layer <= 16 else (lambda p: p)
            z = new_layer(current, rho)(activations[layer])
            epsilon = 1e-9
            if 17 <= layer <= 30:
                epsilon += 0.25 * z.detach().square().mean().sqrt()
            denominator = z + torch.where(z >= 0, epsilon, -epsilon)
            s = (relevances[layer + 1] / denominator).detach()
            c, = torch.autograd.grad(z, activations[layer], grad_outputs=s)
            relevances[layer] = (activations[layer] * c).detach()
        elif isinstance(current, (nn.ReLU, nn.Dropout)):
            relevances[layer] = relevances[layer + 1]
        else:
            raise TypeError(f"Unsupported LRP layer: {type(current).__name__}")
    # >>> Potential Step 5: Apply different propagation rule for pixels
    if relevances[0].shape != image.shape or not torch.isfinite(relevances[0]).all():
        raise RuntimeError("LRP generated an invalid relevance map.")
    if return_initial:
        return relevances[0], float(one_hot_output.sum().item())
    return relevances[0]


# %% 14. Grad-CAM implementation

@torch.enable_grad()
def generate_gradcam(model, image, target_class):
    model.eval()
    inputs = image.detach().unsqueeze(0).to(next(model.parameters()).device).requires_grad_(True)
    if inputs.ndim != 4 or inputs.size(0) != 1:
        raise ValueError("Grad-CAM expects one CHW image.")
    target_layer = next(layer for layer in reversed(list(model.vgg16.features))
                        if isinstance(layer, nn.Conv2d))
    captured = []
    handle = target_layer.register_forward_hook(lambda module, args, output: captured.append(output))
    try:
        outputs = model(inputs)
        if not 0 <= int(target_class) < outputs.size(1):
            raise ValueError("Invalid Grad-CAM target class.")
        activation = captured[0]
        gradients, = torch.autograd.grad(outputs[0, int(target_class)], activation)
        weights = gradients.mean(dim=(2, 3), keepdim=True)
        heatmap = torch.relu((weights * activation).sum(dim=1, keepdim=True))
        heatmap = nn.functional.interpolate(heatmap, size=inputs.shape[-2:], mode="bilinear", align_corners=False)
        heatmap = heatmap[0, 0].detach()
        heatmap = heatmap / heatmap.max().clamp_min(1e-12)
    finally:
        handle.remove()
    if not torch.isfinite(heatmap).all():
        raise RuntimeError("Grad-CAM generated a non-finite heatmap.")
    return heatmap.cpu().numpy()


# %% 15. Quantitative XAI evaluation

def relevance_conservation(relevance, initial_relevance):
    total = float(relevance.detach().double().sum().item())
    absolute_error = abs(total - initial_relevance)
    return {"initial_target_relevance": initial_relevance, "total_input_relevance": total,
            "absolute_error": absolute_error,
            "relative_error": absolute_error / max(abs(initial_relevance), CONSERVATION_EPSILON),
            "near_zero_initial": abs(initial_relevance) < CONSERVATION_EPSILON}


def select_evaluation_images(labels, predictions, count, seed=SEED):
    if len(labels) != len(predictions) or count < 0:
        raise ValueError("Selection requires matching labels/predictions and a nonnegative count.")
    rng = np.random.default_rng(seed)
    correct = np.flatnonzero(np.asarray(labels) == np.asarray(predictions))
    incorrect = np.flatnonzero(np.asarray(labels) != np.asarray(predictions))
    rng.shuffle(correct)
    rng.shuffle(incorrect)
    count = min(count, len(labels))
    selected = []
    if count >= 2 and len(correct) and len(incorrect):
        selected = [int(correct[0]), int(incorrect[0])]
    remaining = np.array([index for index in range(len(labels)) if index not in selected], dtype=int)
    rng.shuffle(remaining)
    selected.extend(remaining[:count - len(selected)].tolist())
    return selected, {"available_correct": len(correct), "available_incorrect": len(incorrect)}


def create_region_map(height, width, grid=REGION_GRID):
    if not 1 <= grid <= min(height, width):
        raise ValueError("Region grid must fit the image dimensions.")
    rows = np.arange(height) * grid // height
    columns = np.arange(width) * grid // width
    return rows[:, None] * grid + columns[None, :]


def rank_regions(importance, region_map):
    importance = np.asarray(importance)
    if importance.shape != region_map.shape or not np.isfinite(importance).all():
        raise ValueError("Importance map must be finite and match the perturbation resolution.")
    # Same magnitude protocol for both methods: |sum_channels(LRP)| and |Grad-CAM|.
    scores = np.bincount(region_map.ravel(), weights=np.abs(importance).ravel())
    scores /= np.bincount(region_map.ravel())
    return np.argsort(-scores, kind="stable")


def make_baseline(image):
    # Black RGB in original intensity space, transformed using the same normalisation.
    mean = image.new_tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = image.new_tensor(IMAGENET_STD).view(3, 1, 1)
    return ((0 - mean) / std).expand_as(image).clone()


def perturbation_curves(model, image, target_class, order, region_map, device,
                        step_size=REGIONS_PER_STEP):
    model.eval()
    image = image.detach().to(device)
    baseline = make_baseline(image)
    region_count = int(region_map.max()) + 1
    if (step_size < 1 or sorted(np.asarray(order).tolist()) != list(range(region_count))
            or region_map.shape != tuple(image.shape[-2:])):
        raise ValueError("Invalid region order, region map or perturbation step size.")
    stops = list(range(0, region_count + 1, step_size))
    if stops[-1] != region_count:
        stops.append(region_count)
    fractions, deletion, insertion = [], [], []
    with torch.no_grad():
        for stop in stops:
            mask = torch.as_tensor(np.isin(region_map, order[:stop]), device=device).unsqueeze(0)
            deleted = torch.where(mask, baseline, image)
            inserted = torch.where(mask, image, baseline)
            probabilities = model(torch.stack((deleted, inserted))).softmax(dim=1)[:, int(target_class)]
            fractions.append(float(mask.float().mean().item()))
            deletion.append(float(probabilities[0].item()))
            insertion.append(float(probabilities[1].item()))
    return {"fractions": fractions, "deletion": deletion, "insertion": insertion,
            "deletion_auc": float(np.trapezoid(deletion, fractions)),
            "insertion_auc": float(np.trapezoid(insertion, fractions))}


def evaluate_xai_image(model, image, target_class, relevance, initial, gradcam, image_id, device):
    region_map = create_region_map(*image.shape[-2:])
    lrp_map = relevance[0].sum(dim=0).cpu().numpy()
    orders = {"LRP": rank_regions(lrp_map, region_map),
              "Grad-CAM": rank_regions(gradcam, region_map),
              "Random": np.random.default_rng(SEED + image_id).permutation(int(region_map.max()) + 1)}
    rows, curves = [], []
    for method, order in orders.items():
        result = perturbation_curves(model, image, target_class, order, region_map, device)
        rows.append({"image_index": image_id, "target_class_index": target_class, "method": method,
                     "deletion_auc": result["deletion_auc"], "insertion_auc": result["insertion_auc"]})
        curves.extend({"image_index": image_id, "method": method, "fraction": fraction,
                       "deletion_probability": deleted, "insertion_probability": inserted}
                      for fraction, deleted, inserted in zip(result["fractions"], result["deletion"], result["insertion"]))
    conservation = {"image_index": image_id, **relevance_conservation(relevance, initial)}
    return rows, curves, conservation


def plot_perturbation_curves(curves, output_dir):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for method, group in curves.groupby("method", sort=False):
        for ax, metric in zip(axes, ("deletion_probability", "insertion_probability")):
            means = group.groupby("fraction")[metric].mean()
            deviations = group.groupby("fraction")[metric].agg(lambda values: values.std(ddof=0))
            ax.plot(means.index, means.values, label=method)
            ax.fill_between(means.index, means.values - deviations.values,
                            means.values + deviations.values, alpha=0.15)
    axes[0].set(title="Mean deletion curve (lower AUC generally better)")
    axes[1].set(title="Mean insertion curve (higher AUC generally better)")
    for ax in axes:
        ax.set(xlabel="Fraction of pixels perturbed/restored", ylabel="Target-class probability", ylim=(0, 1))
        ax.legend()
        ax.grid(alpha=0.3)
    display_figure(fig, Path(output_dir) / "deletion_insertion_curves.png")


def save_quantitative_results(rows, curves, conservation, protocol, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    if not rows:
        print("Quantitative XAI skipped: no images requested.")
        return
    table = pd.DataFrame(rows)
    curves = pd.DataFrame(curves)
    conservation = pd.DataFrame(conservation)
    summary = table.groupby("method", sort=False).agg(
        images=("image_index", "count"), mean_deletion_auc=("deletion_auc", "mean"),
        std_deletion_auc=("deletion_auc", lambda values: values.std(ddof=0)),
        mean_insertion_auc=("insertion_auc", "mean"),
        std_insertion_auc=("insertion_auc", lambda values: values.std(ddof=0)))
    conservation_summary = pd.DataFrame([
        {"metric": key, "mean": conservation[key].mean(), "std": conservation[key].std(ddof=0),
         "min": conservation[key].min(), "max": conservation[key].max()}
        for key in ("absolute_error", "relative_error")])
    for filename, frame, index in (("per_image_auc.csv", table, False), ("auc_summary.csv", summary, True),
                                   ("perturbation_curves.csv", curves, False),
                                   ("lrp_conservation.csv", conservation, False),
                                   ("lrp_conservation_summary.csv", conservation_summary, False)):
        frame.to_csv(output_dir / filename, index=index)
    print("\nQuantitative XAI comparison (selected images; population standard deviation):\n", summary.round(6).to_string())
    print("\nPer-image LRP conservation:\n", conservation.to_string(index=False))
    print("\nAggregate LRP conservation:\n", conservation_summary.to_string(index=False))
    print("Conservation is approximate: stabilisation, pooling surrogates and bias handling can lose relevance.")
    print("Deletion/insertion measure sensitivity to this perturbation protocol, not clinical correctness.")
    plot_perturbation_curves(curves, output_dir)


# %% 16. XAI comparison and visualisation

def compare_explanations(model, test_dataset, device, output_dir, count=4, target_mode="predicted",
                         predictions=None, checkpoint_info=None):
    model.eval()
    if predictions is None:
        predictions = []
        with torch.no_grad():
            for inputs, _ in torch.utils.data.DataLoader(test_dataset, batch_size=batch_size, shuffle=False):
                predictions.extend(model(inputs.to(device)).argmax(dim=1).cpu().tolist())
    indices, availability = select_evaluation_images(test_dataset.targets, predictions, count)
    if len(indices) == 1 and availability["available_correct"] and availability["available_incorrect"]:
        print("One requested image cannot cover both correct and incorrect predictions.")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    records, quantitative, curves, conservation = [], [], [], []
    protocol = {"selection_seed": SEED, "selected_image_indices": indices, **availability,
                "selection": "Seeded selection; includes one correct and one incorrect prediction when available and count >= 2.",
                "checkpoint": checkpoint_info, "target_mode": target_mode,
                "input_size": [255, 255], "grid": [REGION_GRID, REGION_GRID],
                "regions_per_step": REGIONS_PER_STEP, "baseline_raw_rgb": [0, 0, 0],
                "normalization_mean": IMAGENET_MEAN, "normalization_std": IMAGENET_STD,
                "region_ranking": "Descending mean magnitude; LRP = abs(sum RGB signed relevance); Grad-CAM = abs(heatmap).",
                "ties": "Stable row-major region order", "random_ranking_seed": "2021 + image_index",
                "curve_x_axis": "Actual fraction of image pixels perturbed/restored",
                "auc": "Trapezoidal integral of target softmax probability over [0, 1]",
                "std": "Population standard deviation across selected images (ddof=0)",
                "conservation_relative_denominator": f"max(abs(initial target relevance), {CONSERVATION_EPSILON})",
                "caveats": "Selected examples are not a population estimate; perturbations can be out of distribution. No checkpoint tuning uses these results."}
    print(f"\nSeeded quantitative XAI selection: {len(indices)} image(s); "
          f"available correct={availability['available_correct']}, incorrect={availability['available_incorrect']}.")
    for image_id in indices:
        image, actual = test_dataset[image_id]
        with torch.no_grad():
            probabilities = model(image.unsqueeze(0).to(device)).softmax(dim=1)[0]
        predicted = int(probabilities.argmax().item())
        target_class = predicted if target_mode == "predicted" else actual
        relevance, initial = apply_lrp_on_vgg16(model, image, target_class, return_initial=True)
        image_relevances = relevance[0].sum(dim=0).cpu().numpy()
        gradcam = generate_gradcam(model, image, target_class)
        filename = Path(test_dataset.samples[image_id][0]).name
        class_names = test_dataset.classes
        title = (f"{filename}\nActual: {class_names[actual]} | "
                 f"Predicted: {class_names[predicted]} (p={probabilities[predicted].item():.4f}) | "
                 f"Target: {class_names[target_class]} (p={probabilities[target_class].item():.4f})")
        metadata = {"image_index": image_id, "filename": filename,
                    "actual_class": class_names[actual], "predicted_class": class_names[predicted],
                    "correct": predicted == actual, "target_class": class_names[target_class],
                    "prediction_probability": probabilities[predicted].item(),
                    "target_probability": probabilities[target_class].item()}
        rows, image_curves, image_conservation = evaluate_xai_image(
            model, image, target_class, relevance, initial, gradcam, image_id, device)
        quantitative.extend({**metadata, **row} for row in rows)
        curves.extend(image_curves)
        conservation.append({**metadata, **image_conservation})
        original = test_dataset.loader(test_dataset.samples[image_id][0])
        try:
            fig, axes = plt.subplots(1, 4, figsize=(19, 5))
            axes[0].imshow(original)
            axes[0].set_title("Original MRI (native size)")
            scale = max(float(np.abs(image_relevances).max()), 1e-12)
            axes[1].imshow(image_relevances, cmap="seismic", vmin=-scale, vmax=scale)
            axes[1].set_title("LRP: signed relevance (RGB sum)")
            axes[2].imshow(gradcam, cmap="jet", vmin=0, vmax=1)
            axes[2].set_title("Grad-CAM heatmap")
            axes[3].imshow(inverse_normalize(image).permute(1, 2, 0).cpu().numpy())
            axes[3].imshow(gradcam, cmap="jet", alpha=0.45, vmin=0, vmax=1)
            axes[3].set_title("Grad-CAM overlay (inverse normalised)")
            for ax in axes:
                ax.axis("off")
            fig.suptitle(title, fontsize=11)
            display_figure(fig, output_dir / f"comparison_{image_id:04d}.png")
        finally:
            original.close()
        records.append(metadata)
    (output_dir / "explanation_details.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
    save_quantitative_results(quantitative, curves, conservation, protocol, output_dir / "quantitative")


# %% 17. Main execution function

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", action="store_true", help="Train for up to 30 epochs with early stopping using ImageNet weights.")
    parser.add_argument("--resume", action="store_true", help="Resume from last_vgg16.pth after the latest completed epoch; implies --train.")
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT_PATH)
    parser.add_argument("--explain-count", type=int, default=4)
    parser.add_argument("--target", choices=("predicted", "actual"), default="predicted")
    args = parser.parse_args()
    training_requested = args.train or args.resume
    last_checkpoint_path = args.checkpoint.with_name("last_vgg16.pth")
    if args.explain_count < 0:
        parser.error("--explain-count must be nonnegative.")
    if args.checkpoint.resolve() == last_checkpoint_path.resolve():
        parser.error("The best checkpoint path must differ from last_vgg16.pth.")
    if args.resume and not last_checkpoint_path.is_file():
        parser.error(f"No resumable checkpoint found: {last_checkpoint_path}")
    if not training_requested and not args.checkpoint.is_file():
        parser.error("No checkpoint found. Training requires an explicit --train flag.")
    set_seed()
    device = get_device()
    train_dataset, val_dataset, test_dataset = load_datasets()
    verify_datasets(train_dataset, val_dataset, test_dataset)
    configure_preprocessing(train_dataset, val_dataset, test_dataset)
    train_loader, val_loader, test_loader = create_loaders(train_dataset, val_dataset, test_dataset)
    # Evaluation restores every weight from the checkpoint without an ImageNet download.
    weights = models.VGG16_Weights.IMAGENET1K_V1 if args.train and not args.resume else None
    model = CNNModel(weights=weights).to(device)
    if training_requested:
        class_weights = calculate_class_weights(train_dataset, device)
        cross_entropy_loss = nn.CrossEntropyLoss(weight=class_weights)
        evaluation_loss = nn.CrossEntropyLoss()
        optimizer = optim.Adam(model.parameters(), lr=learning_rate)
        scheduler = create_scheduler(optimizer)
        early_stopping = EarlyStopping()
        best_val_loss = float("inf")
        best_epoch = 0
        history = []
        start_epoch = 0
        should_stop = False
        if args.resume:
            resumed = load_last_checkpoint(model, last_checkpoint_path, device, train_dataset.class_to_idx,
                                           optimizer, scheduler, early_stopping, train_loader)
            start_epoch = resumed["epoch"]
            best_val_loss, best_epoch = resumed["best_validation_loss"], resumed["best_epoch"]
            history = resumed["history"]
            should_stop = early_stopping.bad_epochs >= early_stopping.patience
            restore_best_checkpoint(model, args.checkpoint, resumed, train_dataset.class_to_idx)
            # Rebuild these files from the checkpoint if saving was interrupted.
            plot_training_history(history, OUTPUT_ROOT / "training", show=False)
            del resumed
            if should_stop or start_epoch >= epochs:
                print("Saved training already reached early stopping or the maximum epochs; evaluating its best model.")
        # Iterate x epochs over the train data. Testing never enters this loop.
        for epoch in range(start_epoch, epochs):
            if should_stop:
                break
            current_lr = optimizer.param_groups[0]["lr"]
            train_loss, train_accuracy = train_one_epoch(model, train_loader, cross_entropy_loss, optimizer, device)
            val_loss, val_accuracy = validate_model(model, val_loader, evaluation_loss, device)
            scheduler.step(val_loss)
            should_stop = early_stopping.step(val_loss)
            results = {"epoch": epoch + 1, "training_loss": train_loss, "training_accuracy": train_accuracy,
                       "validation_loss": val_loss, "validation_accuracy": val_accuracy,
                       "learning_rate": current_lr, "next_learning_rate": optimizer.param_groups[0]["lr"],
                       "early_stopping_bad_epochs": early_stopping.bad_epochs}
            history.append(results)
            print(f"Epoch {epoch + 1}/{epochs} | Training Loss: {train_loss:.6f} | "
                  f"Training Accuracy: {train_accuracy:.2%} | Validation Loss: {val_loss:.6f} | "
                  f"Validation Accuracy: {val_accuracy:.2%} | LR: {current_lr:.2e} | "
                  f"Next LR: {optimizer.param_groups[0]['lr']:.2e}")
            improved = val_loss < best_val_loss
            if improved:
                best_val_loss = val_loss
                best_epoch = epoch + 1
            save_last_checkpoint(model, last_checkpoint_path, epoch + 1, results,
                                 train_dataset.class_to_idx, history, optimizer, scheduler,
                                 early_stopping, train_loader, best_val_loss, best_epoch,
                                 should_stop or epoch + 1 >= epochs)
            if improved:
                save_checkpoint(model, args.checkpoint, epoch + 1, results, train_dataset.class_to_idx, history)
                print("Saved best validation-loss checkpoint:", args.checkpoint)
            # Persist after every completed epoch without blocking on a plot window.
            plot_training_history(history, OUTPUT_ROOT / "training", show=False)
            if should_stop:
                print(f"Early stopping at epoch {epoch + 1}: no sufficient improvement for {EARLY_STOPPING_PATIENCE} epochs.")
                break
        training_summary = {"stopping_epoch": history[-1]["epoch"], "best_epoch": best_epoch,
                            "best_validation_loss": best_val_loss,
                            "reason": "early_stopping" if should_stop else "maximum_epochs",
                            "class_weights": class_weights.cpu().tolist()}
        # Keep the selected weights; attach the complete training history and stopping record.
        best_checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        best_checkpoint["training_summary"] = training_summary
        best_checkpoint["history"] = history
        atomic_save_checkpoint(best_checkpoint, args.checkpoint)
        del best_checkpoint
        (OUTPUT_ROOT / "training").mkdir(parents=True, exist_ok=True)
        (OUTPUT_ROOT / "training/training_summary.json").write_text(json.dumps(training_summary, indent=2), encoding="utf-8")
        print("Training summary:", training_summary)
        plot_training_history(history, OUTPUT_ROOT / "training")
    checkpoint = load_checkpoint(model, args.checkpoint, device, train_dataset.class_to_idx)
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    (OUTPUT_ROOT / "run_configuration.json").write_text(json.dumps({
        "checkpoint": str(args.checkpoint.resolve()), "best_epoch": checkpoint["epoch"],
        "configuration": checkpoint["configuration"], "device": str(device),
        "python": platform.python_version(), "pytorch": torch.__version__,
        "torchvision": torchvision.__version__, "class_to_idx": train_dataset.class_to_idx,
        "split_counts": [len(train_dataset), len(val_dataset), len(test_dataset)],
        "training_summary": checkpoint.get("training_summary"),
        "explanation_target": args.target}, indent=2), encoding="utf-8")
    _, _, _, predictions = evaluate_model(model, test_loader, device, OUTPUT_ROOT / "evaluation")
    compare_explanations(model, test_dataset, device, OUTPUT_ROOT / "xai", args.explain_count, args.target,
                         predictions=predictions,
                         checkpoint_info={"path": str(args.checkpoint.resolve()), "best_epoch": checkpoint["epoch"]})


# %% 18. Main execution guard
if __name__ == "__main__":
    main()
