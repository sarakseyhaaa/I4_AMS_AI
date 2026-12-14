import copy
import time

import torch
import torch.nn as nn

from tqdm.auto import tqdm

from config import (
    LABEL_SMOOTHING,
    PATIENCE,
    MIN_DELTA,
    LR_FACTOR,
    LR_PATIENCE,
    MIN_LR
)

from utils.checkpoint import (
    save_checkpoint,
    load_checkpoint,
    restore_best_weights,
    verify_checkpoint,
    save_best_model
)


# ============================================================
# 1. Freeze inactive modules
# ============================================================

def freeze_inactive_modules(model):

    for module in model.modules():

        if (
            isinstance(module, nn.modules.batchnorm._BatchNorm)
            or module.__class__.__name__ == "CNBlock"
        ):

            if not any(
                p.requires_grad for p in module.parameters()
            ):
                module.eval()


# ============================================================
# 2. Copy model weights to CPU
# ============================================================

def copy_model_weights(model):

    return {
        name: tensor.detach().cpu().clone()
        for name, tensor in model.state_dict().items()
    }


# ============================================================
# 3. Train one epoch
# ============================================================

def train_one_epoch(
    model,
    train_loader,
    criterion,
    optimizer,
    device,
    epoch,
    epochs
):

    model.train()

    freeze_inactive_modules(model)

    running_loss = 0.0
    correct = 0
    total = 0

    progress_bar = tqdm(
        train_loader,
        desc=f"Epoch {epoch}/{epochs}"
    )

    for images, labels in progress_bar:

        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad(set_to_none=True)

        outputs = model(images)

        loss = criterion(outputs, labels)

        loss.backward()

        optimizer.step()

        batch_size = labels.size(0)

        running_loss += loss.item() * batch_size

        predictions = outputs.argmax(dim=1)

        correct += (
            predictions == labels
        ).sum().item()

        total += batch_size

        progress_bar.set_postfix(
            acc=f"{100 * correct / total:.2f}%",
            loss=f"{running_loss / total:.4f}"
        )

    epoch_loss = running_loss / total
    epoch_accuracy = 100 * correct / total

    return epoch_loss, epoch_accuracy


# ============================================================
# 4. Validate model
# ============================================================

def validate_model(
    model,
    val_loader,
    criterion,
    device
):

    model.eval()

    running_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():

        for images, labels in val_loader:

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)

            loss = criterion(outputs, labels)

            batch_size = labels.size(0)

            running_loss += loss.item() * batch_size

            predictions = outputs.argmax(dim=1)

            correct += (
                predictions == labels
            ).sum().item()

            total += batch_size

    val_loss = running_loss / total
    val_accuracy = 100 * correct / total

    return val_loss, val_accuracy


# ============================================================
# 5. Complete training pipeline
# ============================================================

def train_model(
    model,
    train_loader,
    val_loader,
    criterion,
    optimizer,
    epochs,
    device,
    checkpoint_path=None,
    patience=PATIENCE,
    min_delta=MIN_DELTA,
    evaluate_initial=False
):

    # --------------------------------------------------------
    # Training criterion
    # --------------------------------------------------------

    train_criterion = nn.CrossEntropyLoss(
        label_smoothing=LABEL_SMOOTHING
    )

    # --------------------------------------------------------
    # Learning rate scheduler
    # --------------------------------------------------------

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=LR_FACTOR,
        patience=LR_PATIENCE,
        threshold=min_delta,
        threshold_mode="abs",
        min_lr=MIN_LR
    )

    # --------------------------------------------------------
    # Initialize training variables
    # --------------------------------------------------------

    history = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
        "learning_rate": []
    }

    start_epoch = 1

    training_time = 0.0

    best_val_loss = float("inf")
    best_epoch = 0
    best_model_state_dict = None

    patience_counter = 0
    early_stopped = False

    initial_val_loss = None
    initial_val_acc = None

    checkpoint = None

    # --------------------------------------------------------
    # Resume from checkpoint
    # --------------------------------------------------------

    if checkpoint_path is not None:

        checkpoint = load_checkpoint(
            checkpoint_path,
            device="cpu"
        )

    if checkpoint is not None:

        verify_checkpoint(checkpoint)

        model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        optimizer.load_state_dict(
            checkpoint["optimizer_state_dict"]
        )

        scheduler.load_state_dict(
            checkpoint["scheduler_state_dict"]
        )

        history = checkpoint["history"]

        start_epoch = checkpoint["epoch"] + 1

        training_time = checkpoint["training_time"]

        best_val_loss = checkpoint["best_val_loss"]

        best_epoch = checkpoint["best_epoch"]

        best_model_state_dict = checkpoint[
            "best_model_state_dict"
        ]

        patience_counter = checkpoint[
            "patience_counter"
        ]

        early_stopped = checkpoint["early_stopped"]

        initial_val_loss = checkpoint[
            "initial_val_loss"
        ]

        initial_val_acc = checkpoint[
            "initial_val_acc"
        ]

        print(
            f"Checkpoint loaded: "
            f"{start_epoch - 1} completed epochs"
        )

        print("Best epoch:", best_epoch)

        print(
            f"Best validation loss: "
            f"{best_val_loss:.4f}"
        )

        del checkpoint

        # Skip completed training
        if early_stopped or start_epoch > epochs:

            print("\nTraining already completed.")

            model.load_state_dict(
                best_model_state_dict
            )

            model.eval()

            return history, training_time

    # --------------------------------------------------------
    # Epoch 0 evaluation — reference only
    # --------------------------------------------------------

    elif evaluate_initial:

        print("\n===== Epoch 0 Evaluation =====")

        initial_val_loss, initial_val_acc = (
            validate_model(
                model,
                val_loader,
                criterion,
                device
            )
        )

        print(
            f"Initial Val Loss: "
            f"{initial_val_loss:.4f}"
        )

        print(
            f"Initial Val Accuracy: "
            f"{initial_val_acc:.2f}%"
        )

        print(
            "Epoch 0 is recorded as a reference only."
        )

        print(
            "Best-model selection begins at Epoch 1."
        )

    # --------------------------------------------------------
    # Start training
    # --------------------------------------------------------

    print(
        f"\nStarting from epoch "
        f"{start_epoch}/{epochs}"
    )

    for epoch in range(start_epoch, epochs + 1):

        epoch_start_time = time.perf_counter()

        current_lr = optimizer.param_groups[0]["lr"]

        # ----------------------------------------------------
        # Train
        # ----------------------------------------------------

        train_loss, train_acc = train_one_epoch(
            model=model,
            train_loader=train_loader,
            criterion=train_criterion,
            optimizer=optimizer,
            device=device,
            epoch=epoch,
            epochs=epochs
        )

        # ----------------------------------------------------
        # Validate
        # ----------------------------------------------------

        val_loss, val_acc = validate_model(
            model=model,
            val_loader=val_loader,
            criterion=criterion,
            device=device
        )

        epoch_time = (
            time.perf_counter() - epoch_start_time
        )

        training_time += epoch_time

        # ----------------------------------------------------
        # Record history
        # ----------------------------------------------------

        history["train_loss"].append(train_loss)

        history["train_acc"].append(train_acc)

        history["val_loss"].append(val_loss)

        history["val_acc"].append(val_acc)

        history["learning_rate"].append(current_lr)

        # ----------------------------------------------------
        # Display epoch results
        # ----------------------------------------------------

        print(
            f"Epoch {epoch}/{epochs} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Train Acc: {train_acc:.2f}% | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Acc: {val_acc:.2f}% | "
            f"LR: {current_lr:.8f}"
        )

        # ----------------------------------------------------
        # Best-model selection
        # ----------------------------------------------------

        if val_loss < best_val_loss - min_delta:

            best_val_loss = val_loss

            best_epoch = epoch

            best_model_state_dict = (
                copy_model_weights(model)
            )

            patience_counter = 0

            print(
                f"New best model: "
                f"Epoch {best_epoch}"
            )

        else:

            patience_counter += 1

            print(
                f"No significant improvement: "
                f"{patience_counter}/{patience}"
            )

        # ----------------------------------------------------
        # Learning rate scheduler
        # ----------------------------------------------------

        old_lr = optimizer.param_groups[0]["lr"]

        scheduler.step(val_loss)

        new_lr = optimizer.param_groups[0]["lr"]

        if new_lr < old_lr:

            print(
                f"Learning rate reduced: "
                f"{old_lr:.8f} -> {new_lr:.8f}"
            )

        # ----------------------------------------------------
        # Early stopping
        # ----------------------------------------------------

        early_stopped = patience_counter >= patience

        # ----------------------------------------------------
        # Save checkpoint
        # ----------------------------------------------------

        if checkpoint_path is not None:

            checkpoint_data = {

                "epoch": epoch,

                "model_state_dict": model.state_dict(),

                "optimizer_state_dict":
                    optimizer.state_dict(),

                "scheduler_state_dict":
                    scheduler.state_dict(),

                "history": history,

                "training_time": training_time,

                "best_val_loss": best_val_loss,

                "best_epoch": best_epoch,

                "best_model_state_dict":
                    best_model_state_dict,

                "patience_counter":
                    patience_counter,

                "early_stopped": early_stopped,

                "initial_val_loss":
                    initial_val_loss,

                "initial_val_acc":
                    initial_val_acc
            }

            save_checkpoint(
                checkpoint_data,
                checkpoint_path
            )

            del checkpoint_data

        # ----------------------------------------------------
        # Stop training if necessary
        # ----------------------------------------------------

        if early_stopped:

            print(
                f"\nEarly stopping at epoch {epoch}"
            )

            break

    # --------------------------------------------------------
    # Restore best trained weights
    # --------------------------------------------------------

    if best_model_state_dict is None:

        raise RuntimeError(
            "No valid trained model weights were selected."
        )

    model.load_state_dict(
        best_model_state_dict
    )

    model.eval()

    if checkpoint_path is not None:

        save_best_model(
            model,
            checkpoint_path,
            best_epoch,
            best_val_loss
        )

    # --------------------------------------------------------
    # Final training summary
    # --------------------------------------------------------

    print("\n===== Training Completed =====")

    print(
        "Completed epochs:",
        len(history["train_loss"])
    )

    print("Best epoch:", best_epoch)

    print(
        f"Best validation loss: "
        f"{best_val_loss:.4f}"
    )

    print(
        f"Total training time: "
        f"{training_time:.2f} seconds"
    )

    if initial_val_loss is not None:

        print("\n===== Fine-Tuning Comparison =====")

        best_val_acc = history["val_acc"][
            best_epoch - 1
        ] if best_epoch > 0 else initial_val_acc

        print(
            f"Initial validation loss: "
            f"{initial_val_loss:.4f}"
        )

        print(
            f"Best validation loss: "
            f"{best_val_loss:.4f}"
        )

        print(
            f"Initial validation accuracy: "
            f"{initial_val_acc:.2f}%"
        )

        print(
            f"Best selected validation accuracy: "
            f"{best_val_acc:.2f}%"
        )

        loss_improvement = (
            initial_val_loss - best_val_loss
        )

        accuracy_improvement = (
            best_val_acc - initial_val_acc
        )

        print(
            f"Validation loss improvement: "
            f"{loss_improvement:+.4f}"
        )

        print(
            f"Validation accuracy improvement: "
            f"{accuracy_improvement:+.2f} pp"
        )

    return history, training_time