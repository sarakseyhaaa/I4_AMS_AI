
import pandas as pd
import matplotlib.pyplot as plt

from IPython.display import display


# 1. Create training history DataFrame
def create_history_df(history):

    history_df = pd.DataFrame({
        "Epoch": range(
            1, len(history["train_loss"]) + 1
        ),

        "Training Loss": history["train_loss"],

        "Validation Loss": history["val_loss"],

        "Training Accuracy (%)": history["train_acc"],

        "Validation Accuracy (%)": history["val_acc"]
    })

    # Include learning rate history
    if "learning_rate" in history:

        history_df["Learning Rate"] = (
            history["learning_rate"]
        )

    return history_df


# 2. Display training history
def display_training_history(history):

    history_df = create_history_df(history)

    display(history_df)

    return history_df


# 3. Plot training and validation curves
def plot_training_curves(
    history,
    model_name,
    best_epoch=None,
    initial_val_loss=None,
    initial_val_acc=None
):

    epochs = list(
        range(1, len(history["train_loss"]) + 1)
    )

    val_epochs = epochs.copy()

    val_losses = history["val_loss"].copy()
    val_accuracies = history["val_acc"].copy()

    # Include epoch 0 validation results
    if (
        initial_val_loss is not None
        and initial_val_acc is not None
    ):

        val_epochs.insert(0, 0)
        val_losses.insert(0, initial_val_loss)
        val_accuracies.insert(0, initial_val_acc)

    plt.figure(figsize=(15, 5))

    # Loss curves
    plt.subplot(1, 2, 1)

    plt.plot(
        epochs,
        history["train_loss"],
        marker="o",
        label="Training Loss (Smoothed CE)"
    )

    plt.plot(
        val_epochs,
        val_losses,
        marker="o",
        label="Validation Loss (Standard CE)"
    )

    if best_epoch is not None:

        plt.axvline(
            best_epoch,
            color="green",
            linestyle="--",
            label=f"Best Epoch ({best_epoch})"
        )

    plt.title(f"{model_name} - Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(alpha=0.3)

    # Accuracy curves
    plt.subplot(1, 2, 2)

    plt.plot(
        epochs,
        history["train_acc"],
        marker="o",
        label="Training Accuracy"
    )

    plt.plot(
        val_epochs,
        val_accuracies,
        marker="o",
        label="Validation Accuracy"
    )

    if best_epoch is not None:

        plt.axvline(
            best_epoch,
            color="green",
            linestyle="--",
            label=f"Best Epoch ({best_epoch})"
        )

    plt.title(f"{model_name} - Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy (%)")
    plt.legend()
    plt.grid(alpha=0.3)

    plt.tight_layout()
    plt.show()


# 4. Plot learning rate history
def plot_learning_rate(
    history,
    model_name
):

    if "learning_rate" not in history:

        print("Learning rate history unavailable.")
        return

    epochs = range(
        1, len(history["learning_rate"]) + 1
    )

    plt.figure(figsize=(10, 4))

    plt.step(
        epochs,
        history["learning_rate"],
        where="post",
        label="Learning Rate"
    )

    plt.scatter(
        epochs,
        history["learning_rate"]
    )

    plt.title(
        f"{model_name} - Learning Rate Schedule"
    )

    plt.xlabel("Epoch")
    plt.ylabel("Learning Rate")
    plt.yscale("log")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()
