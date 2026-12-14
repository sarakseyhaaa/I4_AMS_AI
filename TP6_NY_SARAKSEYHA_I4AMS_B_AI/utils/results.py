import os
import pandas as pd

from IPython.display import display

from config import RESULTS_DIR

from utils.checkpoint import (
    load_checkpoint,
    verify_checkpoint
)

from utils.visualization import create_history_df


# ============================================================
# 1. Save experiment results
# ============================================================

def save_experiment_results(
    model_name,
    training_method,
    history,
    results,
    params,
    inference,
    training_time,
    checkpoint_path,
    filename
):

    os.makedirs(RESULTS_DIR, exist_ok=True)

    # Load selected checkpoint
    checkpoint = load_checkpoint(
        checkpoint_path,
        device="cpu"
    )

    if checkpoint is None:
        raise FileNotFoundError(checkpoint_path)

    verify_checkpoint(checkpoint)

    best_epoch = checkpoint["best_epoch"]

    best_val_loss = checkpoint["best_val_loss"]

    initial_val_loss = checkpoint["initial_val_loss"]

    initial_val_acc = checkpoint["initial_val_acc"]

    early_stopped = checkpoint["early_stopped"]

    del checkpoint

    # Extract metrics from selected epoch
    if best_epoch == 0:

        train_loss = None
        train_acc = None

        val_loss = initial_val_loss
        val_acc = initial_val_acc

        generalization_gap = None
        best_lr = None

        selected_weights = (
            "Original Feature Extraction Weights"
        )

    else:

        index = best_epoch - 1

        train_loss = history["train_loss"][index]

        train_acc = history["train_acc"][index]

        val_loss = history["val_loss"][index]

        val_acc = history["val_acc"][index]

        generalization_gap = train_acc - val_acc

        best_lr = history["learning_rate"][index]

        selected_weights = f"Trained Epoch {best_epoch}"

    # Create experiment summary
    summary = {

        "Model": model_name,

        "Training Method": training_method,

        "Epochs": len(history["train_loss"]),

        "Best Epoch": best_epoch,

        "Selected Weights": selected_weights,

        "Early Stopped": early_stopped,

        "Training Loss": train_loss,

        "Training Accuracy (%)": train_acc,

        "Validation Loss": val_loss,

        "Validation Accuracy (%)": val_acc,

        "Initial Validation Loss": initial_val_loss,

        "Initial Validation Accuracy (%)":
            initial_val_acc,

        "Test Loss": results["test_loss"],

        "Top-1 Accuracy (%)": results["top1_acc"],

        "Top-5 Accuracy (%)": results["top5_acc"],

        "Macro-F1": results["macro_f1"],

        "Total Parameters": params["total_params"],

        "Trainable Parameters":
            params["trainable_params"],

        "Frozen Parameters":
            params["frozen_params"],

        "Training Time (s)": training_time,

        "Inference Batch Time (ms)":
            inference["batch_time_ms"],

        "Inference Image Time (ms)":
            inference["image_time_ms"],

        "Throughput (images/s)":
            inference["throughput"],

        "Generalization Gap (pp)":
            generalization_gap,

        "Best Epoch Learning Rate": best_lr
    }

    summary_df = pd.DataFrame([summary])

    # Save experiment summary
    summary_path = os.path.join(
        RESULTS_DIR,
        f"{filename}_results.csv"
    )

    summary_df.to_csv(
        summary_path,
        index=False
    )

    # Create training history dataframe
    history_df = create_history_df(history)

    # Include Epoch 0 for fine-tuning experiments
    if initial_val_loss is not None:

        initial_row = pd.DataFrame([{

            "Epoch": 0,

            "Training Loss": None,

            "Training Accuracy (%)": None,

            "Validation Loss": initial_val_loss,

            "Validation Accuracy (%)":
                initial_val_acc,

            "Learning Rate": None

        }])

        history_df = pd.concat(
            [initial_row, history_df],
            ignore_index=True
        )

    # Save training history
    history_path = os.path.join(
        RESULTS_DIR,
        f"{filename}_history.csv"
    )

    history_df.to_csv(
        history_path,
        index=False
    )

    # Create test predictions dataframe
    predictions_df = pd.DataFrame({

        "Actual": results["labels"],

        "Predicted": results["predictions"]

    })

    # Save predictions
    predictions_path = os.path.join(
        RESULTS_DIR,
        f"{filename}_predictions.csv"
    )

    predictions_df.to_csv(
        predictions_path,
        index=False
    )

    # Display results
    print("\n===== Experiment Results =====")

    display(summary_df.T)

    print("\nResults saved successfully.")

    print("Summary:", summary_path)

    print("History:", history_path)

    print("Predictions:", predictions_path)

    return summary_df


# ============================================================
# 2. Load all experiment results
# ============================================================

def load_experiment_results(require_all=True):

    experiment_files = {

        "E1": "alexnet_v3_results.csv",

        "E2": "resnet50_fe_v3_results.csv",

        "E3": "resnet50_ft_improved_v3_results.csv",

        "E4": "convnext_fe_v3_results.csv",

        "E5": "convnext_ft_v3_results.csv"
    }

    summaries = []

    missing_files = []

    for experiment_id, filename in experiment_files.items():

        filepath = os.path.join(
            RESULTS_DIR,
            filename
        )

        if not os.path.exists(filepath):

            missing_files.append(filename)

            continue

        summary = pd.read_csv(filepath)

        summary["Experiment"] = experiment_id

        summaries.append(summary)

    if missing_files:

        print("Missing experiment results:")

        for filename in missing_files:

            print("-", filename)

        if require_all:

            raise FileNotFoundError(
                "Complete all five experiments first."
            )

    if not summaries:

        raise FileNotFoundError(
            "No experiment results found."
        )

    comparison_df = pd.concat(
        summaries,
        ignore_index=True
    )

    return comparison_df