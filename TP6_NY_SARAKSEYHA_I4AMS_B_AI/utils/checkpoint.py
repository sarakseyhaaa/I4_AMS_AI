
import os
import shutil
import tempfile
import zipfile
import torch


# 1. Check checkpoint integrity
def is_valid_checkpoint(path):

    if not os.path.isfile(path):
        return False

    try:

        if not zipfile.is_zipfile(path):
            return False

        with zipfile.ZipFile(path, "r") as archive:

            return archive.testzip() is None

    except Exception:

        return False


# 2. Safe checkpoint saving
def safe_save(data, path):

    os.makedirs(
        os.path.dirname(os.path.abspath(path)),
        exist_ok=True
    )

    temp_path = path + ".tmp"

    # Save checkpoint locally first
    with tempfile.TemporaryDirectory(
        dir="/content"
    ) as temp_dir:

        local_path = os.path.join(
            temp_dir,
            "checkpoint.pth"
        )

        torch.save(data, local_path)

        # Validate local checkpoint
        if not is_valid_checkpoint(local_path):

            raise RuntimeError(
                "Local checkpoint is invalid."
            )

        # Check available Drive storage
        required_space = os.path.getsize(
            local_path
        )

        free_space = shutil.disk_usage(
            os.path.dirname(path)
        ).free

        if free_space < required_space:

            raise RuntimeError(
                "Insufficient checkpoint storage."
            )

        # Copy to Google Drive
        shutil.copyfile(
            local_path,
            temp_path
        )

        # Validate transferred checkpoint
        if not is_valid_checkpoint(temp_path):

            raise RuntimeError(
                "Checkpoint transfer failed."
            )

        # Replace previous checkpoint
        os.replace(
            temp_path,
            path
        )


# 3. Save training checkpoint
def save_checkpoint(
    checkpoint,
    checkpoint_path
):

    safe_save(
        checkpoint,
        checkpoint_path
    )

    size_mb = (
        os.path.getsize(checkpoint_path)
        / 1024**2
    )

    print(
        f"Checkpoint saved: "
        f"Epoch {checkpoint['epoch']} "
        f"({size_mb:.2f} MB)"
    )


# 4. Best weights are stored in full checkpoint
def save_best_model(
    model,
    checkpoint_path,
    best_epoch,
    best_val_loss
):

    # Maintain compatibility with training.py
    # Avoid saving duplicate model weights

    print(
        f"Selected best model: Epoch {best_epoch}"
    )


# 5. Load checkpoint
def load_checkpoint(
    checkpoint_path,
    device="cpu"
):

    candidates = [
        checkpoint_path,
        checkpoint_path + ".tmp"
    ]

    found_file = False

    for path in candidates:

        if not os.path.exists(path):
            continue

        found_file = True

        if not is_valid_checkpoint(path):

            print(
                f"Invalid checkpoint: {path}"
            )

            continue

        try:

            checkpoint = torch.load(
                path,
                map_location=device,
                weights_only=True
            )

            if path != checkpoint_path:

                print(
                    f"Recovered checkpoint from: {path}"
                )

            return checkpoint

        except Exception as error:

            print(
                f"Checkpoint loading failed: {error}"
            )

    if found_file:

        raise RuntimeError(
            "No valid checkpoint could be recovered."
        )

    return None


# 6. Restore best model weights
def restore_best_weights(
    model,
    checkpoint_path
):

    checkpoint = load_checkpoint(
        checkpoint_path,
        device="cpu"
    )

    if checkpoint is None:

        raise FileNotFoundError(
            checkpoint_path
        )

    model.load_state_dict(
        checkpoint["best_model_state_dict"]
    )

    print(
        "Best model weights restored successfully"
    )

    print(
        "Best epoch:",
        checkpoint["best_epoch"]
    )

    print(
        "Best validation loss:",
        checkpoint["best_val_loss"]
    )

    return model


# 7. Verify checkpoint compatibility
def verify_checkpoint(checkpoint):

    required_keys = {

        "epoch",

        "model_state_dict",

        "optimizer_state_dict",

        "scheduler_state_dict",

        "history",

        "training_time",

        "best_val_loss",

        "best_epoch",

        "best_model_state_dict",

        "patience_counter",

        "early_stopped",

        "initial_val_loss",

        "initial_val_acc"
    }

    missing_keys = (
        required_keys
        - set(checkpoint.keys())
    )

    if missing_keys:

        raise ValueError(
            f"Incompatible checkpoint: {missing_keys}"
        )

    return True
