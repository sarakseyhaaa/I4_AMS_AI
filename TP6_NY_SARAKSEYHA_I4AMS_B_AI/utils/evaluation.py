
import time
import torch

from tqdm.auto import tqdm
from sklearn.metrics import f1_score

from config import NUM_CLASSES


# 1. Model evaluation
def evaluate_model(
    model,
    test_loader,
    criterion,
    device
):

    model.eval()

    running_loss = 0.0
    top1_correct = 0
    top5_correct = 0
    total = 0

    all_labels = []
    all_predictions = []

    with torch.no_grad():

        for images, labels in tqdm(
            test_loader,
            desc="Evaluating"
        ):

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            running_loss += loss.item() * labels.size(0)

            # Top-1 predictions
            predictions = outputs.argmax(dim=1)

            top1_correct += (
                predictions == labels
            ).sum().item()

            # Top-5 predictions
            top5_predictions = outputs.topk(
                5, dim=1
            ).indices

            top5_correct += (
                top5_predictions == labels.unsqueeze(1)
            ).any(dim=1).sum().item()

            total += labels.size(0)

            # Store actual and predicted labels
            all_labels.extend(
                labels.cpu().tolist()
            )

            all_predictions.extend(
                predictions.cpu().tolist()
            )

    # Calculate metrics
    test_loss = running_loss / total
    top1_acc = 100 * top1_correct / total
    top5_acc = 100 * top5_correct / total

    macro_f1 = f1_score(
        all_labels,
        all_predictions,
        labels=list(range(NUM_CLASSES)),
        average="macro",
        zero_division=0
    )

    # Display results
    print(f"Test Loss: {test_loss:.4f}")
    print(f"Top-1 Accuracy: {top1_acc:.2f}%")
    print(f"Top-5 Accuracy: {top5_acc:.2f}%")
    print(f"Macro-F1 Score: {macro_f1:.4f}")

    return {
        "test_loss": test_loss,
        "top1_acc": top1_acc,
        "top5_acc": top5_acc,
        "macro_f1": macro_f1,
        "labels": all_labels,
        "predictions": all_predictions
    }


# 2. Count model parameters
def count_parameters(model):

    total_params = sum(
        p.numel()
        for p in model.parameters()
    )

    trainable_params = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    frozen_params = total_params - trainable_params

    trainable_pct = (
        100 * trainable_params / total_params
    )

    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    print(f"Frozen parameters: {frozen_params:,}")
    print(f"Trainable percentage: {trainable_pct:.2f}%")

    return {
        "total_params": total_params,
        "trainable_params": trainable_params,
        "frozen_params": frozen_params,
        "trainable_pct": trainable_pct
    }


# 3. Measure inference performance
def measure_inference_time(
    model,
    test_loader,
    device,
    warmup_runs=5,
    num_runs=30
):

    model.eval()

    # Use one batch for benchmarking
    images, _ = next(iter(test_loader))
    images = images.to(device)

    batch_size = images.size(0)

    with torch.no_grad():

        # GPU warm-up
        for _ in range(warmup_runs):
            model(images)

        if device.type == "cuda":
            torch.cuda.synchronize()

        # Measure inference time
        start_time = time.perf_counter()

        for _ in range(num_runs):
            model(images)

        if device.type == "cuda":
            torch.cuda.synchronize()

        end_time = time.perf_counter()

    # Calculate inference metrics
    total_time = end_time - start_time

    batch_time_ms = (
        total_time / num_runs
    ) * 1000

    image_time_ms = batch_time_ms / batch_size

    throughput = (
        batch_size * num_runs
    ) / total_time

    print(f"Average batch time: {batch_time_ms:.4f} ms")
    print(f"Average image time: {image_time_ms:.4f} ms")
    print(f"Throughput: {throughput:.2f} images/sec")

    return {
        "batch_time_ms": batch_time_ms,
        "image_time_ms": image_time_ms,
        "throughput": throughput
    }
