import os
import copy
import numpy as np
import torch

from torchvision import datasets, transforms

from torchvision.models import (
    ResNet50_Weights,
    ConvNeXt_Tiny_Weights
)

from torch.utils.data import DataLoader, Subset

from config import (
    LOCAL_DATA_DIR,
    SEED,
    NUM_CLASSES,
    BATCH_SIZE,
    NUM_WORKERS,
    TRAIN_PER_CLASS,
    VAL_PER_CLASS,
    TEST_PER_CLASS,
    CROP_SCALE,
    ROTATION_DEGREES,
    COLOR_BRIGHTNESS,
    COLOR_CONTRAST,
    COLOR_SATURATION,
    RANDOM_ERASING_PROB
)


# 1. Prepare dataset
def prepare_dataset():

    os.makedirs(
        LOCAL_DATA_DIR,
        exist_ok=True
    )

    image_folder = os.path.join(
        LOCAL_DATA_DIR,
        "val_256"
    )

    def count_images():

        if not os.path.isdir(image_folder):
            return 0

        return sum(
            filename.lower().endswith(".jpg")
            for filename in os.listdir(image_folder)
        )

    # Reuse dataset if already extracted
    if count_images() == 36500:

        print("Dataset already extracted.")

        dataset = datasets.Places365(
            root=LOCAL_DATA_DIR,
            split="val",
            small=True,
            download=False
        )

    else:

        # Prevent conflicts with incomplete extractions
        if os.path.exists(image_folder):

            raise RuntimeError(
                "Incomplete dataset folder found: "
                + image_folder
                + ". Remove or rename this incomplete "
                  "local folder before retrying."
            )

        print("Downloading Places365 dataset...")
        print("Storage location:", LOCAL_DATA_DIR)

        dataset = datasets.Places365(
            root=LOCAL_DATA_DIR,
            split="val",
            small=True,
            download=True
        )

    # Verify dataset
    assert len(dataset) == 36500, (
        "Incorrect dataset size."
    )

    assert count_images() == 36500, (
        "Incomplete image extraction."
    )

    assert len(dataset.classes) == NUM_CLASSES, (
        "Incorrect number of classes."
    )

    print("\nDataset ready.")
    print("Total images:", len(dataset))
    print("Total classes:", len(dataset.classes))
    print("Dataset location:", LOCAL_DATA_DIR)


# 2. Improved training augmentation
def create_train_transform(pretrained_transform):

    return transforms.Compose([

        transforms.RandomResizedCrop(
            224,
            scale=CROP_SCALE,
            interpolation=pretrained_transform.interpolation
        ),

        transforms.RandomHorizontalFlip(
            p=0.5
        ),

        transforms.RandomRotation(
            degrees=ROTATION_DEGREES,
            interpolation=transforms.InterpolationMode.BILINEAR
        ),

        transforms.ColorJitter(
            brightness=COLOR_BRIGHTNESS,
            contrast=COLOR_CONTRAST,
            saturation=COLOR_SATURATION
        ),

        transforms.ToTensor(),

        transforms.Normalize(
            mean=pretrained_transform.mean,
            std=pretrained_transform.std
        ),

        transforms.RandomErasing(
            p=RANDOM_ERASING_PROB,
            scale=(0.02, 0.15),
            ratio=(0.3, 3.3),
            value=0
        )
    ])


# 3. Dataset splitting
def split_dataset(dataset):

    rng = np.random.default_rng(SEED)

    targets = np.array(dataset.targets)

    train_indices = []
    val_indices = []
    test_indices = []

    # Select training and testing images
    for class_id in range(NUM_CLASSES):

        indices = np.where(
            targets == class_id
        )[0]

        assert len(indices) >= (
            TRAIN_PER_CLASS
            + VAL_PER_CLASS
            + TEST_PER_CLASS
        )

        rng.shuffle(indices)

        train_indices.extend(
            indices[:TRAIN_PER_CLASS]
        )

        test_indices.extend(
            indices[
                TRAIN_PER_CLASS:
                TRAIN_PER_CLASS + TEST_PER_CLASS
            ]
        )

    # Select validation images from unused data
    used_indices = (
        set(train_indices) | set(test_indices)
    )

    val_rng = np.random.default_rng(SEED)

    for class_id in range(NUM_CLASSES):

        class_indices = np.where(
            targets == class_id
        )[0]

        available_indices = [
            idx for idx in class_indices
            if idx not in used_indices
        ]

        selected_indices = val_rng.choice(
            available_indices,
            size=VAL_PER_CLASS,
            replace=False
        )

        val_indices.extend(
            selected_indices.tolist()
        )

    # Verify dataset sizes
    assert len(train_indices) == (
        NUM_CLASSES * TRAIN_PER_CLASS
    )

    assert len(val_indices) == (
        NUM_CLASSES * VAL_PER_CLASS
    )

    assert len(test_indices) == (
        NUM_CLASSES * TEST_PER_CLASS
    )

    # Ensure no overlap
    assert not set(train_indices) & set(val_indices)

    assert not set(train_indices) & set(test_indices)

    assert not set(val_indices) & set(test_indices)

    return (
        train_indices,
        val_indices,
        test_indices
    )


# 4. Create DataLoader
def create_loader(dataset, shuffle=False):

    return DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=shuffle,
        num_workers=NUM_WORKERS,
        pin_memory=torch.cuda.is_available()
    )


# 5. Load datasets
def load_data():

    prepare_dataset()

    # Pretrained preprocessing
    resnet_transform = (
        ResNet50_Weights.DEFAULT.transforms()
    )

    convnext_transform = (
        ConvNeXt_Tiny_Weights.DEFAULT.transforms()
    )

    # AlexNet and ResNet-50 dataset
    dataset = datasets.Places365(
        root=LOCAL_DATA_DIR,
        split="val",
        small=True,
        download=False,
        transform=resnet_transform
    )

    # ConvNeXt dataset
    convnext_dataset = datasets.Places365(
        root=LOCAL_DATA_DIR,
        split="val",
        small=True,
        download=False,
        transform=convnext_transform
    )

    # Ensure identical dataset ordering
    assert dataset.imgs == convnext_dataset.imgs

    assert dataset.classes == convnext_dataset.classes

    # Split dataset
    train_indices, val_indices, test_indices = (
        split_dataset(dataset)
    )

    # Apply training augmentation
    augmented_dataset = copy.copy(dataset)

    augmented_dataset.transform = (
        create_train_transform(resnet_transform)
    )

    convnext_augmented_dataset = copy.copy(
        convnext_dataset
    )

    convnext_augmented_dataset.transform = (
        create_train_transform(convnext_transform)
    )

    # AlexNet and ResNet-50 subsets
    train_dataset = Subset(
        augmented_dataset,
        train_indices
    )

    val_dataset = Subset(
        dataset,
        val_indices
    )

    test_dataset = Subset(
        dataset,
        test_indices
    )

    # ConvNeXt subsets
    convnext_train_dataset = Subset(
        convnext_augmented_dataset,
        train_indices
    )

    convnext_val_dataset = Subset(
        convnext_dataset,
        val_indices
    )

    convnext_test_dataset = Subset(
        convnext_dataset,
        test_indices
    )

    # Return datasets and DataLoaders
    return {

        "dataset": dataset,

        "train_indices": train_indices,

        "val_indices": val_indices,

        "test_indices": test_indices,

        "train_dataset": train_dataset,

        "val_dataset": val_dataset,

        "test_dataset": test_dataset,

        "convnext_train_dataset":
            convnext_train_dataset,

        "convnext_val_dataset":
            convnext_val_dataset,

        "convnext_test_dataset":
            convnext_test_dataset,

        "train_loader": create_loader(
            train_dataset,
            shuffle=True
        ),

        "val_loader": create_loader(
            val_dataset
        ),

        "test_loader": create_loader(
            test_dataset
        ),

        "convnext_train_loader": create_loader(
            convnext_train_dataset,
            shuffle=True
        ),

        "convnext_val_loader": create_loader(
            convnext_val_dataset
        ),

        "convnext_test_loader": create_loader(
            convnext_test_dataset
        )
    }


# 6. Display dataset information
def display_dataset_info(data):

    print("\n===== Places365 Dataset V3 =====")

    print(
        "Total images:",
        len(data["dataset"])
    )

    print(
        "Number of classes:",
        NUM_CLASSES
    )

    print(
        "Storage location:",
        LOCAL_DATA_DIR
    )

    print("\n===== Dataset Splits =====")

    print(
        "Training images:",
        len(data["train_indices"])
    )

    print(
        "Validation images:",
        len(data["val_indices"])
    )

    print(
        "Testing images:",
        len(data["test_indices"])
    )

    unused_images = (
        len(data["dataset"])
        - len(data["train_indices"])
        - len(data["val_indices"])
        - len(data["test_indices"])
    )

    print(
        "Unused images:",
        unused_images
    )

    print("\n===== DataLoader Information =====")

    print(
        "Training batches:",
        len(data["train_loader"])
    )

    print(
        "Validation batches:",
        len(data["val_loader"])
    )

    print(
        "Testing batches:",
        len(data["test_loader"])
    )

    print("\n===== Data Augmentation =====")

    print("Random resized crop:", CROP_SCALE)

    print("Horizontal flip: 0.5")

    print("Rotation:", ROTATION_DEGREES)

    print("Color jitter: Enabled")

    print(
        "Random erasing:",
        RANDOM_ERASING_PROB
    )

    print("\nDataset overlap: None")
    print("Dataset preparation completed!")