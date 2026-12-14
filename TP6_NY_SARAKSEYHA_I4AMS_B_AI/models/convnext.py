
import copy
import torch.nn as nn

from torchvision.models import (
    convnext_tiny,
    ConvNeXt_Tiny_Weights
)

from config import NUM_CLASSES, DROPOUT


# 1. Feature extraction
def create_convnext(
    num_classes=NUM_CLASSES,
    dropout=DROPOUT
):

    # Load pretrained ImageNet weights
    model = convnext_tiny(
        weights=ConvNeXt_Tiny_Weights.DEFAULT
    )

    # Freeze pretrained parameters
    for param in model.parameters():
        param.requires_grad = False

    # Replace classification layer
    in_features = model.classifier[2].in_features

    model.classifier[2] = nn.Sequential(
        nn.Dropout(p=dropout),
        nn.Linear(in_features, num_classes)
    )

    return model


# 2. Conservative fine-tuning
def prepare_convnext_finetuning(feature_model):

    model = copy.deepcopy(feature_model)

    # Freeze all parameters
    for param in model.parameters():
        param.requires_grad = False

    # Unfreeze only the last convolutional block
    for param in model.features[7][-1].parameters():
        param.requires_grad = True

    # Unfreeze the classification layer
    for param in model.classifier[2].parameters():
        param.requires_grad = True

    return model
