import copy
import torch.nn as nn

from torchvision.models import resnet50, ResNet50_Weights
from config import NUM_CLASSES, DROPOUT


def create_resnet50(
    num_classes=NUM_CLASSES,
    dropout=DROPOUT
):
    # Load pretrained ResNet-50
    model = resnet50(
        weights=ResNet50_Weights.DEFAULT
    )

    # Freeze pretrained backbone
    for param in model.parameters():
        param.requires_grad = False

    # Replace classifier
    in_features = model.fc.in_features

    model.fc = nn.Sequential(
        nn.Dropout(dropout),
        nn.Linear(in_features, num_classes)
    )

    return model


def prepare_resnet50_finetuning(feature_model):

    # Copy trained feature extraction model
    model = copy.deepcopy(feature_model)

    # Freeze all parameters
    for param in model.parameters():
        param.requires_grad = False

    # Unfreeze only the last residual block
    for param in model.layer4[-1].parameters():
        param.requires_grad = True

    # Unfreeze classifier
    for param in model.fc.parameters():
        param.requires_grad = True

    return model