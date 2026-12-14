
import torch.nn as nn
from torchvision import models

from config import NUM_CLASSES


def create_alexnet(num_classes=NUM_CLASSES):

    # Initialize AlexNet from scratch
    model = models.alexnet(weights=None)

    # Replace final classification layer
    model.classifier[6] = nn.Linear(
        model.classifier[6].in_features,
        num_classes
    )

    return model
