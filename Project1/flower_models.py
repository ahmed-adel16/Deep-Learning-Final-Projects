from torch import nn
from torchvision import models


def custom_cnn(drop):
    # Each block halves the image width and height.
    return nn.Sequential(
        nn.Conv2d(3, 32, 3, padding=1),
        nn.BatchNorm2d(32),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Conv2d(32, 64, 3, padding=1),
        nn.BatchNorm2d(64),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Conv2d(64, 128, 3, padding=1),
        nn.BatchNorm2d(128),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Dropout(drop),
        nn.Linear(128, 104),
    )


def build(name, drop, pretrained=True):
    weights = "DEFAULT" if pretrained else None
    if name == "Custom":
        return custom_cnn(drop)
    if name == "VGG":
        model = models.vgg11(weights=weights)
        # Replace the large classifier with a small head.
        model.avgpool = nn.AdaptiveAvgPool2d(1)
        model.classifier = nn.Sequential(nn.Dropout(drop), nn.Linear(512, 104))
        return model

    if name == "ResNet":
        model = models.resnet18(weights=weights)
    else:
        model = models.googlenet(
            weights=weights,
            aux_logits=pretrained,
            transform_input=True,
            init_weights=False,
        )
        model.aux_logits = False
        model.aux1 = None
        model.aux2 = None

    features = model.fc.in_features
    model.fc = nn.Sequential(nn.Dropout(drop), nn.Linear(features, 104))
    return model
