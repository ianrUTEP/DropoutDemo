import math
import torch
import torchvision
import pandas as pd
import numpy as np
import sys

def load_mnist(batch_size, transform):
    """
    Load the MNIST Dataset

        Parameters:)
            batch_size: The batch sizes of the returned data loaders

        Return:
            trainset: The MNIST train set
            validationset: The MNIST validation set
            testset: The MNIST test set
            trainloader: The MNIST trainset data loader
            validationloader: The MNIST validationset data loader 
            testloader: The MNIST testset data loader
    """
    trainset = torchvision.datasets.MNIST(
        root="./data", train=True, download=True, transform=transform
    )
    # 90/10
    trainset, validationset = torch.utils.data.random_split(trainset, [54000, 6000])

    trainloader = torch.utils.data.DataLoader(
        trainset, batch_size=batch_size, shuffle=True, num_workers=2
    )
    validationloader = torch.utils.data.DataLoader(
        validationset, batch_size=batch_size, shuffle=True, num_workers=2
    )
    testset = torchvision.datasets.MNIST(
        root="./data", train=False, download=True, transform=transform
    )
    testloader = torch.utils.data.DataLoader(
        testset, batch_size=batch_size, shuffle=False, num_workers=2
    )
    return trainset, validationset, testset, trainloader, validationloader, testloader