import torch
from torchvision import datasets
from torchvision.transforms import ToTensor, Lambda

ds = datasets.FashionMNIST(#specify dataset
    root="data",#specify root directory
    train=True,#specify training dataset
    download=True,#download if not available
    transform=ToTensor(),#feature transformation
    target_transform=Lambda(lambda y: torch.zeros(10, dtype=torch.float).scatter_(0, torch.tensor(y), value=1))#label transformation to one-hot encoding
)


#target transform is modifying the labels, in this case to one-hot encoding


#totensor converts pil images to PyTorch tensors

#lambda allows defining custom transformations using inline functions
