import os
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


device = torch.accelerator.current_accelerator().type if torch.accelerator.is_available() else "cpu"
print(f"Using {device} device")


class NeuralNetwork(nn.Module):# define a neural network class that inherits from nn.Module
    def __init__(self):
        super().__init__()# initialize the parent class
        self.flatten = nn.Flatten()# layer to flatten the input tensor
        self.linear_relu_stack = nn.Sequential(
            nn.Linear(28*28, 512),# first linear layer
            nn.ReLU(),# activation function
            nn.Linear(512, 512),# second linear layer
            nn.ReLU(),# activation function
            nn.Linear(512, 10),# output layer
        )

    def forward(self, x):# define the forward pass
        x = self.flatten(x)# flatten the input
        logits = self.linear_relu_stack(x)# pass through the sequential layers
        return logits# return the output logits
    
    
    
    
model = NeuralNetwork().to(device)# create an instance of the neural network and move it to the specified device
print(model)# print the model architecture


X = torch.rand(1, 28, 28, device=device)# create a random input tensor with shape (1, 28, 28) on the specified device
logits = model(X)# pass the input through the model to get the output logits
pred_probab = nn.Softmax(dim=1)(logits)# apply softmax to get prediction probabilities
y_pred = pred_probab.argmax(1)# get the predicted class by finding the index of the maximum probability
print(f"Predicted class: {y_pred}")# print the predicted class


input_image = torch.rand(3,28,28)
print(input_image.size())


flatten = nn.Flatten()
flat_image = flatten(input_image)
print(flat_image.size())



layer1 = nn.Linear(in_features=28*28, out_features=20)
hidden1 = layer1(flat_image)
print(hidden1.size())


print(f"Before ReLU: {hidden1}\n\n")
hidden1 = nn.ReLU()(hidden1)
print(f"After ReLU: {hidden1}")


seq_modules = nn.Sequential(
    flatten,
    layer1,
    nn.ReLU(),
    nn.Linear(20, 10)
)
input_image = torch.rand(3,28,28)
logits = seq_modules(input_image)


softmax = nn.Softmax(dim=1)
pred_probab = softmax(logits)


print(f"Model structure: {model}\n\n")

for name, param in model.named_parameters():
    print(f"Layer: {name} | Size: {param.size()} | Values : {param[:2]} \n")