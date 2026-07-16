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


input_image = torch.rand(3,28,28)# create a random input tensor with shape (3, 28, 28)
print(input_image.size())# print the size of the input tensor


flatten = nn.Flatten()# create a flatten layer
flat_image = flatten(input_image)# apply the flatten layer to the input image
print(flat_image.size())# print the size of the flattened image



layer1 = nn.Linear(in_features=28*28, out_features=20)# create a linear layer
hidden1 = layer1(flat_image)# pass the flattened image through the linear layer
print(hidden1.size())# print the size of the output


print(f"Before ReLU: {hidden1}\n\n")#   print the output before applying ReLU activation
hidden1 = nn.ReLU()(hidden1)# apply ReLU activation function
print(f"After ReLU: {hidden1}")# print the output after applying ReLU activation


seq_modules = nn.Sequential(
    flatten,
    layer1,
    nn.ReLU(),
    nn.Linear(20, 10)
)# create a sequential model with flatten, linear layer, ReLU, and another linear layer
input_image = torch.rand(3,28,28)# create a random input tensor with shape (3, 28, 28)
logits = seq_modules(input_image)# pass the input through the sequential model


softmax = nn.Softmax(dim=1)# create a softmax layer
pred_probab = softmax(logits)# apply softmax to the logits to get prediction probabilities


print(f"Model structure: {model}\n\n")# print the model structure

for name, param in model.named_parameters():# iterate over the model's parameters
    print(f"Layer: {name} | Size: {param.size()} | Values : {param[:2]} \n")# print the name, size, and first two values of each parameter