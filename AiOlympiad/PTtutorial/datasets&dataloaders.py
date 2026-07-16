

#root is the path where the train/test data is stored,

#train specifies training or test dataset,

#download=True downloads the data from the internet if it’s not available at root.

#transform and target_transform specify the feature and label transformations respectively.


import torch
from torch.utils.data import Dataset
from torchvision import datasets
from torchvision.transforms import ToTensor
import matplotlib.pyplot as plt


training_data = datasets.FashionMNIST(#gets training dataset off fashion.mnist
    root="data",#specifies the root directory where the dataset is stored
    train=True, #specifies training dataset
    download=True,
    transform=ToTensor()#converts the images to PyTorch tensors
)

test_data = datasets.FashionMNIST(#gets test data fro fashion.mnist
    root="data",
    train=False,#specifies test dataset
    download=True,#downloads the data from the internet if it’s not available at root.
    transform=ToTensor()
)

import os
import pandas as pd
from torchvision.io import decode_image





labels_map = {
    0: "T-Shirt",
    1: "Trouser",
    2: "Pullover",
    3: "Dress",
    4: "Coat",
    5: "Sandal",
    6: "Shirt",
    7: "Sneaker",
    8: "Bag",
    9: "Ankle Boot",
}

figure = plt.figure(figsize=(8, 8)) # create a new figure for plotting with a size of 8x8 inches
cols, rows = 3, 3 # define the number of columns and rows for the subplot grid
for i in range(1, cols * rows + 1): # loop to create 9 subplots (3 columns x 3 rows)
    sample_idx = torch.randint(len(training_data), size=(1,)).item()# randomly generates number in range of values the random number is in is the length of the training data, but it only generates 1 number,.item -turns that one-number tensor into a plain Python integer
    img, label = training_data[sample_idx]# retrieve the image and label corresponding to the randomly selected index
    figure.add_subplot(rows, cols, i)# add a new subplot to the figure at the specified position
    plt.title(labels_map[label])# set the title of the subplot to the corresponding label name
    plt.axis("off")# turn off the axis for a cleaner look
    plt.imshow(img.squeeze(), cmap="gray")# display the image in grayscale, removing any singleton dimensions with squeeze()-tensor operation that removes dimensions of size 1 from a tensor.
plt.show()# display the complete figure with all subplots
#transforms:Transformations are operations applied to your data (usually images) before feeding it into a model.

class CustomImageDataset(Dataset):
    def __init__(self, annotations_file, img_dir, transform=None, target_transform=None):# initializes the dataset with the annotations file, image directory, and optional transformations
        self.img_labels = pd.read_csv(annotations_file)# reads the annotations from a CSV file into a pandas DataFrame
        self.img_dir = img_dir# stores the directory where images are located
        self.transform = transform# stores the transformation to be applied to the images
        self.target_transform = target_transform# stores the transformation to be applied to the labels

    def __len__(self):# returns the total number of samples in the dataset
        return len(self.img_labels)# number of rows in the annotations DataFrame

    def __getitem__(self, idx):# retrieves a sample (image and label) at the specified index
        img_path = os.path.join(self.img_dir, self.img_labels.iloc[idx, 0])# constructs the full path to the image file using the directory and filename from the annotations
        image = decode_image(img_path)# decodes the image file into a tensor
        label = self.img_labels.iloc[idx, 1]# retrieves the label corresponding to the image
        if self.transform:# applies the image transformation if provided
            image = self.transform(image)# transform the image
        if self.target_transform:# applies the label transformation if provided
            label = self.target_transform(label)# transform the label
        return image, label# returns the image and label as a tuple
    
    
    
from torch.utils.data import DataLoader

train_dataloader = DataLoader(training_data, batch_size=64, shuffle=True)# creates a DataLoader for the training dataset with a batch size of 64 and shuffling enabled
test_dataloader = DataLoader(test_data, batch_size=64, shuffle=True)# creates a DataLoader for the test dataset with a batch size of 64 and shuffling enabled




# Display image and label.
train_features, train_labels = next(iter(train_dataloader))# retrieves the first batch of features and labels from the training DataLoader
print(f"Feature batch shape: {train_features.size()}")# prints the shape of the feature batch tensor
print(f"Labels batch shape: {train_labels.size()}")# prints the shape of the labels batch tensor
img = train_features[0].squeeze()# retrieves the first image from the batch, removing any singleton dimensions- this is befause train_features is a bunch of tensors
label = train_labels[0]# retrieves the first image and label from the batch, removing any singleton dimensions from the image
plt.imshow(img, cmap="gray")# displays the image in grayscale
plt.show()# shows the plotted image in a window
print(f"Label: {label}")# prints the label corresponding to the displayed image





