"""
This code is from https://www.datacamp.com/tutorial/pytorch-cnn-tutorial 
We made a few alterations and corrections

There were some mistakes using torchmetrics
We also added batch normalization inside of our CNN class
We also added a manual_seed for consistency
We removed the cuda code for setting the device variable as we are working on a mac 
"""

import torch
from torch import optim
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

import torch.nn.functional as F
import torchmetrics as tm

import mnist_loader 
torch.manual_seed(42)

batch_size = 60

training_data, validation_data, test_data = mnist_loader.load_data()

class MNISTDataset(torch.utils.data.Dataset):
    def __init__(self, data):
        self.images = torch.tensor(data[0], dtype=torch.float32).reshape(-1, 1, 28, 28)
        self.labels = torch.tensor(data[1], dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.images[idx], self.labels[idx]

train_loader = DataLoader(dataset=MNISTDataset(training_data), batch_size=batch_size, shuffle=True)

test_loader = DataLoader(dataset=MNISTDataset(test_data), batch_size=batch_size, shuffle=False)

class CNN(nn.Module):
   def __init__(self, in_channels, num_classes):

       """
       Building blocks of convolutional neural network.

       Parameters:
           * in_channels: Number of channels in the input image (for grayscale images, 1)
           * num_classes: Number of classes to predict. In our problem, 10 (i.e digits from  0 to 9).
       """
       super(CNN, self).__init__()

       # 1st convolutional layer
       self.conv1 = nn.Conv2d(in_channels=in_channels, out_channels=8, kernel_size=3, padding=1)
       # Batch normalization after 1st conv — normalizes activations across the batch to stabilize training
       self.bn1 = nn.BatchNorm2d(8)
       # Max pooling layer
       self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
       # 2nd convolutional layer
       self.conv2 = nn.Conv2d(in_channels=8, out_channels=16, kernel_size=3, padding=1)
       # Batch normalization after 2nd conv — keeps activations well-scaled before the fully connected layer
       self.bn2 = nn.BatchNorm2d(16)
       # Fully connected layer
       self.fc1 = nn.Linear(16 * 7 * 7, num_classes)

   def forward(self, x):
       """
       Define the forward pass of the neural network.

       Parameters:
           x: Input tensor.

       Returns:
           torch.Tensor
               The output tensor after passing through the network.
       """
       x = F.relu(self.bn1(self.conv1(x)))  # Apply first convolution, batch norm, and ReLU activation
       x = self.pool(x)                     # Apply max pooling
       x = F.relu(self.bn2(self.conv2(x)))  # Apply second convolution, batch norm, and ReLU activation
       x = self.pool(x)           # Apply max pooling
       x = x.reshape(x.shape[0], -1)  # Flatten the tensor
       x = self.fc1(x)            # Apply fully connected layer
       return x
       x = x.reshape(x.shape[0], -1)  # Flatten the tensor
       x = self.fc1(x)            # Apply fully connected layer
       return x
   
model = CNN(in_channels=1, num_classes=10)

   # Define the loss function
criterion = nn.CrossEntropyLoss()

# Define the optimizer
optimizer = optim.Adam(model.parameters(), lr=0.001)

num_epochs=10
for epoch in range(num_epochs):
 # Iterate over training batches
   print(f"Epoch [{epoch + 1}/{num_epochs}]")

   for batch_index, (data, targets) in enumerate(tqdm(train_loader)):
       data = data
       targets = targets
       scores = model(data)
       loss = criterion(scores, targets)
       optimizer.zero_grad()
       loss.backward()
       optimizer.step()



# Set up of multiclass accuracy metric
acc = tm.Accuracy(task="multiclass", num_classes=10)
precision = tm.Precision(task="multiclass", num_classes=10)
recall = tm.Recall(task="multiclass", num_classes=10)

# Iterate over the dataset batches
model.eval()
with torch.no_grad():
   for images, labels in test_loader:
       # Get predicted probabilities for test data batch
       outputs = model(images)
       _, preds = torch.max(outputs, 1)
       acc(preds, labels)
       precision(preds, labels)
       recall(preds, labels)

#Compute total test accuracy
test_accuracy = acc.compute()
print(f"Test accuracy: {test_accuracy}")



