import numpy as np
from sklearn.metrics import balanced_accuracy_score
import torch
import torch.nn as nn
import torch.optim as optim
from torch.autograd import Variable
import torch.nn.functional as F
import torch.optim as optim

from sklearn.model_selection import GroupShuffleSplit

data_root = "/root/data/simple_data.pt"


NUM_CLASSES = 14

class EEGNet(nn.Module):
    def __init__(self):
        super(EEGNet, self).__init__()
        self.T = 256
        
        # Layer 1
        self.conv1 = nn.Conv2d(1, 16, (1, 30), padding = 0)
        self.batchnorm1 = nn.BatchNorm2d(16)
        
        # Layer 2
        self.padding1 = nn.ZeroPad2d((16, 17, 0, 1))
        self.conv2 = nn.Conv2d(1, 4, (2, 32))
        self.batchnorm2 = nn.BatchNorm2d(4)
        self.pooling2 = nn.MaxPool2d(2, 4)
        
        # Layer 3
        self.padding2 = nn.ZeroPad2d((2, 1, 4, 3))
        self.conv3 = nn.Conv2d(4, 4, (8, 4))
        self.batchnorm3 = nn.BatchNorm2d(4)
        self.pooling3 = nn.MaxPool2d((2, 4))
        
        # FC Layer
        # NOTE: This dimension will depend on the number of timestamps per sample in your data.
        self.fc1 = nn.Linear(4*2*16, NUM_CLASSES)
        

    def forward(self, x):
        # Layer 1
        x = F.elu(self.conv1(x))
        x = self.batchnorm1(x)
        x = F.dropout(x, 0.25)
        x = x.permute(0, 3, 1, 2)
        
        # Layer 2
        x = self.padding1(x)
        x = F.elu(self.conv2(x))
        x = self.batchnorm2(x)
        x = F.dropout(x, 0.25)
        x = self.pooling2(x)
        
        # Layer 3
        x = self.padding2(x)
        x = F.elu(self.conv3(x))
        x = self.batchnorm3(x)
        x = F.dropout(x, 0.25)
        x = self.pooling3(x)
        
        # FC Layer
        x = x.reshape(-1, 4*2*16)
        x = self.fc1(x)
        return x

with torch.no_grad():

    data = torch.load(data_root, weights_only=False, mmap = True)

    tensor = data["data"]
    y = data['tasks']
    print(np.unique(y.numpy()))
    sub = data['subjects']

    means = tensor.mean(axis=(0), keepdims=True)   
    stds = tensor.std(axis=(0), keepdims=True)
    tensor = (tensor - means) / (stds + 1e-10)

    gss = GroupShuffleSplit(n_splits=1, test_size=0.3, random_state=42) 
    train_idx, test_idx = next(gss.split(tensor, y, groups=sub))
    train_idx = np.random.permutation(train_idx)
    test_idx = np.random.permutation(test_idx)
    
    X_train = tensor[train_idx]
    y_train = y[train_idx]

    X_test = tensor[test_idx]
    y_test = y[test_idx]

    

    sub_train = np.unique(sub[train_idx])
    sub_test = np.unique(sub[test_idx])
    print("Sub train ", sub_train)
    print("Sub test ", sub_test)

    X_train = tensor[train_idx].permute(0, 2, 1).unsqueeze(1).float().numpy()
    y_train = y[train_idx].numpy()

    X_test = tensor[test_idx].permute(0, 2, 1).unsqueeze(1).float().numpy()
    y_test = y[test_idx].numpy()


print(X_train.shape)
print(X_test.shape)


net = EEGNet().cuda(0)
print (net.forward(Variable(torch.Tensor(np.random.rand(1, 1, 256, 30)).cuda(0).contiguous())))

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(net.parameters())




def evaluate(model, X, Y, params=["acc"]):

    inputs = Variable(torch.from_numpy(X).float().cuda(0))
    model.eval()

    with torch.no_grad():
        predicted_probs = model(inputs)

    predicted_probs = predicted_probs.data.cpu().numpy()

    predicted_labels = np.argmax(predicted_probs, axis=1)
    Y_aligned = Y
    
    results = []
    
    for param in params:
        if param == 'acc':
            results.append(balanced_accuracy_score(Y_aligned, predicted_labels))

    return results


batch_size = 32
print(np.unique(y_train))
for epoch in range(150): 
    print ("\nEpoch ", epoch)
    
    running_loss = 0.0
    ran = int(len(X_train)/batch_size-1)

    net.train()
    for i in range(ran):
        s = i * batch_size
        e = min((i + 1) * batch_size, len(X_train)) 

        inputs = torch.from_numpy(X_train[s:e]).float()
        labels = torch.from_numpy(y_train[s:e]).long()

        if len(inputs) != len(labels): 
            continue
        
        inputs, labels = Variable(inputs.cuda(0)), Variable(labels.cuda(0))
        optimizer.zero_grad()

        # forward 
        outputs = net(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        
        
        optimizer.step()
        running_loss += loss.data.item()

    
    # Validation
    params = ["acc"]
    print (params)
    print ("Training Loss ", running_loss)
    print ("Train - ", evaluate(net, X_train, y_train, params))
    print ("Test - ", evaluate(net, X_test, y_test, params))
