import torch
from torch import nn
import matplotlib.pyplot as plt
import numpy as np

# Setup device agnostic code
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

def linearRegression():
    class LinearRegressionModel(nn.Module):
        def __init__(self):
            super().__init__() 
            self.weights = nn.Parameter(torch.randn(1, dtype=torch.float,requires_grad=True))
            self.bias = nn.Parameter(torch.randn(1, dtype=torch.float,requires_grad=True))
        
        def forward(self, x: torch.Tensor):
            return self.weights * x + self.bias


    #data:
    x = torch.arange(start=0, end=1, step=0.02)
    split = int(0.8*len(x))
    weight = 0.7
    bia = 0.3  
    y = weight*x + bia
    x_train = x[:split]
    y_train = y[:split]
    x_test = x[split:]
    y_test = y[split:]

    def plot_predictions(train_data=x_train, 
                        train_labels=y_train, 
                        test_data=x_test, 
                        test_labels=y_test, 
                        predictions=None):
        """
        Plots training data, test data and compares predictions.
        """
        plt.figure(figsize=(10, 7))

        # Plot training data in blue
        plt.scatter(train_data, train_labels, c="b", s=4, label="Training data")

        # Plot test data in green
        plt.scatter(test_data, test_labels, c="g", s=4, label="Testing data")

        if predictions is not None:
            # Plot the predictions in red (predictions were made on the test data)
            plt.scatter(test_data, predictions, c="r", s=4, label="Predictions")

        # Show the legend
        plt.legend(prop={"size": 14});
        plt.show()



    torch.manual_seed(42)
    model_0 = LinearRegressionModel()

    #fonction de perte

    loss_fn = nn.L1Loss()
    optimizer = torch.optim.SGD(params=model_0.parameters(), lr= 0.01)

    epoque = 1000

    train_loss_values = []
    test_loss_values = []
    epoque_count = []

    for i in range(epoque):
        # Put model in training mode (this is the default state of a model)
        model_0.train()

        # 1. Forward pass on train data using the forward() method inside 
        y_pred = model_0(x_train)
        # print(y_pred)

        # 2. Calculate the loss (how different are our models predictions to the ground truth)
        loss = loss_fn(y_pred, y_train)

        # 3. Zero grad of the optimizer
        optimizer.zero_grad()

        # 4. Loss backwards
        loss.backward()

        # 5. Progress the optimizer
        optimizer.step()

        ### Testing

        model_0.eval()
        with torch.inference_mode():
            # 1. Forward pass on test data
            test_pred = model_0(x_test)

            # 2. Caculate loss on test data
            test_loss = loss_fn(test_pred, y_test.type(torch.float)) # predictions come in torch.float datatype, so comparisons need to be done with tensors of the same type

            # Print out what's happening
            if i % 10 == 0:
                    epoque_count.append(i)
                    train_loss_values.append(loss.detach().numpy())
                    test_loss_values.append(test_loss.detach().numpy())
                    print(f"Epoch: {i} | MAE Train Loss: {loss} | MAE Test Loss: {test_loss} ")




    plt.plot(epoque_count, train_loss_values, label="Train loss")
    plt.plot(epoque_count, test_loss_values, label="Test loss")
    plt.title("Training and test loss curves")
    plt.ylabel("Loss")
    plt.xlabel("Epochs")
    plt.legend()
    #plt.show()

    #plot_predictions(predictions=test_pred)

    print(model_0.state_dict())


    from pathlib import Path

    model_path = Path("models")
    model_path.mkdir(parents=True, exist_ok=True)

    model_name = "model_0.pth"

    torch.save(obj=model_0.state_dict(), f=model_path / model_name)


    model_0copie = LinearRegressionModel()
    model_0copie.load_state_dict(torch.load(model_path / model_name))

    model_0copie.eval()

    with torch.inference_mode():
        pred = model_0copie(x_test)

    print(loss_fn(pred, y_test))


##################
# NEURAL NETWORK #
##################

from sklearn.datasets import make_circles
from sklearn.model_selection import train_test_split
import pandas as pd

torch.manual_seed(42)

def neural():
    # Make 1000 samples 
    n_samples = 1000

    # Create circles
    X, y = make_circles(n_samples,
                        noise=0.03, # a little bit of noise to the dots
                        random_state=42) # keep random state so we get the same values

    circles = pd.DataFrame({"X1": X[:, 0],
        "X2": X[:, 1],
        "label": y
    })



    X_data = torch.from_numpy(X).type(torch.float)
    y_data = torch.from_numpy(y).type(torch.float)

    X_train, X_test, y_train, y_test = train_test_split(X_data,y_data, test_size=0.2, random_state=42)

    class CircleModelV0(nn.Module):
        def __init__(self):
            super().__init__()
            self.layer1 = nn.Linear(in_features=2, out_features=10)
            self.layer2 = nn.Linear(in_features=10, out_features=10)
            self.layer3 = nn.Linear(in_features=10, out_features=1)
            self.sigmoid = nn.Sigmoid()
            self.relu = nn.ReLU()

        def forward(self,x : torch.Tensor):
            return self.layer3(self.relu(self.layer2(self.relu(self.layer1(x)))))

    model0 = CircleModelV0()

    model1 = nn.Sequential(nn.Linear(in_features=2, out_features=5),nn.Linear(in_features=5, out_features=1))

    loss_fn = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.SGD(params=model0.parameters(), lr=0.1)

    def accuracy(y_true, y_pred):
        correct = torch.eq(y_true, y_pred).sum().item()
        return (correct/ len(y_pred)) * 100 

    epoch = 2000

    for i in range(epoch):
        model0.train()

        y_logits = model0(X_train).squeeze()
        y_pred = torch.round(torch.sigmoid(y_logits))

        loss = loss_fn(y_logits, y_train)
        acc = accuracy(y_pred=y_pred, y_true=y_train)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        #test
        model0.eval()
        with torch.inference_mode():
            test_logits = model0(X_test).squeeze()
            test_pred = torch.round(torch.sigmoid(test_logits))

            test_loss = loss_fn(test_logits, y_test)
            test_acc = accuracy(y_pred=test_pred, y_true= y_test)
        if i % 100 == 0:
            print(f"Epoch: {i} | Loss: {loss:.5f}, Accuracy: {acc:.2f}% | Test loss: {test_loss:.5f}, Test acc: {test_acc:.2f}%")


    y_prediction = torch.round(torch.sigmoid(model0(X_data).squeeze())).cpu().detach().numpy()


    plt.scatter(x=X[:, 0], 
                y=X[:, 1], 
                c= y_prediction, 
                cmap=plt.cm.RdYlBu)

    plt.title("Circle colored by prediction")
    plt.legend()


###########################
###### TEST ON BLOB #######

from sklearn.datasets import make_blobs
from sklearn.model_selection import train_test_split

# Set the hyperparameters for data creation
NUM_CLASSES = 4
NUM_FEATURES = 2
RANDOM_SEED = 42

# 1. Create multi-class data
X_blob, y = make_blobs(n_samples=1000,
    n_features=NUM_FEATURES, # X features
    centers=NUM_CLASSES, # y labels 
    cluster_std=1.5, # give the clusters a little shake up (try changing this to 1.0, the default)
    random_state=RANDOM_SEED
)
# 2. Turn data into tensors
X_blob = torch.from_numpy(X_blob).type(torch.float)
y_blob = torch.from_numpy(y).type(torch.LongTensor)

# 3. Split into train and test sets
X_blob_train, X_blob_test, y_blob_train, y_blob_test = train_test_split(X_blob,
    y_blob,
    test_size=0.2,
    random_state=RANDOM_SEED
)


class BlobModel(nn.Module):
    def __init__(self, input_features, hidden_units, output_features):
        super().__init__()
        self.linear_layer_stack = nn.Sequential(
            nn.Linear(in_features=input_features, out_features=hidden_units),
            nn.Linear(in_features=hidden_units, out_features=hidden_units),
            nn.Linear(in_features=hidden_units, out_features=output_features), # how many classes are there?
        )

    def forward(self,x):
        return self.linear_layer_stack(x)


modelBlob = BlobModel(input_features=NUM_FEATURES, 
                    output_features=NUM_CLASSES, 
                    hidden_units=8)
loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.SGD(modelBlob.parameters(), lr = 0.1)

def prediction(y):
    return torch.softmax(y, dim=1).argmax(dim=1)


def accuracy(y_true, y_pred):
        correct = torch.eq(y_true, y_pred).sum().item()
        return (correct/ len(y_pred)) * 100 
    
# ENTRAINEMENT
epoques = 1000

for epoque in range(epoques):
    modelBlob.train()
    
    y_logits = modelBlob(X_blob_train)
    y_pred = prediction(y_logits)

    loss = loss_fn(y_logits, y_blob_train)
    acc = accuracy(y_true=y_blob_train,
                      y_pred=y_pred)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if epoque%100 == 0:
        #test
        modelBlob.eval()
        with torch.inference_mode():
            test_logits = modelBlob(X_blob_test)
            test_pred = prediction(test_logits)

            loss_test = loss_fn(test_logits, y_blob_test)
            test_acc = accuracy(y_true=y_blob_test,
                             y_pred=test_pred)

            print(f"Epoch: {epoque} | Loss: {loss:.5f}, Acc: {acc:.2f}% | Test Loss: {loss_test:.5f}, Test Acc: {test_acc:.2f}%") 


with torch.inference_mode():
    y_blob_pred_final = prediction(modelBlob(X_blob_test))

# 4. Plot data
plt.figure(figsize=(10, 7))
plt.scatter(X_blob_test[:, 0], X_blob_test[:, 1], c=y_blob_pred_final, cmap=plt.cm.RdYlBu)

plt.show()