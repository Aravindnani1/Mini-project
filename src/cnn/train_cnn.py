import torch
import torch.nn as nn
import torch.optim as optim
import torch.utils.data
from torch.optim.lr_scheduler import StepLR
import time
import numpy as np


def create_loss_and_optimizer(
    net,
    learning_rate=0.01,
    device=None,
    class_weights=None,
    optimizer_name='adam',
    weight_decay=5e-4
):
    """
    Creates the loss function and optimizer of the network.
    :param net: The network object
    :param learning_rate: The initial learning rate
    :returns: The loss function and the optimizer
    """
    if class_weights is not None:
        weight_tensor = torch.tensor(class_weights, dtype=torch.float32, device=device)
    else:
        weight_tensor = None
    loss = nn.CrossEntropyLoss(weight=weight_tensor)

    opt_name = optimizer_name.lower()
    if opt_name == 'adamw':
        optimizer = optim.AdamW(net.parameters(), lr=learning_rate, weight_decay=weight_decay)
    elif opt_name == 'adam':
        optimizer = optim.Adam(net.parameters(), lr=learning_rate, weight_decay=weight_decay)
    else:
        optimizer = optim.SGD(net.parameters(), lr=learning_rate, momentum=0.99, weight_decay=weight_decay)
    return loss, optimizer


def train_net(
    net,
    train_set,
    n_epochs,
    learning_rate,
    batch_size,
    optimizer_name='adam',
    class_weights=None,
    weight_decay=5e-4,
    scheduler_step=10,
    scheduler_gamma=0.9
):
    """
    Training of the CNN
    :param net: The CNN object
    :param train_set: The training part of the dataset
    :param n_epochs: The number of epochs of the experiment
    :param learning_rate: The initial learning rate
    :param batch_size: The batch size of the SGD
    :returns: The epoch loss (vector) and the epoch accuracy (vector)
    """
    use_cuda = torch.cuda.is_available()
    train_loader = torch.utils.data.DataLoader(
        train_set,
        batch_size=batch_size,
        shuffle=True,
        pin_memory=use_cuda
    )
    device = torch.device('cuda' if use_cuda else 'cpu')
    net = net.to(device)
    criterion, optimizer = create_loss_and_optimizer(
        net,
        learning_rate,
        device=device,
        class_weights=class_weights,
        optimizer_name=optimizer_name,
        weight_decay=weight_decay
    )
    scheduler = StepLR(optimizer, step_size=scheduler_step, gamma=scheduler_gamma)
    n_batches = len(train_loader)
    epoch_loss = []
    epoch_accuracy = []

    for epoch in range(n_epochs):

        total_running_loss = 0.0
        training_start_time = time.time()
        c = 0
        total_predicted = []
        total_labels = []

        for i, (inputs, labels) in enumerate(train_loader):
            # get the inputs
            inputs = inputs.to(device)
            labels = labels.to(device).long()

            # zero the parameter gradients
            optimizer.zero_grad()

            # forward + backward + optimize
            outputs = net(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            _, predicted = torch.max(outputs.data, 1)

            # convert tensors to numpy for accumulation and comparison
            if hasattr(predicted, 'cpu'):
                pred_np = predicted.cpu().numpy()
            else:
                pred_np = np.array(predicted)

            if hasattr(labels, 'cpu'):
                labels_np = labels.cpu().numpy()
            else:
                labels_np = np.array(labels)

            total_labels.extend(labels_np.tolist())
            total_predicted.extend(pred_np.tolist())

            # always accumulate loss; c will be number of batches
            total_running_loss += loss.item()
            c += 1
            # optional per-batch logging hook could go here

        epoch_predictions = int((np.array(total_predicted) == np.array(total_labels)).sum())
        acc = epoch_predictions / len(total_predicted) if len(total_predicted) > 0 else 0.0
        avg_loss = (total_running_loss / c) if c > 0 else 0.0
        print('---------- Epoch %d Loss: %.3f Accuracy: %.3f Time: %.3f----------' % (
            epoch + 1, avg_loss, acc,
            time.time() - training_start_time))
        epoch_accuracy.append(acc)
        epoch_loss.append(avg_loss)
        scheduler.step()

    print('Finished Training')

    return epoch_loss, epoch_accuracy

