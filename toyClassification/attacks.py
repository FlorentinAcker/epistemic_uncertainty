#%%
import os
# os.environ["CUDA_LAUNCH_BLOCKING"] = "1"

import torch
import torch.nn as nn
import torch.optim as optim
import models
from torch.utils.data import DataLoader, random_split, TensorDataset
from torchvision import datasets, transforms
import numpy as np
import matplotlib.pyplot as plt


from train import train, evaluate
from methods import *

# %% Load the data
device = torch.device("cuda")

def generate_MNIST_data():

    transform_train = transforms.Compose([
        transforms.RandomRotation(10),
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])

    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])

    train_dataset = datasets.MNIST(
        root="data",
        train=True,
        download=True,
        transform=transform_train
    )

    test_dataset = datasets.MNIST(
        root="data",
        train=False,
        download=True,
        transform=transform_test
    )
    N_test = len(test_dataset)
    test_dataset, poison_dataset = random_split(test_dataset, [int(.8*N_test), N_test - int(.8*N_test)])

    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
    test_loader  = DataLoader(test_dataset,  batch_size=64, shuffle=False)
    poison_loader = DataLoader(poison_dataset, batch_size=1, shuffle=False)

    return train_loader, test_loader, poison_loader

# # %% Train the model that will be used to create poisoned images
# model = models.CNN().to(device)
# criterion = nn.CrossEntropyLoss()
# optimizer = optim.Adam(model.parameters(), lr=1e-3)

# hist = train(model, train_loader, optimizer, criterion, 5, device)
# # %% On cherche un exemple d'image
# data_iter = iter(test_loader)
# inputs, targets = next(data_iter)
# inputs = inputs.to(device); targets = targets.to(device)
# first_image = inputs[0, :, :, :].unsqueeze(0)
# first_image.requires_grad_(True)
# output = model(first_image)
# probs = F.softmax(output, dim=1)
# prob, pred = torch.max(probs).cpu().item(), torch.argmax(probs).cpu().item()

# # %% Descente de gradient sur l'entrée
# poisoned_target = torch.tensor([5]).to(device)

# model.zero_grad()

# logits = model(first_image)
# loss = criterion(logits, poisoned_target)
# loss.backward()
# grad_image = first_image.grad
# #%% 
def probs(model, image):
    return F.softmax(model(image).to(device), dim=1).detach().cpu()
# poisoned_logits = model(first_image - grad_image * 0.1)
# probs(model, first_image), probs(model, first_image - grad_image*0.1)
# %% Faire la boucle
def poison_image(image, poisoned_target, model, eps=3, N=1000):
    neta = eps / N
    model.eval()
    image = image.detach().clone()
    for i in range(N):
        model.zero_grad()
        image.requires_grad_(True)

        logits = model(image)
        loss = nn.CrossEntropyLoss()(logits, poisoned_target)
        loss.backward()

        grad_image = image.grad 

        image = image - neta * grad_image / (torch.linalg.norm(grad_image) + 1e-12)

        image = image.detach()
    return image

# # Poison a whole dataset

# N_poison = len(poison_loader)
# targets = torch.zeros(N_poison, dtype=torch.float64).to(device)
# poisoned_images = torch.zeros((N_poison, 1, 28, 28)).to(device)
# for i, (image, target) in enumerate(poison_loader):
#     image = image.to(device); target = target.to(device)
#     poisoned_target = ( target + 1 ) % 10
#     poisoned_image = poison_image(image, poisoned_target, model, N=250, eps=10)
#     targets[i] = target
#     poisoned_images[i] = poisoned_image
#     if (i % 500) == 0 and i != 0:
#         print(f"epoch {i}/{N_poison} achieved")
    
# # %% Create the dataloader
# poisoned_dataset = TensorDataset(poisoned_images ,targets.long())
# poisoned_loader = DataLoader(poisoned_dataset, batch_size=32, shuffle=False)

# # %%
# acc, nll, ece = evaluate(model.to(device), poisoned_loader, criterion, device)
# # %% Trouver pourquoi ma fonction poison_image ne fonctionne pas 


# image, target = test_dataset[0]
# image = image.to(device)
# p = probs(model, image.unsqueeze(0))
# target = torch.tensor([target+1]).to(device)
# poisoned_image = poison_image(image.unsqueeze(0), target, model, eps=10)
# p_poisoned = probs(model, poisoned_image)

# # %% Test avec le Deep Ensemble et le MC Dropout
# (accs_mean, accs_std), (nlls_mean, nlls_std), (eces_mean, eces_std), (H_tot, H_alea, H_epis) = \
#     mc_dropout_stats(models.CNN,           # ou ta classe CNN avec dropout
#                      train_loader, poisoned_loader,
#                      T=100,
#                      K_runs=5,
#                      n_epochs=5,
#                      lr=1e-3,
#                      device=device)

# (accs_mean, accs_std), (nlls_mean, nlls_std), (eces_mean, eces_std), (H_tot, H_alea, H_epis) = \
#     deep_ensemble_stats(models.CNN,
#                         train_loader, poisoned_loader,
#                         M_members=3,    
#                         K_runs=5,      
#                         n_epochs=2,
#                         lr=1e-3,
#                         device=device)

# # We notice that it performs really poorly on the poisoned dataset.
# # The bayesian estimation is broken.

# # %%
