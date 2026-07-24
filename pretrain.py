""" NOTE: Entrance for GFM pretraining.

Implementation for GFM pretraining and finetuning for brain network retrieve. 
References from BrainGFM, GMAE and MAE. With MAE + GraphCL as pretraining methods.
Use PyG dataset interface just for test.

Functions:
    >>> pretrain(args): 
    >>> finetune(args):
    
    ----------------------------------------------------------
    >>> run(args) (for ./models/model_gfm.py)
    >>> run_old(args) (for ./models/GMAE.py, deprecated)

"""

from ast import main
from copy import deepcopy
import os
from json import decoder
import argparse
import numpy as np

from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.loader import DataLoader
from torch_geometric.datasets import TUDataset, ZINC
from torch_geometric.data import download_url, extract_zip
import torch_geometric.io.fs as fs

from utils.args import *
from utils.load_data import *
from utils.utils_tools import *
from utils_data.load_data import *
from utils_data.dataloader import DataLoader as myDataLoader
from utils_data.utils import *

# from models.pretrain.GMAE import GraphMAE
# from models.pretrain.classifier import GraphClassifier
from models.pretrain.model_gfm import GFM, GFM4Classification


device_id = 1
pe_channels = 16
hidden_channels = 256
mask_ratio = 0.7
pe_type = "rwse"
decoder_pe_trainable = True
ckpt_path = f"../ckpt/mae_{device_id}.pth"
device = torch.device(f'cuda:{device_id}' if torch.cuda.is_available() else 'cpu')

DEVICE = ""



def pretrain(args, dataset, loader):
    """ Return best epoch and ckpt"""
    global DEVICE
    DEVICE = torch.device(f"cuda:{args.device}" if torch.cuda.is_available() else "cpu")

    min_loss = 1e9
    ckpt = None
    best_epoch = 0

    print("Pretraining GFM...")
    model = GFM(
        in_channels=dataset.num_features,
        hidden_channels=args.hidden_dim,
        decoder_dim=args.decoder_dim,
        pe_type=pe_type
    ).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=5e-4, weight_decay=1e-4)

    for epoch in range(args.pretrain_epochs):
        total_loss = 0
        model.train()
        for data in loader:
            data.to(DEVICE)
            optimizer.zero_grad()

            outputs = model.pretrain(data)
            loss = outputs["loss"]

            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        if epoch % args.print_interval == 0:
            print(f'{get_current_time()} | Epoch {epoch:03d} | Loss: {total_loss/len(loader):.4f}')
        if total_loss < min_loss:
            min_loss = total_loss
            best_epoch = epoch
            ckpt = deepcopy(model.state_dict())

        torch.save(ckpt, f'{args.root}/ckpt/pretrain_gfm.pth')
        torch.cuda.empty_cache()

    return best_epoch, ckpt


def finetune(args, dataset, train_loader, valid_loader, test_loader, ckpt):
    print("Finetuning GFM Classifier...")
    best_acc = 0.
    best_epoch = 0
    
    GFM_ = GFM(
        in_channels=dataset.num_features,
        hidden_channels=args.hidden_dim,
        decoder_dim=args.decoder_dim,
        pe_type=pe_type
    ).to(device)
    GFM_.load_state_dict(ckpt)
    
    model = GFM4Classification(
        pretrained=GFM_,
        num_classes=dataset.num_classes,
        freeze=True,
        pooling="mean"
    ).to(device)
    optimizer = torch.optim.Adam(model.classifier.parameters(), lr=1e-4, weight_decay=1e-4)

    for epoch in range(args.finetune_epochs):
        total_loss = 0
        model.train()
        for data in train_loader:
            data.to(device)
            optimizer.zero_grad()

            logits = model(data)
            loss = F.cross_entropy(logits, data.y)

            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        valid_acc = test(model, valid_loader)
        test_acc = test(model, test_loader)
        if valid_acc > best_acc:
            best_acc = test_acc
            best_epoch = epoch
        if epoch % args.print_interval == 0:
            print(
                f'{get_current_time()}\tEpoch {epoch:03d} | ',
                f'Train Loss: {total_loss/len(train_loader):.4f} | ',
                f'Valid Acc: {valid_acc:.4f} | ',
                f'Test Acc: {test_acc:.4f}'
            )

    return best_acc, best_epoch


@torch.no_grad()
def test(model, loader):
    model.eval()
    correct = 0
    total = 0
    for data in loader:
        data.to(device)
        logits = model(data)
        pred = logits.argmax(dim=1)
        correct += (pred == data.y).sum().item()
        total += data.y.size(0)
    acc = correct / total
    return acc


# For TUDataset only
def run(args):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    dataset_name = "PROTEINS"
    dataset = TUDataset(root='./data/graph/TU/', name=dataset_name)
    batch_size = 128

    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    ckpt_epoch, ckpt = pretrain(args, dataset, dataloader)

    val_ratio = 0.1
    labels = np.array([data.y.item() for data in dataset])
    skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=args.seed)
    results = []
    for fold, (train_val_idx, test_idx) in enumerate(skf.split(np.zeros(len(dataset)), labels)):
        print(f"\n{'='*20} Fold {fold+1}/10 {'='*20}")

        train_val_labels = labels[train_val_idx]
        sss = StratifiedKFold(n_splits=int(1/val_ratio), shuffle=True, random_state=args.seed)
        train_idx, val_idx = next(sss.split(train_val_idx, train_val_labels))
        train_idx = train_val_idx[train_idx]
        val_idx   = train_val_idx[val_idx]

        train_loader, val_loader, test_loader = get_train_val_test_loaders(
            dataset, train_idx, val_idx, test_idx, batch_size
        )
        
        best_acc, _ = finetune(args, dataset, train_loader, val_loader, test_loader, ckpt)
        results.append(best_acc)
    
    print("=" * 50)
    print("{}\tmean: {:.4f}\tstd: {:.4f}".format(dataset_name, np.mean(results) *100, np.std(results) * 100))


def save_logits_graph(args):
    """ Save"""

    global DEVICE
    DEVICE = torch.device(f"cuda:{args.device}" if torch.cuda.is_available() else "cpu")
    dst_dir = f"{args.root}/data/logits/graph"
    os.makedirs(dst_dir, exist_ok=True)

    dataset = BrainAgentDataset(root="/home/dongrui/code/RABrain/dataset/agent_pretrain", args=args)
    dataloader = myDataLoader(dataset, batch_size=1, shuffle=False)

    ckpt = torch.load(f"{args.root}/ckpt/pretrain_gfm.pth")
    GFM_ = GFM(
        in_channels=dataset.num_features,
        hidden_channels=args.hidden_dim,
        decoder_dim=args.decoder_dim,
        pe_type=pe_type
    ).to(DEVICE)
    GFM_.load_state_dict(ckpt)

    for idx, data in enumerate(dataloader):
        data.to(DEVICE)
        logits = GFM_(data)
        logits = logits.detach().cpu().numpy()

        id = data.category.detach().cpu().numpy()
        data_dict = decide_dataset_info_via_id(id)
        dataset_name = data_dict["dataset"]
        dst_file_path = f"{dst_dir}/{dataset_name}_{idx}.npy"

        if not os.path.exists(f"{args.root}/data/text_v2/{dataset_name}_{idx}.json"):
            print("SHIT")
            print(f"{args.root}/data/text_v2/{dataset_name}_{idx}.json")
            return
        else:
            np.save(dst_file_path, logits)
            print(f"Saved {dataset_name}_{idx}.npy to {dst_file_path}.")


if __name__ == "__main__":
    args = get_args()
    # setup_seed(args.seed)
    # dataset = BrainAgentDataset(root="/home/dongrui/code/RABrain/dataset/agent_pretrain", args=args)
    # dataloader = myDataLoader(dataset, batch_size=args.batch_size, shuffle=True)
    # best_epoch, ckpt = pretrain(args, dataset, dataloader)
    # print(f"Best epoch is: {best_epoch}")
    save_logits_graph(args)