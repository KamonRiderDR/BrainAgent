""" Wrapper for data loading and pre-processing.

Construct dataset for further operations. Focus on `pyg` graph data. brain graph dataset loading. 
Preprocess pyg data by adding new components below:
    - src_file_path: the only mark connecting `pyg` data and all the textual information.
    - logits_t: saving logits from LM.
    - logits_g: saving logits from GFM.

MARK: Here we load in sub dataset after loading in pretraining dataset. 
The only way to indexing graphical dataset and textual info in via `src_file_path`.
A stupid method while it works.

"""

from matplotlib import category
import argparse
import os
import numpy as np
import json
from itertools import product
import time
from copy import deepcopy
import subprocess

import torch

from utils.prompts import label2GT
from utils_data.dataloader import DataLoader as myDataLoader
from utils_data.utils import *
from utils_data.load_data import *

from utils.args import *
from utils.utils_analysis import *
from utils.utils_tools import *


DATASET_INTERVAL_AGENT = {
    "zhongdaxinxiang":  [0, 519],
    "ADHD":             [520, 1457],
    "HCP":              [1458, 2496],
    "ABIDE":            [2497, 3114],
    "MDD":              [3115, 5279]
}

# Graph textualization functions.
# Only use simple graph compression from token level.
def graph2txt(data):
    """ Return pyg format data into text format.
    v2.0: Use (src, dst, val) triplet tuples.

    Args: PyG Data

    Returns: graph text information str
    """
    edge_index, fc_x = data.edge_index, data.x
    graph_info = graph_compress_vanilla(edge_index, fc_x)

    graph_info = "".join(graph_info)

    return graph_info

def graph_compress_vanilla(edge_index, x):
    ''' NO COMPRESSION.
        Add descend sort for (src, dst, val) triplet tuples according to `val`.
        
        Return: graph_info(list(str))
    '''
    
    print("Begin edge collection.")
    graph_info = []
    edge_weighted = []
    id = 0
    for edge in edge_index.t(): 
        if edge[0] < edge[1] and x[edge[0]][edge[1]] != 0:
            src, dst = edge[0].item(), edge[1].item()
            edge_attr = x[edge[0]][edge[1]].detach().cpu().item()
            edge_weighted.append((src, dst, edge_attr))
    edge_weighted.sort(key=lambda x: x[2], reverse=True)

    for src, dst, edge_attr in edge_weighted:
        graph_info.append(
            "({}, {}, {:.3f})\n".format(
            src, dst, edge_attr
            ))
        id += 1
    print("End edge collection, {} in total".format(id))
    return graph_info

def graph_compress(edge_index, x):
    ''' compression method for vanilla graph:
            i1: (j1, val1) | (j2, val2)...
            i2: (j1, val1) | (j2, val2)...
        
        Return: str graph info 
    '''

    print("Begin edge collection.")
    adj_list = {}
    id = 0
    for edge in edge_index.t():
        if edge[0] <= edge[1] and x[edge[0]][edge[1]] != 0:
            src, dst = edge[0].item(), edge[1].item()
            edge_attr = x[edge[0]][edge[1]].detach().cpu().item()
            
            # for undirected graph
            if src not in adj_list:
                adj_list[src] = []
            if dst not in adj_list:
                adj_list[dst] = []
                
            adj_list[src].append((dst, edge_attr))
            if src != dst:  # avoid self-loop
                adj_list[dst].append((src, edge_attr))
            id += 1

    sorted_nodes = sorted(adj_list.items(), key=lambda x: len(x[1]), reverse=True)

    graph_info = []
    for node_id, neighbors in sorted_nodes:
        if neighbors:
            neigh_str = []
            for dst, edge_attr in neighbors:
                neigh_str.append("({}, {:.2f})".format(dst, edge_attr))
            neigh_str = " | ".join(neigh_str)
            graph_info.append("{}: {}\n".format(node_id, neigh_str))
    print("End edge collection, {} in total".format(id))

    return graph_info

def graph2txt_llm(args):
    """ Convert raw graph (pyg) into text and store."""

    device = torch.device('cuda:{}'.format(args.device) if torch.cuda.is_available() else 'cpu')
    dataset = BrainAgentDataset(root="/home/dongrui/RABrain/dataset/agent_pretrain", args=args)
    dataloader = myDataLoader(dataset, batch_size=1, shuffle=False)

    total_length = 0
    for idx, data in enumerate(dataset):
        y = data.y.detach().cpu().numpy()
        id = data.category.detach().cpu().numpy()
        data_dict = decide_dataset_info_via_id(id)
        x_json = graph2txt(data)
        dataset_, task, label_1, label_2 =  data_dict["dataset"], \
                                            data_dict["task"], \
                                            data_dict["label"][0], \
                                            data_dict["label"][1]
        total_length += len(x_json)
        output_path = f"{args.root}/data/text_vanilla/{dataset_}_{idx}.json"
        with open(output_path, "w+", encoding="utf-8") as f:
            json.dump({
                "dataset":      dataset_,
                "task":         task,
                "label_1":      label_1,
                "label_2":      label_2,
                "graph_info":   x_json, 
                "label":        int(y)
            }, f, indent=4)
            f.close()

    print("Average length: {}".format(total_length / len(dataset)))


def graph_to_analysis(args):
    """ Graph feature analysis and storage (as .csv). """

    analysis_graph_path = "./data/statistics/analysis_graph.csv"
    analysis_medical_path = "./data/statistics/analysis_medical.csv"
    dataset = BrainAgentDataset(root="/home/dongrui/RABrain/dataset/agent_pretrain", args=args)
    for idx, data in enumerate(dataset):
        y = data.y.detach().cpu().numpy()
        id = data.category.detach().cpu().numpy()
        data_dict = decide_dataset_info_via_id(id)
        dataset_, task, label_1, label_2 =  data_dict["dataset"], \
                                            data_dict["task"], \
                                            data_dict["label"][0], \
                                            data_dict["label"][1]
        src_file_path = f"{args.root}/data/text_v2/{dataset_}_{idx}.json"

        if os.path.exists(src_file_path):
            print(f"File match for {src_file_path}")
        else:
            print(f"File not found for {src_file_path}")
            return

        results_graph = get_graph_analysis_metrics(data)
        results_medical = get_medical_analysis_metrics(data)
        results_graph["src_file_path"] = src_file_path
        results_medical["src_file_path"] = src_file_path

        save_as_csv(args, analysis_graph_path, results_graph)
        save_as_csv(args, analysis_medical_path, results_medical)


def save_cases(args):
    """ Preprocess and save case reports for RAGraph. (as json) """

    dir_src = "./data/text_v2"
    dir_dst = "./data/cases/"
    dir_reports = "./save/ra_case"

    file_lists = set()
    with open("./data/dataset_order.txt", "r") as f:
        for line in f:
            file_lists.add(line.strip())
    f.close()
    
    for idx, file in enumerate(os.listdir(dir_src)):
        id = file.split(".")[0]
        if file not in file_lists:
            print(f"File not found for {file}")
            continue
        else:
            print(f"File match for {file}")

            path_raw = os.path.join(dir_src, file)
            with open(path_raw, "r", encoding="utf-8") as f:
                data_raw = json.load(f)
            f.close()
            path_report = f"{dir_reports}/{id}/analysis_refine.json"
            with open(path_report, "r", encoding="utf-8") as f:
                data_report = json.load(f)
            f.close()
            
            analysis, report = data_report["case"], data_report["conclusion"]
            report = f"""\
            case analysis: {analysis}\n\
            conclusion: {report}
            """

            label = label2GT(data_raw["label"], data_raw["dataset"])
            data_ = {
                "dataset": data_raw["dataset"],
                "task": data_raw["task"],
                "label": label,
                "report": report,
            }

            path_dst = f"{dir_dst}/{id}.json"
            with open(path_dst, "w+", encoding="utf-8") as f:
                json.dump(data_, f, indent=4)
            f.close()
            print("Saved {}".format(path_dst))


def _check_text_order():
    """Check if data path from Dataset is corresponding to data path from llm."""

    src_root = "./data/text_vanilla"    # dataset from BrainAgentDataset
    dst_root = "./data/text_v2"         # dataset from LLM

    for idx, file in enumerate(os.listdir(src_root)):
        file_path = os.path.join(dst_root, file)
        if not os.path.exists(file_path):
            print("{} is not found".format(file_path))

def _check_sub_dataset_available():
    """Check if we can correctly load sub-dataset from pretrain dataset."""

    args = get_args()
    device = torch.device('cuda:{}'.format(args.device) if torch.cuda.is_available() else 'cpu')
    dataset = BrainAgentDataset(root="/home/dongrui/RABrain/dataset/agent_pretrain", args=args)
    
    for key, value in DATASET_INTERVAL_AGENT.items():
        print(key)
        start, end = value[0], value[1]
        sub_dataset = dataset[start: end]
        sub_loader = DataLoader(sub_dataset, batch_size=args.batch_size, shuffle=False)
        print(sub_loader)
        for idx, data in enumerate(sub_dataset):
            id = data.category.detach().cpu().numpy()
            data_dict = decide_dataset_info_via_id(id)
            dataset_name = data_dict["dataset"] if "MDD" not in data_dict["dataset"] else "MDD"
            if key != dataset_name:
                print(f"ERROR in dataset {key}, and {dataset_name}")

if __name__ == '__main__':
    args = get_args()
    save_cases(args)
