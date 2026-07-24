from fastapi.datastructures import Default
import pandas as pd
import logging
from itertools import product
import os
import numpy as np
import random
import json
from collections import defaultdict

import torch


def load_dataset_param_json(args):
    """load setting from json file. 

    Returns:
        dict: for each dataset.
    """
    
    json_path = os.path.join(args.root, "config", "{}.json".format(args.dataset))
    with open(json_path, 'r') as f:
        dicts = json.load(f)
        for dict in dicts:
            if dict["dataset"] == args.dataset:
                f.close()
                return dict
    f.close()
    print("unknown dataset type: ", args.dataset)
    return {}
    # raise NameError("unknown dataset type: ", args.dataset)

def grid_search(args, param_names, params, function):
    """Grid search interface. 

    Args:
        param_names [list(str)]: name of all the hyper-parameters in `list` format.
            [name1, name2, ...]
        params [list(list)]: values of all hyper-parameters in `list` format
            [
                [val_11, val_12, val_13, ...],
                [val_21, val_22, val_23, ...],
            ]
    Return:
    """
    for upd_param in product(*params):
        print("Current parameter sets is :{}".format(upd_param))
        #* update args
        for idx, val in enumerate(upd_param):
            print(idx, val)
            setattr(args, param_names[idx], upd_param[idx]) 
        function(args)

def setup_logging(file_name):
    logger = logging.getLogger("ExperimentLogger")
    logger.setLevel(logging.INFO)  # 设置日志级别为 INFO

    file_handler = logging.FileHandler(file_name)
    file_handler.setLevel(logging.INFO)

    formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    file_handler.setFormatter(formatter)

    if logger.handlers:
        logger.handlers.clear()
    logger.addHandler(file_handler)
    return logger


def logging_result(args: None, result_dict: dict, result_path: str) -> None:

    logger = logging.getLogger("ExperimentLogger")
    logger.setLevel(logging.INFO)  # 设置日志级别为 INFO

    file_handler = logging.FileHandler(result_path)
    file_handler.setLevel(logging.INFO)

    formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    file_handler.setFormatter(formatter)

    if logger.handlers:
        logger.handlers.clear()
    logger.addHandler(file_handler)

    logger.info("=" * 20)
    for key, value in result_dict.items():
        logger.info(f"{key}: {value}")

    logger.removeHandler(file_handler)


def save_as_csv(args, csv_file:str, save_results:dict=None):

    df = pd.DataFrame([save_results])

    if os.path.isfile(csv_file):
        existing_df = pd.read_csv(csv_file)
        df = pd.concat([existing_df, df], ignore_index=True)
    
    # 保存到 CSV 文件
    df.to_csv(csv_file, index=False)

def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)

def json_to_jsonl(src_path: str, dst_path: str=None):
    """ Preprocess function for raw RAG data.

    save .json file into .jsonl file
    """

    with open(src_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    f.close()

    datas_ = []
    for data_ in data["datas"]:
        if "general" in data_["task"] or "General" in data_["task"]:
            data_["task"] = "general"
        
        data_ = {
            "task":         data_["task"],
            "regions":      data_["regions"],
            "keywords":     data_["keywords"],
            "content":      data_["content"]
        }
        datas_.append(data_)

    dst_path = src_path.replace(".json", ".jsonl") if dst_path is None else dst_path
    with open(dst_path, 'w', encoding='utf-8') as f:
        for data_ in datas_:
            f.write(json.dumps(data_, ensure_ascii=False) + "\n")
    f.close()

def merge_jsonl(root_path, dst_path: str=None):
    """ Preprocess function for raw RAG data.
    
    merge all jsonl files into one jsonl file.
    """
    dst_path = os.path.join(root_path, "merged.jsonl") if dst_path is None else dst_path
    files_ = [f for f in os.listdir(root_path) if f.endswith(".jsonl")]
    
    datas_ = defaultdict(list)
    for file in files_:
        file_path = os.path.join(root_path, file)
        with open(file_path, 'r', encoding='utf-8') as f:
            for line in f:
                # line = line.strip()
                # print(line)
                data_ = json.loads(line)
                task = data_["task"]
                print(task)
                assert task in ["ADHD", "MDD", "ASD", "gender", "general"]
                datas_[task].append(data_)
        f.close()
    for key, datas in datas_.items():
        print(f"For {key}, we have {len(datas)} samples in total.")

    with open(dst_path, 'w', encoding='utf-8') as f:
        for key, datas in datas_.items():
            for data in datas:
                f.write(json.dumps(data, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    root = "/home/dongrui/code/RABrain/save/rag/"
    for file in os.listdir(root):
        if file.endswith(".json"):
            json_to_jsonl(os.path.join(root, file))
    merge_jsonl(root)
