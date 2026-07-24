""" Load data and dataset split for LLM infer.

"""

import os
import json
import random
import shutil
import glob
from collections import defaultdict

# from torch_geometric.loader import DataLoader
from torch.utils.data import Subset


def load_test_files(test_dir="data/test"):
    """
    
    Args:
        test_dir (str): 测试集基础目录
    
    Returns:
        test_files (set): 测试文件名集合
    """
    test_files = set()
    for dataset_dir in glob.glob(os.path.join(test_dir, "*")):
        if os.path.isdir(dataset_dir):
            for filename in os.listdir(dataset_dir):
                if filename.endswith('.json'):
                    test_files.add(filename)
    return test_files

def split_datasets_random(src_dir="data/text_v2", dst_dir="data/test", test_ratio=0.2):
    """ Spilt text datasets for LLM infer randomly. L * r for each label in dataset.
    
    Args:
        src_dir (str): 源数据目录路径
        dst_dir (str): 测试集输出基础目录
        test_ratio (float):
    """
    
    os.makedirs(dst_dir, exist_ok=True)
    datasets = defaultdict(lambda: defaultdict(list))
    
    for file_name in os.listdir(src_dir):
        if file_name.endswith('.json'):
            file_path = os.path.join(src_dir, file_name)

            dataset = file_name.split('_')[0]
            if dataset == "Rest":
                dataset = "MDD"    # special case for MDD
            with open(file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
                category = data.get('label')
    
    for dataset, categories in datasets.items():
        print(f"处理数据集: {dataset}")

        dataset_dst_dir = os.path.join(dst_dir, dataset)
        os.makedirs(dataset_dst_dir, exist_ok=True)
        
        for category, files in categories.items():
            test_size = max(1, int(len(files) * test_ratio))
            test_files = random.sample(files, test_size)
            print(f"  类别 '{category}': 总计 {len(files)} 个文件, 测试集 {len(test_files)} 个文件")

            for file_name in test_files:
                src_path = os.path.join(src_dir, file_name)
                dst_path = os.path.join(dataset_dst_dir, file_name)
                shutil.copy2(src_path, dst_path)

        print(f"\t数据集 {dataset} 的测试集已保存至: {dataset_dst_dir}")

def split_datasets_train_test(
        src_dir="data/text_v2", 
        test_dst_dir="data/test", 
        train_dst_dir="data/train", 
        test_ratio=0.2
    ):
    """
    按数据集和类别划分训练集和测试集
    
    Args:
        src_dir (str): 源数据目录路径
        test_dst_dir (str): 测试集输出基础目录
        train_dst_dir (str): 训练集输出基础目录
        test_ratio (float): 测试集比例，默认为0.2 (20%)
    """
    
    os.makedirs(test_dst_dir, exist_ok=True)
    os.makedirs(train_dst_dir, exist_ok=True)    
    datasets = defaultdict(lambda: defaultdict(list))
    
    for filename in os.listdir(src_dir):
        if filename.endswith('.json'):
            file_path = os.path.join(src_dir, filename)
            
            dataset_name = filename.split('_')[0]
            if dataset_name == "Rest":
                dataset_name = "MDD"    # special case for MDD
            
            try:
                with open(file_path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    category = data["label"]

                    if category is not None:
                        datasets[dataset_name][category].append((filename, file_path))
                    else:
                        print(f"警告: 文件 {filename} 中未找到标签信息")
            except Exception as e:
                print(f"警告: 读取文件 {filename} 时出错: {e}")
    
    total_train_files = 0
    total_test_files = 0
    
    for dataset_name, categories in datasets.items():
        print(f"\n处理数据集: {dataset_name}")
        dataset_test_dir = os.path.join(test_dst_dir, dataset_name)
        dataset_train_dir = os.path.join(train_dst_dir, dataset_name)
        os.makedirs(dataset_test_dir, exist_ok=True)
        os.makedirs(dataset_train_dir, exist_ok=True)
        
        dataset_train_count = 0
        dataset_test_count = 0
        
        for category, files in categories.items():
            test_size = max(1, int(len(files) * test_ratio))  
            test_files = random.sample(files, test_size)
            train_files = [f for f in files if f not in test_files]
            
            print(f"  类别 '{category}': 总计 {len(files)} 个文件, 训练集 {len(train_files)} 个文件, 测试集 {len(test_files)} 个文件")
            
            for filename, file_path in test_files:
                dst_path = os.path.join(dataset_test_dir, filename)
                shutil.copy2(file_path, dst_path)
            for filename, file_path in train_files:
                dst_path = os.path.join(dataset_train_dir, filename)
                shutil.copy2(file_path, dst_path)

            dataset_train_count += len(train_files)
            dataset_test_count += len(test_files)

        print(f"\t数据集 {dataset_name}: 训练集 {dataset_train_count} 个文件, 测试集 {dataset_test_count} 个文件")
        print(f"\t\t测试集已保存至: {dataset_test_dir}")
        print(f"\t\t训练集已保存至: {dataset_train_dir}")
        
        total_train_files += dataset_train_count
        total_test_files += dataset_test_count

    print(f"\n总计: 训练集 {total_train_files} 个文件, 测试集 {total_test_files} 个文件")



if __name__ == "__main__":
    random.seed(42)
    split_datasets_train_test(
        src_dir="../data/text_v2", 
        test_dst_dir="../data/test", 
        train_dst_dir="../data/train", 
        test_ratio=0.2
    )