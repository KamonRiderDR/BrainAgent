""" Data wrapper for LM logits preprocessing. 

"""
import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"

from typing import List, Union
import json
import numpy as np
import re

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModel
from sentence_transformers.models import Pooling
from tqdm.auto import tqdm

from models.lm.model import PubMedBERTEncoder
# from models.lm.config import *

from utils.prompts import *
from utils.args import get_args
from rag.knowledge_base import KnowledgeBase
from rag.rag_hire import HierarchicalRAG
from rag.rag_case import RAGraphDB, RAGraph

FILE_LISTS = []
with open("data/dataset_order.txt", "r") as f:
    for line in f:
        FILE_LISTS.append(line.strip())
f.close()

SRC_DIR = "data/text_v2"
SRC_DIR_TEXT = "save/ra_case"
DST_DIR = "data/logits/lm"
os.makedirs(DST_DIR, exist_ok=True)

DATABASE_PATH = "save/rag/merged.jsonl"

# must process via manual selection 
EXCEPTIONS = [2974, 4423]


def get_data_analysis_text(file_name):
    """ Get analysis text for which used as report for RAGraph.
    Only load in sub-set from refined json file.
    
    Note that we only use `case analysis` and `conclusion` due to limited context length of 
    PubMedBERT. Could load in more contents for different LMs (e.g. Qwen3 embedding)

    Args:
        file_name (str): only `*.json` format for indexing

    Returns:
        results (str): analysis text
    """
    sample = file_name.split(".")[0]
    src_data_file = f"{SRC_DIR}/{file_name}"
    src_text_file = f"{SRC_DIR_TEXT}/{sample}/analysis_refine.json"

    with open(src_data_file, "r", encoding="utf-8") as f:
        json_data = json.loads(f.read())
    f.close()
    with open(src_text_file, "r", encoding="utf-8") as f:
        json_text = json.loads(f.read())
    f.close()

    label = label2GT(json_data["label"], json_data["dataset"])
    dataset = json_data["dataset"]
    task = json_data["task"]
    
    # corner case for invalid json
    if "raw_response" in json_text:
        print(f"Error for LLM generation when dealing with {file_name}")
        raw_response = json_text["raw_response"]
        
        json_patterns_1 = [
            r'```json\s*({.*?})\s*```',
            r'```\s*({.*?})\s*```',
        ]
        for pattern in json_patterns_1:
            json_match = re.search(pattern, raw_response, re.DOTALL)
            if json_match:
                try:
                    json_str = json_match.group(1)
                    json_str = json_str.replace('\n', '').replace('\t', '').replace('\\n', '').replace('\\t', '')
                    extracted_json = json.loads(json_str)
                    break
                except json.JSONDecodeError as e:
                    print(f"JSON decode error with pattern 1: {e}")
                    continue

        json_match = re.search(r'```(?:json)?\s*({.*?})\s*```', raw_response, re.DOTALL)
        if json_match:
            json_text = json.loads(json_match.group(1))
            # update raw file
            with open(src_text_file, "w+", encoding="utf-8") as f:
                f.write(json.dumps(json_text, indent=4))
            f.close()

    analysis = {
        "case analysis":        json_text["case"],
        "conclusion":           json_text["conclusion"]
    }


    results = f"""\
    data modality: fMRI,
    task: {task},
    label: {label},
    dataset source: {dataset},
    analysis: {analysis}
    """

    return results


def save_logits_text_batch(args, model, file_lists):
    """ embed textual reports for cases and save logits as numpy. """
    global FILE_LISTS

    valid_num = 0

    for idx, file in enumerate(file_lists):
        sample = file.split(".")[0]
        raw_data_file = f"{SRC_DIR}/{file}"
        raw_data_file_llm = f"save/ra_case/{sample}/analysis_refine.json"
        
        if os.path.exists(raw_data_file_llm) and os.path.exists(raw_data_file):
            print(f"Start preprocessing logits for {file}")
            dst_path =  f"{DST_DIR}/{sample}.npy"

            # skip bad cases first
            if idx in EXCEPTIONS:
                print(f"[{idx}/{len(FILE_LISTS)}] | Skip bad case {file}")
                continue

            if os.path.exists(dst_path):
                print(f"[{idx}/{len(FILE_LISTS)}] | Already save logits for {file}. skipped")
                valid_num += 1
                continue
            else:
                print(f"[{idx}/{len(FILE_LISTS)}] | Start save logits for {file}")
                analysis = get_data_analysis_text(file)

                logits = model.encode([analysis])
                logits = logits.detach().cpu().numpy()

                np.save(dst_path, logits)
                torch.cuda.empty_cache()
                valid_num += 1
        else:
            print(f"Lack source data for {file}.")

    print(f"Finish preprocessing logits. Valid num: {valid_num} / {len(FILE_LISTS)}")



def _test_ra_graph():
    test_id = "zhongdaxinxiang_61"
    with open(f"{SRC_DIR}/{test_id}.json", "r", encoding="utf-8") as f:
        data_ = json.load(f)
    f.close()
    task = data_["dataset"]

    args = get_args()
    model = PubMedBERTEncoder(args)
    db = RAGraphDB(
            args, 
            dir_report=f"{args.root}/data/cases",
            dir_logits=f"{args.root}/data/logits"
        )

    ra_graph = RAGraph(args, db)

    path_embed_g = f"{args.root}/data/logits/graph/{test_id}.npy"
    path_embed_t = f"{args.root}/data/cases/{test_id}.json"

    with open(path_embed_t, "r", encoding="utf-8") as f:
        data_t = json.load(f)
    f.close()
    content = data_t["report"]
    embed_g = np.load(path_embed_g)


    results = ra_graph.retrieve(embed_g, content, task, top_k=5, encoder=model)
    for result in results:
        print(result)


def _test_rag():
    args = get_args()
    # modify config.json
    # adding:   "word_embedding_dimension": 768,
    kb = KnowledgeBase(args)
    kb.load_data(DATABASE_PATH)

    retriever = HierarchicalRAG(args, kb)

    query = "Analysis shows abnormal volume in subcortical areas."
    task_q = "MDD"
    regions_q = ["41", "42", "43"]

    results = retriever.retrieve(query, task_q, regions_q)
    results_general, results_task = results["general"], results["task"]

    for data in results_general:
        print(data)

    for data in results_task:
        print(data)

if __name__ == "__main__":
    # _test_ra_graph()
    _test_rag()