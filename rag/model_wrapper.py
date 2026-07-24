""" Replace RAG function tools demo. Use this new interface.

"""

import os
from typing import List
import numpy as np
import json

from rag.knowledge_base import KnowledgeBase
from rag.rag_hire import HierarchicalRAG
from rag.rag_case import RAGraphDB, RAGraph


_DATASET_TO_TASK = {
    "MDD":              "MDD",
    "ABIDE":            "ASD",
    "zhongdaxinxiang":  "MDD",
    "ADHD":             "ADHD",
    "HCP":              "gender",
    "Rest_Meta_MDD":    "MDD"
}



def retrieve_knowledge(
    args, 
    query: str,
    task_q: str,
    regions_q: List[str],
    retriever: HierarchicalRAG,
    top_k: int=5
):
    """
    
    Returns:
        List (str)
    """
    
    task_q = _DATASET_TO_TASK[task_q]
    
    results = retriever.retrieve(query, task_q, regions_q, top_k)
    data_general = [data["content"] for data in results["general"]]
    data_task = [data["content"] for data in results["task"]]

    return data_task + data_general

# from rag.rag_case import RAGraphDB, RAGraph


def retrieve_case(
    args,
    query_g,
    query_t,
    task: str,
    retriever: RAGraph,
    top_k: int=5,
    encoder=None
):
    """
    
    Args:
        query_g: str.
            (For unknown data, use idx and load in logits here)

        query_t: str
        task: str
        retriever: RAGraph retriever, load in once
        encoder: default as PubmedBERT
    
    Returns:
        List (str)
    """
    
    path_g = f"{args.root}/data/logits/graph/{query_g}.npy"
    if not os.path.exists(path_g):
        print(f"Error for indexing {query_g}")
        return []

    embed_g = np.load(path_g)
    results = retriever.retrieve(embed_g, query_t, task, top_k=top_k, encoder=encoder)

    # FIXME
    # add score as certainty score
    # data_ = [data["content"] for data in results if data["id"] != query_g]
    data_ = []
    for data in results:
        if data["id"] != query_g:
            record = json.dumps({
                "similarity score": round(float(data["score"]), 3),
                "content": data["content"],
            }, ensure_ascii=False)
            data_.append(record)

    return data_



FUNCTION_TOOLS = {
    "retrieve_knowledge": retrieve_knowledge,
    "retrieve_case": retrieve_case
}

