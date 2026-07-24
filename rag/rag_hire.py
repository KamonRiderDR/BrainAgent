""" Hierarchical RAG for general knowledge retrieval. (textual format)

"""


from ast import arg
from typing import List, Dict, Any, Optional, Tuple, Union
import numpy as np
import faiss
from collections import defaultdict
import logging

from rag.knowledge_data import *
from rag.knowledge_base import KnowledgeBase


class HierarchicalRAG:
    def __init__(self, args, knowledge_base: KnowledgeBase):
        self.args = args
        self.knowledge_base = knowledge_base
        self.threshold = self.args.threshold_recall

    def _calculate_iou(self, regions_query, regions_key):
        set_q, set_k = set(regions_query), set(regions_key)

        if not set_k and not set_q:
            return 0.0

        intersection = len(set_q.intersection(set_k))
        union = len(set_q.union(set_k))

        return intersection / union if union != 0 else 0.0

    def retrieve(
        self, 
        query: str, 
        task_q: str,
        regions_q,
        k: int=10,
    ):
        """ Hierarchical RAG for retrieving knowledge points.
        First use k-v to retrieve candidate indices for given query then use RAG.

        Args:
        
        Returns:
            results (list): list of retrieved knowledge points (KnowledgeMetaData)
        
        """
        task_q = task_q
        candidates_indices_task, candidates_indices_general = [], []

        # For general knowledge, here we search the whole database and get indexes.
        candidates_indices_general = self.kv_retrieve(query, "general", regions_q)
        candidates_indices_task = self.kv_retrieve(query, task_q, regions_q)


        results_general = self.rag_retrieve(query, task_q, candidates_indices_general, top_k=k)
        results_task = self.rag_retrieve(query, task_q, candidates_indices_task, top_k=k)

        return {
            "general": results_general,
            "task": results_task
        }

    def kv_retrieve(
        self, 
        query: str, 
        task_q: str,
        regions_q
    ):
        """ Retrieve knowledge points for a given query. (task, regions)
        
        Returns:
            candidates_indices (list): indices of candidates
        """
        assert task_q in ["MDD", "ADHD", "ASD", "gender", "general"]

        candidates_indices = []
        task_candidates = self.knowledge_base.task_index[task_q]
        
        # for general task, directly return all the indices
        if task_q == "general":
            return task_candidates

        for idx in task_candidates:
            knowledge_point = self.knowledge_base.data_store[idx]
            regions_k = knowledge_point["regions"]

            iou = self._calculate_iou(regions_q, regions_k)
            if iou > self.threshold:
                candidates_indices.append(idx)

        if not candidates_indices:
            return []
        return candidates_indices

    def rag_retrieve(
        self,
        query: str,
        task_q: str,
        candidates_indices,
        top_k: int=10
    ):
        """
        
        Args:
            query (str): query text
            task_q (str): task name
            candidates_indices (list): indices of candidates
            top_k (int): number of top-k results to return
        
        Returns:
            results (list): list of retrieved knowledge points (KnowledgeMetaData)
        
        """

        emb_q = self.knowledge_base.get_embeddings(query)
        candidate_embeddings = self.knowledge_base.embeddings[candidates_indices]
        if candidate_embeddings.ndim > 2:
            candidate_embeddings = candidate_embeddings.reshape(candidate_embeddings.shape[0], -1)
        if emb_q.ndim > 2:
            emb_q = emb_q.reshape(1, -1)

        # q: [1, D], k_s: [N, D] => sim: [1, N]
        # print(emb_q.shape)
        # print(candidate_embeddings.shape)
        scores = np.dot(emb_q, candidate_embeddings.T).flatten()
        top_k_indices = np.argsort(scores)[-top_k:][::-1]

        results = []
        for idx in top_k_indices:
            global_idx = candidates_indices[idx]
            knowledge_point = self.knowledge_base.data_store[global_idx]
            knowledge_point["score"] = scores[idx]
            results.append(knowledge_point)

        return results