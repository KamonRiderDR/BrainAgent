
import os
from dataclasses import dataclass, field, asdict
import numpy as np
from typing import List, Dict, Any, Tuple
import json

import torch
import faiss
from sentence_transformers import SentenceTransformer, models
from sentence_transformers.models import Pooling


from rag.knowledge_data import KnowledgeMetaData


class KnowledgeBase:
    """ KnowledgeBase class which wraps meta knowledge point from knowledge_data.
    
    """
    def __init__(self, args):
        
        self.args = args
        self.data_store: List[KnowledgeMetaData] = []
        self.index = None                                       # faiss index
        self.embeddings = None                                  # load in text embeddings

        self.force_update = False                               # use cache to accelerate
        self.cache_path = \
                f"{args.root}/data/KB/logits/data.npy"          # fixed path for database
        self.model_name = \
                f"{args.root}/ckpt/{args.lm_type}"              # model type


        # FIXME
        # For older version transformers models, add pooling layer manually.
        transformer = models.Transformer(self.model_name)
        pooling = Pooling(
            transformer.get_word_embedding_dimension(),
            pooling_mode_mean_tokens=True
        )
        self.encoder = SentenceTransformer(modules=[transformer, pooling])
        # self.encoder = SentenceTransformer(self.model_name)          # Load each time?

        # inverse index for task: {task: [indexes in data_store]}
        self.task_index: Dict[str, List[str]] = {}


    def load_data(self, src_path: str):
        """Load raw knowledge data and construct following indexes.
        
        Here we set `src_path` as jsonl file. Do not embeddings now.
        """
        idx = 0
        texts = []
        with open(src_path, 'r', encoding='utf-8') as f:
            for line in f:
                if not line.strip(): continue
                idx += 1 
                data_ = json.loads(line)
                data_["id"] = str(idx)
                self.data_store.append(KnowledgeMetaData(**data_))
                texts.append(data_["content"])
        f.close()
        
        # load in cache logits
        if os.path.exists(self.cache_path) and self.force_update == False:
            print(f"Loading embeddings from cache...")
            self.embeddings = np.load(self.cache_path)
            if self.embeddings.shape[0] != len(self.data_store):
                print(f"Cache is not valid, rebuilding embeddings...")
                self._compute_and_update_embeddings(self.cache_path)
        else:
            self._compute_and_update_embeddings(self.cache_path)

        self._build_indices()



    def _build_indices(self):
        """ 构建倒排索引和向量索引 """
        print(f"Building indices for {len(self.data_store)} documents...")
        
        d = self.embeddings.shape[1]
        self.index = faiss.IndexFlatIP(d)
        self.index.add(self.embeddings)
        
        self.task_index = {}
        for idx, data in enumerate(self.data_store):
            task = data["task"]
            if task not in self.task_index:
                self.task_index[task] = []
            self.task_index[task].append(idx)

        print(f"Inverse index built...")

    def get_embeddings(self, text: str):
        """ 获取 query 文本的向量表示 """
        # reshape as (1, D) vectors for faiss
        return self.encoder.encode([text], convert_to_numpy=True, normalize_embeddings=True)


    def _compute_and_update_embeddings(self, dst_path: str=None):
        print("Computing (updating) embeddings for knowledge data...")

        contents = [data["content"] for data in self.data_store]
        self.embeddings = self.encoder.encode(
            contents,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=True
        )
        np.save(dst_path, self.embeddings)
        print(f"Embeddings saved to {dst_path}")