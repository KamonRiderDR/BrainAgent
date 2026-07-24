""" RAG for graph case retrieval. (graph logits level)

"""

import os
import json
import numpy as np
import faiss
import glob
from sklearn.preprocessing import normalize  


class RAGraphDB:
    """ Database for RAGraph
    """
    
    def __init__(
        self,
        args,
        dir_report: str="",
        dir_logits: str="",
    ):
        self.args = args
        self.dir_report = dir_report
        self.dir_logits = dir_logits
        self.beta = args.beta
        
        self.indices = {}
        
        self.tasks = ["MDD", "ADHD", "ABIDE", "HCP", "zhongdaxinxiang"]
        self._load_database()
        
    
    def _load_database(self):
        print("Loading database...")
        dir_embed_graph = f"{self.dir_logits}/graph"
        dir_embed_text = f"{self.dir_logits}/lm"
        
        for task in self.tasks:
            self.indices[task] = {"id": [], "embed_g": [], "embed_t": []}


        for file in os.listdir(dir_embed_graph):
            id = file.split(".")[0]
            task = id.split("_")[0] if "MDD" not in id else "MDD"

            embed_g = np.load(f"{dir_embed_graph}/{file}")
            embed_t = np.load(f"{dir_embed_text}/{file}")

            path_report = f"{self.dir_report}/{id}.json"

            self.indices[task]["id"].append(id)
            self.indices[task]["embed_g"].append(embed_g)
            self.indices[task]["embed_t"].append(embed_t)

        # list -> np.array for accelerate
        for task in self.tasks:
            self.indices[task]["embed_g"] = np.stack(self.indices[task]["embed_g"])
            self.indices[task]["embed_t"] = np.stack(self.indices[task]["embed_t"])

    def get_task_data(self, task: str):
        task = task.split("_")[0] if "MDD" not in task else "MDD"
        if task not in self.tasks:
            raise ValueError(f"Task {task} not found.")
        return self.indices[task]

class RAGraph:
    def __init__(self, args, DB: RAGraphDB):
        self.db = DB
        self.args = args

    def _consine_similarity(self, query, keys):
        """
        query: ndarray, shape (1, D)
        keys: ndarray, shape (N, D) / (N, 1, D)
        """
        
        # transform numpy shape
        # query: [D, ]
        # keys: [N, D]
        if query.ndim > 1:
            query = np.squeeze(query)
        if keys.ndim > 2:
            keys = keys.reshape(keys.shape[0], -1)

        norm_query = np.linalg.norm(query)
        norm_keys = np.linalg.norm(keys, axis=1)
        dot_products = np.dot(keys, query)

        return dot_products / (norm_query * norm_keys + 1e-8)

    def retrieve(self, query_g, query_t, task: str, top_k: int=5, encoder=None):
        """ TODO

        Args:
            query_g (ndarray): graph-level embedding
            query_t (str): query or query embeddings.
                (If query_t is ndarray, then no need to encode it.)
            
            task (str): ["MDD", "ADHD", "ABIDE", "HCP", "zhongdaxinxiang"]
                (Note that here we use dataset as task type as we hope to retrieve in the same dataset)
            top_k (int, optional): Defaults to 5.
            encoder (optional): _description_. Defaults to None.
                (only need when we encode query_t)

        Returns:
            List[Dict]
        """
        
        if encoder is not None and type(query_t) == str:
            query_t = encoder.encode([query_t])
            query_t = query_t.detach().cpu().numpy()
        
        task_data = self.db.get_task_data(task)
        candidates_id = task_data["id"]
        candidates_embed_g = task_data["embed_g"]
        candidates_embed_t = task_data["embed_t"]

        sim_g = self._consine_similarity(query_g, candidates_embed_g)
        sim_t = self._consine_similarity(query_t, candidates_embed_t)
        
        scores = self.args.beta * sim_g + (1 - self.args.beta) * sim_t
        topk_indices = np.argsort(scores)[-top_k:][::-1]
        
        results = []
        for idx in topk_indices:
            with open(f"{self.db.dir_report}/{candidates_id[idx]}.json", "r", encoding="utf-8") as f:
                data = json.load(f)
            f.close()
            # no need to load all columns here.
            data_ = {"label": data["label"], "report": data["report"]}
            content = json.dumps(data_, ensure_ascii=False)

            results.append({
                "id": candidates_id[idx],
                "score": scores[idx],
                "similarity_g": sim_g[idx],
                "similarity_t": sim_t[idx],
                "content": content,
            })

        return results