""" Generate embeddings from PubMedBERT.
Use vanilla model. No finetuning.

Note: A generation from Grok. No refactoring yet.

"""

import os
from tqdm.auto import tqdm
from typing import List, Union

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from accelerate import Accelerator
from transformers import AutoTokenizer, AutoModel

# from .config import ModelConfig, EmbeddingConfig, TRAINING_ARGS
from models.lm.config import ModelConfig, EmbeddingConfig, TRAINING_ARGS


class PubMedBERTEncoder:
    def __init__(self, args):
        self.args = args
        self.config = ModelConfig()
        self.emb_config = EmbeddingConfig()

        # update config
        self.config.base_model_name = f"{args.root}/ckpt/{args.lm_type}"
        self.config.current_model = self.config.base_model_name

        self.accelerator = Accelerator(mixed_precision="fp16" if self.emb_config.use_fp16 else "bf16" if self.emb_config.use_bf16 else "no")
        print(f"Using model: {self.config.current_model}")
        print(f"Accelerator state: {self.accelerator.state}")
        
        self.tokenizer = AutoTokenizer.from_pretrained(self.config.current_model)
        self.model = AutoModel.from_pretrained(self.config.current_model)
        
        self.model = self.accelerator.prepare(self.model)
        self.model.eval()

    @torch.no_grad()
    def encode(self, texts):
        """
        
        Args:
            texts (List[str]):
        
        Returns:
            torch.Tensor: [B, D] (D=768)
        """

        class SimpleDataset(Dataset):
            def __init__(self, texts): self.texts = texts
            def __len__(self): return len(self.texts)
            def __getitem__(self, i): return self.texts[i]

        dataset = SimpleDataset(texts)
        dataloader = DataLoader(
            dataset,
            batch_size=self.emb_config.batch_size_per_gpu * self.accelerator.num_processes,  # 自动 × 卡数
            shuffle=False,
            num_workers=self.emb_config.dataloader_num_workers,
            pin_memory=True,
        )
        dataloader = self.accelerator.prepare(dataloader)

        all_embeddings = []
        for batch in tqdm(dataloader, desc="Encoding", disable=not self.accelerator.is_main_process):
            encoded = self.tokenizer(
                batch, padding=True, truncation=True,
                max_length=self.emb_config.max_length, return_tensors="pt"
            )
            encoded = {k: v.to(self.accelerator.device) for k, v in encoded.items()}
            print(encoded['input_ids'].shape)
            outputs = self.model(**encoded)
            
            # embeddings = self.mean_pooling(outputs.last_hidden_state, encoded["attention_mask"])
            embeddings = self.mean_pooling(outputs, encoded["attention_mask"])
            if self.emb_config.normalize_embeddings:
                embeddings = F.normalize(embeddings, p=2, dim=1)
            all_embeddings.append(embeddings.cpu())
            
        all_embeddings = torch.cat(all_embeddings, dim=0)

        return self.accelerator.gather_for_metrics(all_embeddings)  # 多卡自动拼接


    # Mean Pooling - Take attention mask into account for correct averaging
    # Copy from https://huggingface.co/NeuML/pubmedbert-base-embeddings
    def mean_pooling(self, output, mask):
        embeddings = output[0] # First element of model_output contains all token embeddings
        mask = mask.unsqueeze(-1).expand(embeddings.size()).float()
        return torch.sum(embeddings * mask, 1) / torch.clamp(mask.sum(1), min=1e-9)