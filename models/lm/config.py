# config.py
from dataclasses import dataclass
from typing import Optional

@dataclass
class ModelConfig:
    base_model_name: str = "microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract-fulltext"
    
    finetuned_model_name: str = "./outputs/pubmedbert-finetuned-best"
    
    current_model: str = base_model_name  

@dataclass
class EmbeddingConfig:
    max_length: int = 512
    batch_size_per_gpu: int = 128          
    use_fp16: bool = True                  
    use_bf16: bool = False
    normalize_embeddings: bool = True
    # 大数据量时建议开启
    dataloader_num_workers: int = 8

@dataclass
class TrainingConfig:  
    output_dir: str = "/home/dongrui/code/RABrain/save/lm_outputs"
    num_train_epochs: int = 3
    per_device_train_batch_size: int = 64
    per_device_eval_batch_size: int = 64
    gradient_accumulation_steps: int = 1
    learning_rate: float = 2e-5
    warmup_ratio: float = 0.1
    logging_steps: int = 50
    save_strategy: str = "epoch"
    evaluation_strategy: str = "epoch"
    load_best_model_at_end: bool = True
    metric_for_best_model: str = "spearman"
    greater_is_better: bool = True
    report_to: str = "none"  


TRAINING_ARGS = {
    "output_dir": "./outputs",
    "per_device_eval_batch_size": EmbeddingConfig.batch_size_per_gpu,
    "dataloader_num_workers": EmbeddingConfig.dataloader_num_workers,
    "fp16": EmbeddingConfig.use_fp16,
    "bf16": EmbeddingConfig.use_bf16,
    "dataloader_pin_memory": True,
}