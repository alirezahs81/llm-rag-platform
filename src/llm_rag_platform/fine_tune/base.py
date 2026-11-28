"""
Base classes for fine-tuning.
"""
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any, Callable
from datetime import datetime
from enum import Enum
from pathlib import Path

from llm_rag_platform.config import load_fine_tune_config


class FineTuneMethod(str, Enum):
    """Fine-tuning methods."""
    LORA = "lora"
    QLORA = "qlora"
    DORA = "dora"
    FULL = "full"
    FSDP = "fsdp"
    DEEPSPEED = "deepspeed"


class ModelFormat(str, Enum):
    """Model save formats."""
    PYTORCH = "pytorch"
    SAFETENSORS = "safetensors"
    GGUF = "gguf"
    AWQ = "awq"
    GPTQ = "gptq"


@dataclass
class TrainingArguments:
    """Training hyperparameters."""
    # Model
    base_model: str = ""
    method: FineTuneMethod = FineTuneMethod.QLORA
    
    # LoRA/QLoRA
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_target_modules: List[str] = field(default_factory=list)
    lora_bias: str = "none"
    
    # Training
    num_train_epochs: int = 3
    max_steps: int = -1
    per_device_train_batch_size: int = 4
    per_device_eval_batch_size: int = 4
    gradient_accumulation_steps: int = 4
    learning_rate: float = 2e-4
    weight_decay: float = 0.01
    warmup_ratio: float = 0.03
    warmup_steps: int = 0
    lr_scheduler_type: str = "cosine"
    optimizer: str = "adamw_torch"
    adam_beta1: float = 0.9
    adam_beta2: float = 0.999
    adam_epsilon: float = 1e-8
    max_grad_norm: float = 1.0
    
    # Precision
    bf16: bool = True
    fp16: bool = False
    tf32: bool = True
    
    # Gradient Checkpointing
    gradient_checkpointing: bool = True
    
    # Data
    dataloader_num_workers: int = 4
    dataloader_pin_memory: bool = True
    remove_unused_columns: bool = False
    
    # Evaluation
    evaluation_strategy: str = "steps"
    eval_steps: int = 100
    metric_for_best_model: str = "eval_loss"
    greater_is_better: bool = False
    load_best_model_at_end: bool = True
    
    # Saving
    save_strategy: str = "steps"
    save_steps: int = 100
    save_total_limit: int = 3
    save_safetensors: bool = True
    save_only_model: bool = False
    
    # Logging
    logging_strategy: str = "steps"
    logging_steps: int = 10
    logging_first_step: bool = True
    
    # Reproducibility
    seed: int = 42
    data_seed: int = 42
    deterministic: bool = False
    
    # Distributed
    ddp_find_unused_parameters: bool = False
    ddp_bucket_cap_mb: int = 25
    
    # Output
    output_dir: str = ""
    run_name: str = ""
    logging_dir: str = ""
    report_to: List[str] = field(default_factory=lambda: ["mlflow", "tensorboard"])
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for Trainer."""
        return {
            "num_train_epochs": self.num_train_epochs,
            "max_steps": self.max_steps,
            "per_device_train_batch_size": self.per_device_train_batch_size,
            "per_device_eval_batch_size": self.per_device_eval_batch_size,
            "gradient_accumulation_steps": self.gradient_accumulation_steps,
            "learning_rate": self.learning_rate,
            "weight_decay": self.weight_decay,
            "warmup_ratio": self.warmup_ratio,
            "warmup_steps": self.warmup_steps,
            "lr_scheduler_type": self.lr_scheduler_type,
            "optim": self.optimizer,
            "adam_beta1": self.adam_beta1,
            "adam_beta2": self.adam_beta2,
            "adam_epsilon": self.adam_epsilon,
            "max_grad_norm": self.max_grad_norm,
            "bf16": self.bf16,
            "fp16": self.fp16,
            "tf32": self.tf32,
            "gradient_checkpointing": self.gradient_checkpointing,
            "dataloader_num_workers": self.dataloader_num_workers,
            "dataloader_pin_memory": self.dataloader_pin_memory,
            "remove_unused_columns": self.remove_unused_columns,
            "evaluation_strategy": self.evaluation_strategy,
            "eval_steps": self.eval_steps,
            "metric_for_best_model": self.metric_for_best_model,
            "greater_is_better": self.greater_is_better,
            "load_best_model_at_end": self.load_best_model_at_end,
            "save_strategy": self.save_strategy,
            "save_steps": self.save_steps,
            "save_total_limit": self.save_total_limit,
            "save_safetensors": self.save_safetensors,
            "save_only_model": self.save_only_model,
            "logging_strategy": self.logging_strategy,
            "logging_steps": self.logging_steps,
            "logging_first_step": self.logging_first_step,
            "seed": self.seed,
            "data_seed": self.data_seed,
            "ddp_find_unused_parameters": self.ddp_find_unused_parameters,
            "ddp_bucket_cap_mb": self.ddp_bucket_cap_mb,
            "output_dir": self.output_dir,
            "run_name": self.run_name,
            "logging_dir": self.logging_dir,
            "report_to": self.report_to,
        }


@dataclass
class LoRAConfig:
    """LoRA configuration."""
    r: int = 16
    alpha: int = 32
    dropout: float = 0.05
    target_modules: List[str] = field(default_factory=list)
    bias: str = "none"
    task_type: str = "CAUSAL_LM"
    init_lora_weights: str = "gaussian"
    use_rslora: bool = False
    use_dora: bool = False
    
    def to_peft_config(self) -> Dict[str, Any]:
        """Convert to PEFT config dict."""
        return {
            "r": self.r,
            "lora_alpha": self.alpha,
            "lora_dropout": self.dropout,
            "target_modules": self.target_modules,
            "bias": self.bias,
            "task_type": self.task_type,
            "init_lora_weights": self.init_lora_weights,
            "use_rslora": self.use_rslora,
            "use_dora": self.use_dora,
        }


@dataclass
class QuantizationConfig:
    """Quantization configuration."""
    load_in_4bit: bool = True
    bnb_4bit_quant_type: str = "nf4"
    bnb_4bit_compute_dtype: str = "bfloat16"
    bnb_4bit_use_double_quant: bool = True
    bnb_4bit_quant_storage: str = "uint8"
    
    def to_bnb_config(self):
        """Convert to BitsAndBytesConfig."""
        from transformers import BitsAndBytesConfig
        import torch
        
        dtype_map = {
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
            "float32": torch.float32,
        }
        
        return BitsAndBytesConfig(
            load_in_4bit=self.load_in_4bit,
            bnb_4bit_quant_type=self.bnb_4bit_quant_type,
            bnb_4bit_compute_dtype=dtype_map.get(self.bnb_4bit_compute_dtype, torch.bfloat16),
            bnb_4bit_use_double_quant=self.bnb_4bit_use_double_quant,
            bnb_4bit_quant_storage=self.bnb_4bit_quant_storage,
        )


@dataclass
class ModelConfig:
    """Model configuration."""
    name: str = ""
    tokenizer: str = ""
    chat_template: str = "auto"
    max_seq_length: int = 8192
    torch_dtype: str = "bfloat16"
    trust_remote_code: bool = False
    revision: str = "main"
    use_flash_attention: bool = True
    rope_scaling: Optional[Dict[str, Any]] = None


@dataclass
class DataConfig:
    """Data configuration."""
    train_file: str = ""
    validation_file: str = ""
    test_file: str = ""
    format: str = "jsonl"  # jsonl, alpaca, sharegpt, text, completion
    max_seq_length: int = 8192
    packing: bool = True
    truncation: str = "right"
    padding: str = "max_length"
    chat_template: str = "auto"
    custom_chat_template: str = ""


@dataclass
class FineTuneJob:
    """Fine-tuning job tracking."""
    id: str
    name: str
    status: str = "pending"  # pending, running, completed, failed, cancelled
    config: Dict[str, Any] = field(default_factory=dict)
    created_at: datetime = field(default_factory=datetime.now)
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    error: Optional[str] = None
    metrics: Dict[str, float] = field(default_factory=dict)
    model_path: str = ""
    logs: List[str] = field(default_factory=list)


class BaseTrainer(ABC):
    """Abstract base class for fine-tuning trainers."""
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or load_fine_tune_config()
        self.job: Optional[FineTuneJob] = None
    
    @abstractmethod
    async def train(self, job: FineTuneJob) -> FineTuneJob:
        """Execute fine-tuning job."""
        pass
    
    @abstractmethod
    async def cancel(self, job_id: str) -> bool:
        """Cancel running job."""
        pass
    
    @abstractmethod
    def get_status(self, job_id: str) -> Optional[FineTuneJob]:
        """Get job status."""
        pass


class BaseDataProcessor(ABC):
    """Abstract base class for data processors."""
    
    @abstractmethod
    def prepare_dataset(self, config: DataConfig) -> Any:
        """Prepare dataset for training."""
        pass
    
    @abstractmethod
    def format_example(self, example: Dict[str, Any]) -> Dict[str, Any]:
        """Format single example."""
        pass


class FineTuneManager:
    """Manages fine-tuning jobs."""
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or load_fine_tune_config()
        self.jobs: Dict[str, FineTuneJob] = {}
        self.trainers: Dict[FineTuneMethod, BaseTrainer] = {}
    
    def register_trainer(self, method: FineTuneMethod, trainer: BaseTrainer):
        """Register a trainer for a method."""
        self.trainers[method] = trainer
    
    def create_job(
        self,
        name: str,
        method: FineTuneMethod,
        model_config: ModelConfig,
        lora_config: LoRAConfig,
        data_config: DataConfig,
        training_args: TrainingArguments,
    ) -> FineTuneJob:
        """Create a new fine-tuning job."""
        import uuid
        
        job = FineTuneJob(
            id=str(uuid.uuid4())[:8],
            name=name,
            status="pending",
            config={
                "method": method.value,
                "model": model_config.__dict__,
                "lora": lora_config.__dict__,
                "data": data_config.__dict__,
                "training": training_args.__dict__,
            },
        )
        
        self.jobs[job.id] = job
        return job
    
    async def start_job(self, job_id: str) -> FineTuneJob:
        """Start a fine-tuning job."""
        job = self.jobs.get(job_id)
        if not job:
            raise ValueError(f"Job {job_id} not found")
        
        if job.status != "pending":
            raise ValueError(f"Job {job_id} is not in pending state")
        
        trainer = self.trainers.get(FineTuneMethod(job.config["method"]))
        if not trainer:
            raise ValueError(f"No trainer for method {job.config['method']}")
        
        job.status = "running"
        job.started_at = datetime.now()
        
        try:
            job = await trainer.train(job)
            job.status = "completed"
            job.completed_at = datetime.now()
        except Exception as e:
            job.status = "failed"
            job.error = str(e)
            job.completed_at = datetime.now()
        
        return job
    
    async def cancel_job(self, job_id: str) -> bool:
        """Cancel a running job."""
        job = self.jobs.get(job_id)
        if not job:
            return False
        
        if job.status != "running":
            return False
        
        trainer = self.trainers.get(FineTuneMethod(job.config["method"]))
        if trainer:
            return await trainer.cancel(job_id)
        
        return False
    
    def get_job(self, job_id: str) -> Optional[FineTuneJob]:
        """Get job by ID."""
        return self.jobs.get(job_id)
    
    def list_jobs(self, status: Optional[str] = None) -> List[FineTuneJob]:
        """List jobs, optionally filtered by status."""
        jobs = list(self.jobs.values())
        if status:
            jobs = [j for j in jobs if j.status == status]
        return sorted(jobs, key=lambda j: j.created_at, reverse=True)