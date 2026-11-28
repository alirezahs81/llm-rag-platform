"""
Configuration management for LLM/RAG Platform.
Supports YAML configs with environment variable overrides.
"""
import os
from pathlib import Path
from typing import Any, Dict, Optional, Union
from dataclasses import dataclass, field
import yaml
from dotenv import load_dotenv

# Load environment variables
load_dotenv()


@dataclass
class ProjectConfig:
    name: str = "llm-rag-platform"
    version: str = "0.1.0"
    description: str = "Production-grade LLM/RAG Platform"
    environment: str = "development"


@dataclass
class LoggingConfig:
    level: str = "INFO"
    format: str = "json"
    file: str = "logs/llm_rag_platform.log"
    max_size: str = "100MB"
    backup_count: int = 10
    structured: bool = True
    include_trace_id: bool = True


@dataclass
class PathsConfig:
    data_raw: str = "data/raw"
    data_processed: str = "data/processed"
    data_eval: str = "data/eval"
    models_checkpoints: str = "models/checkpoints"
    models_adapters: str = "models/adapters"
    models_registry: str = "models/registry"
    logs: str = "logs"
    reports: str = "reports"
    cache: str = "cache"
    config: str = "config"


@dataclass
class DeviceConfig:
    type: str = "auto"
    gpu_ids: list = field(default_factory=lambda: [0])
    mixed_precision: bool = True
    compile_mode: str = "max-autotune"


@dataclass
class DistributedConfig:
    backend: str = "nccl"
    master_addr: str = "localhost"
    master_port: int = 29500
    world_size: int = 1


@dataclass
class CacheConfig:
    enabled: bool = True
    backend: str = "redis"
    redis_url: str = "redis://localhost:6379/0"
    ttl: int = 86400
    max_size: str = "10GB"


@dataclass
class APIKeysConfig:
    openai: str = ""
    anthropic: str = ""
    cohere: str = ""
    huggingface: str = ""
    langsmith: str = ""


@dataclass
class ServicesConfig:
    mlflow_enabled: bool = True
    mlflow_tracking_uri: str = "http://localhost:5000"
    mlflow_experiment_name: str = "llm-rag-platform"
    mlflow_artifact_location: str = "models/registry"
    
    langsmith_enabled: bool = False
    langsmith_api_key: str = ""
    langsmith_project: str = "llm-rag-platform"
    
    wandb_enabled: bool = False
    wandb_api_key: str = ""
    wandb_project: str = "llm-rag-platform"


@dataclass
class FeatureStoreConfig:
    enabled: bool = False
    type: str = "energy-forecasting"
    config_path: str = "../energy-forecasting/configs/base.yaml"


@dataclass
class SecurityConfig:
    secret_key: str = ""
    algorithm: str = "HS256"
    access_token_expire_minutes: int = 30
    refresh_token_expire_days: int = 7
    cors_origins: list = field(default_factory=lambda: ["*"])
    rate_limit: str = "100/minute"


@dataclass
class MonitoringConfig:
    prometheus_enabled: bool = True
    prometheus_port: int = 9090
    prometheus_metrics_path: str = "/metrics"
    
    grafana_enabled: bool = True
    grafana_port: int = 3000
    grafana_admin_user: str = "admin"
    grafana_admin_password: str = ""
    
    alertmanager_enabled: bool = True
    alertmanager_port: int = 9093
    alertmanager_config_path: str = "monitoring/alertmanager/alertmanager.yml"


@dataclass
class TracingConfig:
    enabled: bool = True
    sampler: str = "traceidratio"
    ratio: float = 0.1
    exporter: str = "otlp"
    endpoint: str = "http://localhost:4317"


@dataclass
class Config:
    project: ProjectConfig = field(default_factory=ProjectConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    paths: PathsConfig = field(default_factory=PathsConfig)
    device: DeviceConfig = field(default_factory=DeviceConfig)
    distributed: DistributedConfig = field(default_factory=DistributedConfig)
    cache: CacheConfig = field(default_factory=CacheConfig)
    api_keys: APIKeysConfig = field(default_factory=APIKeysConfig)
    services: ServicesConfig = field(default_factory=ServicesConfig)
    feature_store: FeatureStoreConfig = field(default_factory=FeatureStoreConfig)
    security: SecurityConfig = field(default_factory=SecurityConfig)
    monitoring: MonitoringConfig = field(default_factory=MonitoringConfig)
    tracing: TracingConfig = field(default_factory=TracingConfig)


class ConfigManager:
    """Manages configuration loading with env var overrides."""
    
    _instance: Optional['ConfigManager'] = None
    _config: Optional[Config] = None
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance
    
    def __init__(self):
        if self._config is None:
            self._config = self._load_config()
    
    def _load_config(self) -> Config:
        config = Config()
        
        # Load from YAML files
        config_dir = Path(os.getenv("CONFIG_PATH", "config"))
        if not config_dir.is_absolute():
            config_dir = Path(__file__).parent.parent.parent.parent / config_dir
        
        # Load base config
        base_path = config_dir / "base.yaml"
        if base_path.exists():
            with open(base_path, 'r') as f:
                yaml_config = yaml.safe_load(f)
            self._apply_yaml(config, yaml_config)
        
        # Override with environment variables
        self._apply_env_overrides(config)
        
        return config
    
    def _apply_yaml(self, config: Config, yaml_config: Dict[str, Any]):
        """Recursively apply YAML config to dataclass."""
        for key, value in yaml_config.items():
            if hasattr(config, key):
                attr = getattr(config, key)
                if hasattr(attr, '__dataclass_fields__'):
                    # Nested dataclass
                    self._apply_yaml(attr, value)
                elif isinstance(attr, dict):
                    attr.update(value)
                elif isinstance(attr, list):
                    setattr(config, key, value)
                else:
                    setattr(config, key, value)
    
    def _apply_env_overrides(self, config: Config):
        """Apply environment variable overrides."""
        env_mapping = {
            "OPENAI_API_KEY": ("api_keys", "openai"),
            "ANTHROPIC_API_KEY": ("api_keys", "anthropic"),
            "COHERE_API_KEY": ("api_keys", "cohere"),
            "HUGGINGFACE_TOKEN": ("api_keys", "huggingface"),
            "LANGSMITH_API_KEY": ("api_keys", "langsmith"),
            "SECRET_KEY": ("security", "secret_key"),
            "GRAFANA_PASSWORD": ("monitoring", "grafana_admin_password"),
            "MLFLOW_TRACKING_URI": ("services", "mlflow_tracking_uri"),
            "REDIS_URL": ("cache", "redis_url"),
            "MILVUS_URI": ("services", "milvus_uri"),  # Custom attribute
            "QDRANT_URL": ("services", "qdrant_url"),
        }
        
        for env_var, path in env_mapping.items():
            value = os.getenv(env_var)
            if value:
                self._set_nested(config, path, value)
    
    def _set_nested(self, obj: Any, path: Union[str, tuple], value: Any):
        """Set nested attribute using dot notation or tuple path."""
        if isinstance(path, str):
            path = path.split('.')
        
        current = obj
        for i, key in enumerate(path[:-1]):
            if isinstance(current, list):
                key = int(key)
            current = getattr(current, key) if not isinstance(current, list) else current[key]
        
        last_key = path[-1]
        if isinstance(current, list):
            last_key = int(last_key)
        
        if hasattr(current, last_key):
            setattr(current, last_key, value)
        elif isinstance(current, dict):
            current[last_key] = value
        elif isinstance(current, list):
            current[last_key] = value
    
    @property
    def config(self) -> Config:
        return self._config
    
    def get(self, *keys: str) -> Any:
        """Get nested config value."""
        current = self._config
        for key in keys:
            if hasattr(current, key):
                current = getattr(current, key)
            elif isinstance(current, dict):
                current = current.get(key)
            else:
                return None
        return current
    
    def reload(self):
        """Reload configuration from file."""
        self._config = self._load_config()


# Global instance
config = ConfigManager().config


def get_config() -> Config:
    """Get global configuration instance."""
    return ConfigManager().config


def reload_config() -> Config:
    """Reload and return configuration."""
    return ConfigManager().reload()


# Sub-config loaders for specific modules
def load_ingestion_config() -> Dict[str, Any]:
    """Load ingestion-specific configuration."""
    config_path = Path(__file__).parent.parent.parent.parent / "config" / "ingestion.yaml"
    if config_path.exists():
        with open(config_path, 'r') as f:
            return yaml.safe_load(f)
    return {}


def load_embedding_config() -> Dict[str, Any]:
    """Load embedding-specific configuration."""
    config_path = Path(__file__).parent.parent.parent.parent / "config" / "embedding.yaml"
    if config_path.exists():
        with open(config_path, 'r') as f:
            return yaml.safe_load(f)
    return {}


def load_vector_store_config() -> Dict[str, Any]:
    """Load vector store configuration."""
    config_path = Path(__file__).parent.parent.parent.parent / "config" / "vector_store.yaml"
    if config_path.exists():
        with open(config_path, 'r') as f:
            return yaml.safe_load(f)
    return {}


def load_guardrails_config() -> Dict[str, Any]:
    """Load guardrails configuration."""
    config_path = Path(__file__).parent.parent.parent.parent / "config" / "guardrails.yaml"
    if config_path.exists():
        with open(config_path, 'r') as f:
            return yaml.safe_load(f)
    return {}


def load_rag_config() -> Dict[str, Any]:
    """Load RAG configuration."""
    config_path = Path(__file__).parent.parent.parent.parent / "config" / "rag.yaml"
    if config_path.exists():
        with open(config_path, 'r') as f:
            return yaml.safe_load(f)
    return {}


def load_fine_tune_config() -> Dict[str, Any]:
    """Load fine-tuning configuration."""
    config_path = Path(__file__).parent.parent.parent.parent / "config" / "fine_tune.yaml"
    if config_path.exists():
        with open(config_path, 'r') as f:
            return yaml.safe_load(f)
    return {}


def load_evaluation_config() -> Dict[str, Any]:
    """Load evaluation configuration."""
    config_path = Path(__file__).parent.parent.parent.parent / "config" / "evaluation.yaml"
    if config_path.exists():
        with open(config_path, 'r') as f:
            return yaml.safe_load(f)
    return {}


def load_serving_config() -> Dict[str, Any]:
    """Load serving configuration."""
    config_path = Path(__file__).parent.parent.parent.parent / "config" / "serving.yaml"
    if config_path.exists():
        with open(config_path, 'r') as f:
            return yaml.safe_load(f)
    return {}


if __name__ == "__main__":
    # Test config loading
    cfg = get_config()
    print(f"Project: {cfg.project.name}")
    print(f"Environment: {cfg.project.environment}")
    print(f"Paths: {cfg.paths.data_raw}")
    print(f"Device: {cfg.device.type}")