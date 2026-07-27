"""Configuration loader from YAML file."""
import os
import yaml


DEFAULT_CONFIG = {
    "embedder": {
        "model": "bge-m3",
        "base_url": "http://localhost:11434",
        "batch_size": 32,
    },
    "generator": {
        "model": "qwen3",
        "base_url": "http://localhost:11434",
        "temperature": 0.1,
        "context_window": 4096,
    },
    "vector_store": {
        "backend": "chroma",
        "persist_dir": "data/vector_store",
        "default_top_k": 5,
    },
    "loader": {
        "chunk_size": 512,
        "overlap": 128,
        "supported_extensions": [".pdf"],
    },
    "server": {
        "host": "127.0.0.1",
        "port": 8000,
    },
    "logging": {
        "level": "INFO",
        "file": "logs/rag.log",
    },
}


def load_config(path: str = "config.yaml") -> dict:
    """Load configuration from a YAML file, merging with defaults.

    Args:
        path: Path to the config.yaml file.

    Returns:
        Merged configuration dictionary.

    Raises:
        FileNotFoundError: If the config file does not exist.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"Config file not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        user_config = yaml.safe_load(f) or {}
    return _deep_merge(DEFAULT_CONFIG, user_config)


def _deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge override into base."""
    result = base.copy()
    for k, v in override.items():
        if isinstance(v, dict) and k in result and isinstance(result[k], dict):
            result[k] = _deep_merge(result[k], v)
        else:
            result[k] = v
    return result
