# Problem 3 experiment: reduce regularization for a small training budget.
from dataclasses import dataclass
from model_refined_config import GPTConfig as BaseConfig
from model_refined import GPT, train_step, generate

@dataclass
class GPTConfig(BaseConfig):
    dropout: float = 0.0
    use_rope: bool = True
