# Problem 3 experiment: replace learned absolute positions with rotary positions.
from dataclasses import dataclass
from model_refined_config import GPTConfig as BaseConfig
from model_refined import GPT, train_step, generate

@dataclass
class GPTConfig(BaseConfig):
    use_rope: bool = True
