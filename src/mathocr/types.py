from dataclasses import dataclass, field


@dataclass(frozen=True)
class ModelConfig:
    max_width: int
    max_height: int
    channels: int
    mean: tuple[float, ...]
    std: tuple[float, ...]
    pad_value: int
    bos_token_id: int
    eos_token_id: int
    max_tokens: int = 256


@dataclass(frozen=True)
class MathResult:
    latex: str
    raw_latex: str
    confidence: float
    warnings: list[str] = field(default_factory=list)
