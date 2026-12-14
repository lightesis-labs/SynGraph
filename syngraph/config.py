from dataclasses import dataclass


@dataclass(frozen=True)
class ChainConfig:
    """relations: cac cap (truong lay lam cau hoi, truong duoc tim); ung dung tu khai bao."""
    relations: tuple[tuple[str, str], ...]
    threshold: float
    hop_decay: float
    max_hops: int
    beam: int
    per_node_limit: int
    max_results: int
