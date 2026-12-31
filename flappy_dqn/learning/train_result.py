from dataclasses import dataclass


@dataclass
class TrainResult:
    """What ``Trainer.run`` returns."""

    best_eval: float            # best mean evaluation score seen
    best_step: int
    best_path: str              # path of best.npz
