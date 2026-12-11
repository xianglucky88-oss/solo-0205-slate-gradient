from dataclasses import dataclass

@dataclass(frozen=True)
class Objective:
    loss: float
    gradient: dict[str, float]
    evidence_mass: float
