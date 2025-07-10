from dataclasses import dataclass

@dataclass
class ApplyConfig:
    simulation: str
    surrogate: str
    output_folder: str