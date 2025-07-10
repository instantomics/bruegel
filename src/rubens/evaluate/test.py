from dataclasses import dataclass

@dataclass
class TestEvalConfig:
    simulation: str
    surrogate: str
    output_folder: str