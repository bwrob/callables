from pydantic import BaseModel, Field
from typing import List, Optional
from enum import Enum

class Frequency(str, Enum):
    ANNUAL = "Annual"
    SEMIANNUAL = "Semiannual"
    QUARTERLY = "Quarterly"

class ScenarioConfig(BaseModel):
    name: str = Field(..., description="Scenario name (e.g. 'High Vol', 'Low Rate')")
    a: float = Field(default=0.10)
    sigma: float = Field(default=0.015)
    pillars: List[str] = Field(default=["1M", "3M", "6M", "1Y", "2Y", "5Y", "10Y", "20Y", "30Y"])
    rates: List[float] = Field(default=[0.02, 0.022, 0.025, 0.03, 0.035, 0.04, 0.045, 0.05, 0.055])

class MarketConfig(BaseModel):
    calc_date: str = Field(default="2026-01-01")
    scenarios: List[ScenarioConfig] = Field(default_factory=lambda: [ScenarioConfig(name="Default")])

class HullWhiteConfig(BaseModel):
    # This is now largely redundant as params are in ScenarioConfig, 
    # but we can keep it for any global overrides if needed.
    pass

class PortfolioConfig(BaseModel):
    n_bonds: int = Field(default=1000)
    seed: int = Field(default=42)
    frequencies: List[Frequency] = Field(default=[Frequency.ANNUAL, Frequency.SEMIANNUAL, Frequency.QUARTERLY])

class EngineConfig(BaseModel):
    jax_target_steps: int = Field(default=1440, description="Number of steps for the JAX grid")
    ql_tree_steps: int = Field(default=200, description="Number of steps for the QuantLib tree engine")
    enable_x64: bool = Field(default=True, description="Enable JAX 64-bit precision")

class AppConfig(BaseModel):
    market: MarketConfig = MarketConfig()
    hull_white: HullWhiteConfig = HullWhiteConfig()
    portfolio: PortfolioConfig = PortfolioConfig()
    engine: EngineConfig = EngineConfig()

    def save_to_json(self, path: str):
        with open(path, "w") as f:
            f.write(self.model_dump_json(indent=4))

    @classmethod
    def from_json(cls, path: str):
        with open(path, "r") as f:
            return cls.model_validate_json(f.read())
