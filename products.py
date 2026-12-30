"""Fictional banking products catalog, demo investor profiles, and deterministic calculator."""
import math
from copy import deepcopy
from typing import Literal, TypedDict
from pydantic import BaseModel, ConfigDict, Field

ProductId = Literal["demo-cdb", "demo-lci", "demo-lca"]


class Product(BaseModel):
    model_config = ConfigDict(frozen=True)
    id: ProductId
    name: str
    annual_rate: float
    minimum: float
    lock_days: int
    maturity_days: int
    tax_exempt_demo: bool = False
    description_pt: str
    description_en: str


class InvestorProfile(TypedDict):
    id: str
    name: str
    tier: str
    current_product: ProductId
    interests: list[str]
    marketing_opt_in: bool
    balance_demo: str


PRODUCTS: dict[ProductId, Product] = {
    "demo-cdb": Product(
        id="demo-cdb",
        name="CDB Liquidez Diaria Demo",
        annual_rate=0.12,
        minimum=100,
        lock_days=0,
        maturity_days=730,
        tax_exempt_demo=False,
        description_pt="CDB: voce empresta dinheiro ao banco emissor com liquidez diaria.",
        description_en="CDB: you lend money to the issuing bank with daily liquidity.",
    ),
    "demo-lci": Product(
        id="demo-lci",
        name="LCI Imobiliario 180d Demo",
        annual_rate=0.10,
        minimum=1000,
        lock_days=180,
        maturity_days=180,
        tax_exempt_demo=True,
        description_pt="LCI: titulo bancario ligado ao credito imobiliario (isento de IR no cenario demo).",
        description_en="LCI: a bank-issued security linked to real estate credit (tax-exempt in demo).",
    ),
    "demo-lca": Product(
        id="demo-lca",
        name="LCA Agronegocio 360d Demo",
        annual_rate=0.105,
        minimum=1000,
        lock_days=360,
        maturity_days=360,
        tax_exempt_demo=True,
        description_pt="LCA: titulo bancario ligado ao credito do agronegocio (isento de IR no cenario demo).",
        description_en="LCA: a bank-issued security linked to agribusiness credit (tax-exempt in demo).",
    ),
}

DEMO_CUSTOMERS: list[InvestorProfile] = [
    {
        "id": "bank-ana",
        "name": "Ana Silva",
        "tier": "Prime Demo",
        "current_product": "demo-cdb",
        "interests": ["real_estate", "tax_free"],
        "marketing_opt_in": True,
        "balance_demo": "25.000,00",
    },
    {
        "id": "bank-bruno",
        "name": "Bruno Costa",
        "tier": "Select Demo",
        "current_product": "demo-lci",
        "interests": ["agribusiness", "long_term"],
        "marketing_opt_in": True,
        "balance_demo": "42.500,00",
    },
    {
        "id": "bank-carla",
        "name": "Carla Mendes",
        "tier": "Essencial Demo",
        "current_product": "demo-cdb",
        "interests": ["liquidity"],
        "marketing_opt_in": False,
        "balance_demo": "8.400,00",
    },
]


def get_demo_customer(customer_id: str | None = None) -> InvestorProfile:
    """Return an independent deep copy of a synthetic investor profile."""
    if customer_id:
        for customer in DEMO_CUSTOMERS:
            if customer["id"] == customer_id:
                return deepcopy(customer)
    return deepcopy(DEMO_CUSTOMERS[0])


class Scenario(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    amount: float = Field(default=5000, ge=1, le=1_000_000)
    days: int = Field(default=180, ge=1, le=730)
    assumed_tax_rate: float = Field(default=0, ge=0, le=0.30)
    needs_daily_liquidity: bool = True


class Simulation(BaseModel):
    product_id: ProductId
    annual_rate: float
    amount: float
    days: int
    assumed_tax_rate: float
    matches_filters: bool
    reasons: list[str]
    estimated_net_total: float | None = None


def simulate(product: Product, scenario: Scenario) -> Simulation:
    reasons: list[str] = []
    if scenario.amount < product.minimum:
        reasons.append("below_minimum")
    if scenario.days < product.lock_days:
        reasons.append("locked_at_requested_date")
    if scenario.days > product.maturity_days:
        reasons.append("beyond_maturity_no_reinvestment")
    can_calculate = not reasons
    if scenario.needs_daily_liquidity and product.lock_days:
        reasons.append("no_daily_liquidity")
    total: float | None = None
    if can_calculate:
        gain = scenario.amount * math.expm1(
            math.log1p(product.annual_rate) * scenario.days / 365
        )
        total = round(scenario.amount + gain * (1 - scenario.assumed_tax_rate), 2)
    return Simulation(
        product_id=product.id,
        annual_rate=product.annual_rate,
        amount=scenario.amount,
        days=scenario.days,
        assumed_tax_rate=scenario.assumed_tax_rate,
        matches_filters=not reasons,
        reasons=reasons,
        estimated_net_total=total,
    )
