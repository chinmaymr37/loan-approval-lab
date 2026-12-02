"""Search and rank fictional approval scenarios within optional changes."""

from dataclasses import dataclass, replace
from itertools import product
from math import hypot, isfinite

import numpy as np

from loan_model import (
    APPROVED, Application, FinancialFeatures, Models, application_features,
    assign_profiles, with_profiles,
)


@dataclass(frozen=True)
class ScenarioBounds:
    min_principal: float
    max_term_months: int
    max_savings: float
    min_utilization: float


@dataclass(frozen=True)
class Scenario:
    application: Application
    payment: float
    features: FinancialFeatures
    profile: int
    risk: float
    ltv: float | None
    bank_penalty: float
    effort: float


@dataclass(frozen=True)
class Recommendation:
    name: str
    scenario: Scenario
    best_score: bool


@dataclass(frozen=True)
class SearchResult:
    recommendations: tuple[Recommendation, ...]
    checked: int
    approved: int


def loan_to_value(principal: float, collateral: float | None) -> float | None:
    if collateral is None:
        return None
    if not isfinite(principal) or principal <= 0:
        raise ValueError("Requested principal must be positive.")
    if not isfinite(collateral) or collateral <= 0:
        raise ValueError("Enter a positive collateral value or leave it blank.")
    ratio = principal / collateral
    if not isfinite(ratio):
        raise ValueError("The loan-to-value ratio is too large. Check the collateral value.")
    return ratio


def bank_penalty(risk: float, coverage: float, ltv: float | None) -> float:
    penalty = 0.5 * risk + 0.3 / (1 + coverage)
    if ltv is None:
        return penalty / 0.8
    return penalty + 0.2 * (ltv / (1 + ltv))


def user_effort(original: Application, candidate: Application) -> float:
    additional_savings = candidate.liquid_savings - original.liquid_savings
    savings_effort = 1 / (1 + original.income / additional_savings) if additional_savings else 0.0
    return (
        (original.principal - candidate.principal) / original.principal
        + (candidate.term_months - original.term_months) / candidate.term_months
        + savings_effort
        + min(1.0, (original.utilization_percent - candidate.utilization_percent) / 100)
    ) / 4


def _amount_grid(low: float, high: float) -> list[float]:
    interior = (round(float(value), 2) for value in np.linspace(low, high, 9)[1:-1])
    return sorted({low, high, *(value for value in interior if low < value < high)})


def _scaled(values: np.ndarray) -> np.ndarray:
    span = np.ptp(values)
    return (values - values.min()) / span if span > 0 else np.zeros_like(values)


def _rank(scenarios: list[Scenario]) -> tuple[Recommendation, ...]:
    if not scenarios:
        return ()
    bank = np.array([scenario.bank_penalty for scenario in scenarios])
    effort = np.array([scenario.effort for scenario in scenarios])
    balanced = [hypot(x, y) for x, y in zip(_scaled(bank), _scaled(effort))]
    available = set(range(len(scenarios)))
    recommendations = []
    for name, scores, tie_breaker in (
        ("Bank-first", bank, effort),
        ("Customer-first", effort, bank),
        ("Balanced", balanced, effort),
    ):
        if not available:
            break
        index = min(available, key=lambda i: (scores[i], tie_breaker[i], i))
        recommendations.append(Recommendation(name, scenarios[index], scores[index] == min(scores)))
        available.remove(index)
    return tuple(recommendations)


def find_paths(
    models: Models, original: Application, bounds: ScenarioBounds, collateral: float | None = None,
) -> SearchResult:
    application_features(original)
    loan_to_value(original.principal, collateral)
    if not 0 < bounds.min_principal <= original.principal:
        raise ValueError("The principal floor must be positive and at most the original request.")
    if not isinstance(bounds.max_term_months, int) or bounds.max_term_months < original.term_months:
        raise ValueError("The maximum term must be a whole number at least as long as the original term.")
    if not isfinite(bounds.max_savings) or bounds.max_savings < original.liquid_savings:
        raise ValueError("The savings cap must be finite and at least the original savings.")
    if not 0 <= bounds.min_utilization <= original.utilization_percent:
        raise ValueError("The utilization floor must be between zero and the original utilization.")

    extra = bounds.max_term_months - original.term_months
    terms = sorted({original.term_months + (extra * step + 4) // 8 for step in range(9)})
    if extra:
        terms = sorted({*terms, original.term_months + 1})

    inputs = []
    for principal, term, savings, utilization in product(
        _amount_grid(bounds.min_principal, original.principal), terms,
        _amount_grid(original.liquid_savings, bounds.max_savings),
        _amount_grid(bounds.min_utilization, original.utilization_percent),
    ):
        candidate = replace(
            original, principal=principal, term_months=term, liquid_savings=savings,
            utilization_percent=utilization,
        )
        try:
            payment, features = application_features(candidate)
        except ValueError:
            continue
        inputs.append((candidate, payment, features))

    rows = np.asarray([features for _, _, features in inputs])
    profiles = assign_profiles(models.profile_model, rows)
    decisions = models.tree.predict(with_profiles(rows, profiles, len(models.profile_names)))
    approved = np.flatnonzero(decisions == APPROVED)
    if not len(approved):
        return SearchResult((), len(inputs), 0)

    probabilities = models.risk_model.predict_proba(rows[approved])[:, 1]
    scenarios = []
    for index, probability in zip(approved, probabilities):
        candidate, payment, features = inputs[index]
        ltv = loan_to_value(candidate.principal, collateral)
        scenarios.append(Scenario(
            candidate, payment, features, int(profiles[index]), float(probability), ltv,
            bank_penalty(float(probability), features.coverage, ltv), user_effort(original, candidate),
        ))
    return SearchResult(_rank(scenarios), len(inputs), len(scenarios))
