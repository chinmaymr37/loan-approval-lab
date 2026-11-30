"""Loan calculations and models trained on reproducible fictional data."""

from dataclasses import dataclass, replace
from math import expm1, isfinite, log1p
from typing import NamedTuple

import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import brier_score_loss, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier


ANNUAL_RATE = 0.12
SEED = 42
DENIED, APPROVED = 0, 1
OUTCOMES = {DENIED: "Denied", APPROVED: "Approved"}
FEATURE_NAMES = (
    "Projected DTI", "Missed payments", "Savings coverage", "Revolving utilization",
    "Credit history",
)
PROFILE_COLUMNS = [0, 2, 3]  # DTI, reserve coverage, utilization
PROFILE_PREFIX = "Profile: "


@dataclass(frozen=True)
class Application:
    income: float
    existing_debt: float
    principal: float
    term_months: int
    missed_payments: int
    liquid_savings: float
    utilization_percent: float
    history_months: int


def monthly_payment(principal: float, term_months: int) -> float:
    monthly_rate = ANNUAL_RATE / 12
    # Equivalent to 1 - (1 + monthly_rate) ** -term_months.
    denominator = -expm1(-term_months * log1p(monthly_rate))
    return principal * (monthly_rate / denominator)


TERM_12 = Application(50_000.0, 10_000.0, 120_000.0, 12, 0, 60_000.0, 40.0, 36)
TERM_24 = replace(TERM_12, term_months=24)
BORDERLINE = replace(
    TERM_24, existing_debt=11_000.0, missed_payments=1, utilization_percent=65.0,
    liquid_savings=round(3 * (11_000 + monthly_payment(120_000, 24)), 2), history_months=12,
)
DEMOS = (
    ("12-month term", TERM_12),
    ("24-month term", TERM_24),
    ("12-month credit history", BORDERLINE),
    ("36-month credit history", replace(BORDERLINE, history_months=36)),
    ("Early approval", replace(
        BORDERLINE, existing_debt=8_000.0, liquid_savings=0.0, utilization_percent=95.0
    )),
)


def calculate(application: Application) -> tuple[float, float]:
    if not isfinite(application.income) or application.income <= 0:
        raise ValueError("Gross monthly income must be positive.")
    if not isfinite(application.existing_debt) or application.existing_debt < 0:
        raise ValueError("Existing monthly debt payments must be nonnegative.")
    if not isfinite(application.principal) or application.principal <= 0:
        raise ValueError("Requested principal must be positive.")
    if not isinstance(application.term_months, int) or application.term_months <= 0:
        raise ValueError("Repayment term must be a positive whole number of months.")
    if not isinstance(application.missed_payments, int) or application.missed_payments < 0:
        raise ValueError("Missed payments must be a nonnegative whole number.")

    payment = monthly_payment(application.principal, application.term_months)
    total_debt = application.existing_debt + payment
    dti = total_debt / application.income
    if not isfinite(dti) or dti > float(np.finfo(np.float32).max):
        raise ValueError("The projected DTI is too large for the model. Check the amounts entered.")
    if total_debt <= 0:
        raise ValueError("The estimated monthly payment is too small to calculate.")
    return payment, dti


class FinancialFeatures(NamedTuple):
    dti: float
    missed: int
    coverage: float
    utilization: float
    history: int


def application_features(application: Application) -> tuple[float, FinancialFeatures]:
    payment, dti = calculate(application)
    if not isfinite(application.liquid_savings) or application.liquid_savings < 0:
        raise ValueError("Liquid savings must be nonnegative.")
    utilization = application.utilization_percent / 100
    if not isfinite(utilization) or not 0 <= utilization <= float(np.finfo(np.float32).max):
        raise ValueError("Revolving credit utilization must be nonnegative and within the model's numeric range.")
    if not isinstance(application.history_months, int) or application.history_months < 0:
        raise ValueError("Credit history must be a nonnegative whole number of months.")

    coverage = application.liquid_savings / (application.existing_debt + payment)
    if not isfinite(coverage) or coverage > float(np.finfo(np.float32).max):
        raise ValueError("The savings coverage is too large for the model. Check the amounts entered.")
    return payment, FinancialFeatures(
        dti, application.missed_payments, coverage,
        utilization, application.history_months,
    )


def fictional_label(features: FinancialFeatures) -> int:
    if features.dti > 0.40 or features.missed >= 2:
        return DENIED
    if features.dti <= 0.30:
        return APPROVED
    if features.coverage < 2 or features.utilization > 0.80:
        return DENIED
    if features.utilization <= 0.50 or features.history >= 24:
        return APPROVED
    return DENIED


def simulated_delinquency_probability(features: np.ndarray) -> np.ndarray:
    dti, missed, coverage, utilization, history = features.T
    # Smooth effects with diminishing returns for additional savings and history.
    log_odds = (
        -1.95 + 3.5 * (dti - 0.30) + 0.42 * missed + 1.3 * (utilization - 0.50)
        - 0.32 * np.log1p(coverage) - 0.30 * np.log1p(history / 24)
    )
    return 1 / (1 + np.exp(-log_odds))


def synthetic_data() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(SEED)
    outcomes = np.random.default_rng(SEED + 1)
    # Give the middle DTI band enough examples to represent all of its policy branches.
    target_ratios = np.concatenate((rng.uniform(0.12, 0.70, 3_200), rng.uniform(0.30, 0.40, 1_600)))
    features, labels = [], []
    for ratio in target_ratios:
        income = int(rng.integers(20_000, 150_001))
        principal = int(income * rng.uniform(0.5, 2.0))
        term = int(rng.integers(24, 61))
        total_debt = income * ratio
        existing_debt = total_debt - monthly_payment(principal, term)
        missed = int(rng.choice([0, 1, 2, 3, 4], p=[0.54, 0.24, 0.12, 0.07, 0.03]))
        savings = total_debt * min(rng.gamma(shape=1.6, scale=2.0), 12)
        utilization = rng.uniform(0, 100)
        history = int(rng.integers(0, 120) if rng.random() < 0.7 else rng.integers(0, 36))
        _, row = application_features(Application(
            income, existing_debt, principal, term, missed, savings, utilization, history,
        ))
        features.append(row)
        labels.append(fictional_label(row))
    rows = np.array(features)
    delinquent = (outcomes.random(len(rows)) < simulated_delinquency_probability(rows)).astype(int)
    return rows, np.array(labels), delinquent


@dataclass(frozen=True)
class ReliabilityBand:
    label: str
    count: int
    predicted: float
    observed: float


@dataclass(frozen=True)
class Evaluation:
    profile_matrix: np.ndarray
    baseline_matrix: np.ndarray
    profile_split_count: int
    profile_path_count: int
    brier: float
    baseline_brier: float
    reliability: list[ReliabilityBand]


@dataclass(frozen=True)
class ClusterProjection:
    pca: PCA
    sample_points: np.ndarray
    sample_profiles: np.ndarray
    centroid_points: np.ndarray


@dataclass(frozen=True)
class Models:
    profile_model: Pipeline
    profile_names: tuple[str, ...]
    centers: np.ndarray
    tree: DecisionTreeClassifier
    baseline_tree: DecisionTreeClassifier
    risk_model: GaussianNB
    evaluation: Evaluation
    cluster_projection: ClusterProjection
    profile_training_counts: dict[int, int]

    @property
    def tree_feature_names(self) -> tuple[str, ...]:
        return FEATURE_NAMES + tuple(PROFILE_PREFIX + name for name in self.profile_names)


def assign_profiles(profile_model: Pipeline, rows: np.ndarray) -> np.ndarray:
    return profile_model.predict(rows[:, PROFILE_COLUMNS])


def with_profiles(rows: np.ndarray, profiles: np.ndarray, count: int) -> np.ndarray:
    return np.column_stack((rows, np.eye(count)[profiles]))


def reliability_table(labels: np.ndarray, probabilities: np.ndarray) -> list[ReliabilityBand]:
    edges = (0.0, 0.10, 0.20, 0.35, 0.50, 1.0)
    assignments = np.searchsorted(edges[1:-1], probabilities, side="right")
    bands = []
    for index, (low, high) in enumerate(zip(edges, edges[1:])):
        in_band = assignments == index
        if in_band.any():
            bands.append(ReliabilityBand(
                f"{low:.0%}–{high:.0%}", int(in_band.sum()),
                float(probabilities[in_band].mean()), float(labels[in_band].mean()),
            ))
    return bands


def train_models() -> Models:
    rows, approval, delinquent = synthetic_data()
    train, test = train_test_split(
        np.arange(len(rows)), test_size=0.20, random_state=SEED, stratify=approval,
    )
    train_rows, test_rows = rows[train], rows[test]
    profile_model = make_pipeline(StandardScaler(), KMeans(n_clusters=3, n_init=10, random_state=SEED))
    profile_model.fit(train_rows[:, PROFILE_COLUMNS])
    scaler, kmeans = profile_model.steps[0][1], profile_model.steps[1][1]
    centers = scaler.inverse_transform(kmeans.cluster_centers_)
    # More DTI and utilization, and less coverage, put a center under more debt pressure.
    order = np.argsort(kmeans.cluster_centers_ @ np.array([1, -1, 1]))
    names = np.empty(len(centers), dtype=object)
    names[order] = ("Lower debt pressure", "Moderate debt pressure", "Higher debt pressure")

    train_profiles = assign_profiles(profile_model, train_rows)
    counts = np.bincount(train_profiles, minlength=len(names))
    profile_training_counts = {int(index): int(counts[index]) for index in order}
    train_augmented = with_profiles(train_rows, train_profiles, len(names))
    test_augmented = with_profiles(test_rows, assign_profiles(profile_model, test_rows), len(names))
    tree_options = dict(max_depth=7, min_samples_leaf=8, random_state=SEED)
    tree = DecisionTreeClassifier(**tree_options).fit(train_augmented, approval[train])
    baseline_tree = DecisionTreeClassifier(**tree_options).fit(train_rows, approval[train])
    profile_nodes = np.flatnonzero(tree.tree_.feature >= len(FEATURE_NAMES))
    test_paths = tree.decision_path(test_augmented)
    profile_path_count = np.count_nonzero(test_paths[:, profile_nodes].getnnz(axis=1))

    risk_model = GaussianNB().fit(train_rows, delinquent[train])
    probability = risk_model.predict_proba(test_rows)[:, 1]
    evaluation = Evaluation(
        profile_matrix=confusion_matrix(approval[test], tree.predict(test_augmented), labels=[0, 1]),
        baseline_matrix=confusion_matrix(approval[test], baseline_tree.predict(test_rows), labels=[0, 1]),
        profile_split_count=len(profile_nodes),
        profile_path_count=int(profile_path_count),
        brier=brier_score_loss(delinquent[test], probability),
        baseline_brier=brier_score_loss(delinquent[test], np.full(len(test), delinquent[train].mean())),
        reliability=reliability_table(delinquent[test], probability),
    )
    # The projection is for display. Fit it on the same standardized training features as K-means.
    standardized = scaler.transform(train_rows[:, PROFILE_COLUMNS])
    pca = PCA(n_components=2, svd_solver="full").fit(standardized)
    sample = np.random.default_rng(SEED).choice(len(train_rows), size=300, replace=False)
    projection = ClusterProjection(
        pca, pca.transform(standardized[sample]), train_profiles[sample],
        pca.transform(kmeans.cluster_centers_),
    )
    return Models(
        profile_model, tuple(names), centers, tree, baseline_tree, risk_model, evaluation,
        projection, profile_training_counts,
    )


@dataclass(frozen=True)
class DecisionStep:
    feature: str
    value: float
    threshold: float
    operator: str
    node_id: int


def predict_with_path(
    model: DecisionTreeClassifier, row: np.ndarray, feature_names: tuple[str, ...],
) -> tuple[str, list[DecisionStep]]:
    # scikit-learn uses float32 features to traverse the tree.
    features = np.asarray(row, dtype=np.float32).reshape(1, -1)
    prediction = OUTCOMES[model.predict(features)[0]]
    visited = set(model.decision_path(features).indices)
    tree = model.tree_
    steps = []
    node = 0
    while tree.children_left[node] != tree.children_right[node]:
        feature = tree.feature[node]
        left, right = tree.children_left[node], tree.children_right[node]
        goes_left = left in visited
        steps.append(DecisionStep(
            feature_names[feature], float(features[0, feature]), float(tree.threshold[node]),
            "≤" if goes_left else ">", int(node),
        ))
        node = left if goes_left else right
    return prediction, steps


@dataclass(frozen=True)
class Assessment:
    payment: float
    features: FinancialFeatures
    profile: int
    profile_point: tuple[float, float]
    decision: str
    path: list[DecisionStep]
    risk: float
    tree_values: tuple[float, ...]


def assess(models: Models, application: Application) -> Assessment:
    payment, features = application_features(application)
    row = np.array([features])
    profile = assign_profiles(models.profile_model, row)
    scaler = models.profile_model.named_steps["standardscaler"]
    standardized = scaler.transform(row[:, PROFILE_COLUMNS])
    pc1, pc2 = models.cluster_projection.pca.transform(standardized)[0]
    tree_row = with_profiles(row, profile, len(models.profile_names))
    decision, path = predict_with_path(models.tree, tree_row, models.tree_feature_names)
    risk = float(models.risk_model.predict_proba(row)[0, 1])
    return Assessment(
        payment, features, int(profile[0]), (float(pc1), float(pc2)),
        decision, path, risk, tuple(tree_row[0].astype(np.float32).tolist()),
    )
