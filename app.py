"""Local Streamlit interface for the fictional loan models."""

from base64 import b64encode
from dataclasses import asdict
from html import escape
from pathlib import Path

import pandas as pd
import streamlit as st

from advisor_view import show_advisor
from approval_tree import approval_tiers, approval_tree_html
from cluster_map import cluster_map_svg
from loan_model import (
    ANNUAL_RATE,
    DEMOS,
    PROFILE_PREFIX,
    Application,
    Assessment,
    DecisionStep,
    Models,
    assess,
    train_models,
)


@st.cache_resource
def get_models() -> Models:
    return train_models()


def load_demo(application: Application) -> None:
    st.session_state.update(asdict(application))
    st.session_state.pop("evaluated_application", None)
    reset_advisor()


def reset_advisor() -> None:
    st.session_state.pop("advisor_open", None)
    st.session_state.pop("advisor_search", None)
    st.session_state.advisor_version = st.session_state.get("advisor_version", 0) + 1


def load_scenario(application: Application) -> None:
    st.session_state.update(asdict(application))
    st.session_state.evaluated_application = application
    reset_advisor()


def format_condition(step: DecisionStep) -> tuple[str, str]:
    if step.feature.startswith(PROFILE_PREFIX):
        profile = step.feature.removeprefix(PROFILE_PREFIX)
        membership = "Yes" if step.value else "No"
        return f"Is the profile {profile}?", f"{membership} ({step.value:.0f} {step.operator} {step.threshold:g})"
    if step.feature in ("Projected DTI", "Revolving utilization"):
        value = f"{step.value:.6%}"
        threshold = f"{step.threshold:.6%}"
    elif step.feature == "Savings coverage":
        value = f"{step.value:.6g}"
        threshold = f"{step.threshold:.6g}"
    else:
        value = f"{step.value:.0f}"
        threshold = f"{step.threshold!r}"
    if value == threshold and step.value != step.threshold:
        value, threshold = repr(step.value), repr(step.threshold)
        if step.feature in ("Projected DTI", "Revolving utilization"):
            return f"{step.feature} (ratio)", f"{value} {step.operator} {threshold}"
    units = {"Savings coverage": " (months)", "Credit history": " (months)"}
    return step.feature + units.get(step.feature, ""), f"{value} {step.operator} {threshold}"


def main() -> None:
    st.set_page_config(page_title="Loan Approval Lab", layout="wide")
    st.html(Path(__file__).with_name("workspace.css"))
    theme_class = "lab-dark-mode" if st.session_state.get("color_theme") == "Dark" else ""
    with st.container(
        key="lab-banner", horizontal=True, horizontal_alignment="distribute",
        vertical_alignment="center",
    ):
        st.html(
            f"""
            <div class="lab-heading {theme_class}">
                <h1>Loan Approval Lab</h1>
                <p>Synthetic course demo for loan approval and repayment risk.</p>
            </div>
            """,
            width="content",
        )
        st.html(
            f"""
            <div class="lab-rate">
                <strong>{ANNUAL_RATE:.0%} annual interest</strong>
                <span>Fixed, compounded monthly</span>
            </div>
            """,
            width="content",
        )
        st.radio("Color theme", ("Light", "Dark"), horizontal=True, key="color_theme", width="content")

    for key, value in asdict(DEMOS[1][1]).items():
        st.session_state.setdefault(key, value)

    with st.container(key="sample-applications"):
        st.header("Try a sample application", anchor=False)
        st.caption("Choose a preset to fill the form, then select Evaluate application.")
        with st.container(horizontal=True, key="sample-buttons"):
            for label, application in DEMOS:
                st.button(label, on_click=load_demo, args=(application,))

    entry, results = st.columns([1.06, 1], gap="medium")
    with entry.container(key="application-panel"):
        st.header("Application details", anchor=False)
        st.caption("Use the same currency for all amounts.")
        show_application_form()

    models = get_models()
    assessment = None
    with results.container(key="results-panel"):
        st.header("Application result", anchor=False)
        application = st.session_state.get("evaluated_application")
        if application is None:
            with st.container(key="result-empty"):
                st.write("Evaluate an application to see its approval decision, profile, and estimated risk.")
        else:
            try:
                assessment = assess(models, application)
            except ValueError as error:
                st.error(str(error))
            else:
                show_result(models, assessment)

    if assessment is not None and assessment.decision == "Denied":
        show_advisor(models, application, assessment, load_scenario)

    st.header("Decision details", anchor="decision-details")
    if assessment is None:
        st.caption("Evaluate an application to see the fitted tree path.")
    else:
        show_decision_details(models, assessment)
        show_cluster_map(models, assessment)

    with st.expander("Training and held-out evaluation"):
        approval, repayment = st.tabs(["Approval model", "Repayment risk"])
        with approval:
            show_approval_evaluation(models)
        with repayment:
            show_risk_evaluation(models)
        st.caption("All training and evaluation data are simulated. Real lending performance is unknown.")


def show_application_form() -> None:
    with st.form("application", border=False):
        left, right = st.columns(2)
        with left:
            st.markdown("### Income and loan")
            income = st.number_input("Gross monthly income", min_value=0.0, key="income")
            existing_debt = st.number_input(
                "Existing monthly debt payments", min_value=0.0, key="existing_debt"
            )
            principal = st.number_input("Requested principal", min_value=0.0, key="principal")
            term = st.number_input("Repayment term in months", min_value=1, key="term_months")
        with right:
            st.markdown("### Savings and credit")
            savings = st.number_input("Liquid savings available", min_value=0.0, key="liquid_savings")
            utilization = st.number_input(
                "Revolving credit utilization (%)", min_value=0.0,
                key="utilization_percent",
                help="Usage as a share of the revolving credit limit. Above 100% means over the limit.",
            )
            history = st.number_input("Credit history in months", min_value=0, key="history_months")
            missed = st.number_input(
                "Missed credit payments in the last 12 months", min_value=0, key="missed_payments"
            )
        if st.form_submit_button("Evaluate application", type="primary", width="stretch"):
            reset_advisor()
            st.session_state.evaluated_application = Application(
                income, existing_debt, principal, term, missed, savings, utilization, history,
            )


def show_approval_evaluation(models: Models) -> None:
    evaluation = models.evaluation
    total = evaluation.profile_matrix.sum()
    st.markdown("**Fictional approval policy**")
    st.markdown(
        "1. Deny above 40% projected DTI or with at least two missed payments.\n"
        "2. Approve at or below 30% DTI after those checks.\n"
        "3. In the middle DTI band, deny below two months of savings coverage or above "
        "80% utilization. Approve through 50% utilization. For the remaining cases, "
        "approve with at least 24 months of credit history."
    )
    st.markdown("**Approval tree comparison**")
    st.write(
        f"Both trees trained on {models.tree.tree_.n_node_samples[0]:,} applications and used the "
        f"same {total:,} held-out applications. Agreement measures matches to the fictional policy."
    )
    st.table(pd.DataFrame([
        {
            "Approval tree": name, "Depth": tree.get_depth(),
            "Fictional labels matched": f"{matrix.trace():,} / {total:,}",
            "Agreement": f"{matrix.trace() / total:.1%}",
        }
        for name, tree, matrix in (
            ("With profile", models.tree, evaluation.profile_matrix),
            ("Without profile", models.baseline_tree, evaluation.baseline_matrix),
        )
    ]), border="horizontal")
    if evaluation.profile_split_count:
        st.write(
            f"The fitted tree used {evaluation.profile_split_count} splits on a profile. "
            f"{evaluation.profile_path_count:,} of {total:,} held-out paths used one of those splits."
        )
    else:
        st.write(
            f"K-means profile membership was available to the tree. The tree used individual "
            f"financial features in every split, so 0 of {total:,} held-out paths used the profile."
        )
    st.markdown("**Confusion matrix for the tree with profiles**")
    st.table(pd.DataFrame(
        evaluation.profile_matrix,
        index=["Policy denied", "Policy approved"],
        columns=["Predicted denied", "Predicted approved"],
    ), border="horizontal")


def show_risk_evaluation(models: Models) -> None:
    evaluation = models.evaluation
    st.markdown("**Naive Bayes repayment risk**")
    st.write(
        "The outcome is reaching 90 or more days past due within 12 months if the loan is issued. "
        f"The held-out Brier score was {evaluation.brier:.4f}. A constant estimate based on the "
        f"training event rate scored {evaluation.baseline_brier:.4f}. Lower scores are better."
    )
    st.table(pd.DataFrame([
        {"Risk band": band.label, "Applications": band.count,
         "Mean estimated risk": f"{band.predicted:.1%}", "Observed simulation rate": f"{band.observed:.1%}"}
        for band in evaluation.reliability
    ]), border="horizontal")


def show_result(models: Models, result: Assessment) -> None:
    with st.container(key=f"decision-{result.decision.lower()}"):
        if result.decision == "Approved":
            st.success("Model prediction · Approved")
        else:
            st.warning("Model prediction · Denied")

    profile, risk = st.columns(2)
    with profile.container(key="result-profile"):
        st.markdown("**Applicant profile**")
        st.markdown(f"### {models.profile_names[result.profile]}")
        center_dti, center_coverage, center_utilization = models.centers[result.profile]
        st.caption(
            f"K-means center · {center_dti:.1%} DTI, {center_coverage:.1f} months of savings "
            f"coverage, and {center_utilization:.1%} revolving credit utilization."
        )
    with risk.container(key="result-risk"):
        st.metric("Estimated simulated delinquency risk", f"{result.risk:.1%}")
        st.caption("Chance of reaching 90 or more days past due within 12 months if the loan is issued.")

    with st.container(key="loan-estimates"):
        st.markdown("**Loan estimates**")
        payment, dti, savings = st.columns(3)
        payment.metric("Estimated monthly payment", f"{result.payment:,.2f}")
        dti.metric("Projected DTI", f"{result.features.dti:.2%}")
        savings.metric("Savings coverage", f"{result.features.coverage:.2f} months")

    st.markdown("[View decision details](#decision-details)")


def show_cluster_map(models: Models, result: Assessment) -> None:
    with st.container(key="cluster-map-panel"):
        st.header("Applicant cluster map", anchor=False)
        group = models.profile_names[result.profile]
        st.markdown(f"Assigned group **{group}**")
        st.caption("PC1 and PC2 show a 2D projection of the standardized model inputs.")
        dark = st.session_state.get("color_theme") == "Dark"
        images = []
        description = (
            f"Two-dimensional PCA map with three labeled centroids. The current applicant is "
            f"connected to its assigned group, {group}."
        )
        # Streamlit's HTML sanitizer accepts SVG images as data URLs.
        for variant in ("wide", "compact"):
            svg = cluster_map_svg(models, result, compact=variant == "compact", dark=dark)
            encoded = b64encode(svg.encode()).decode("ascii")
            images.append(
                f'<img class="cluster-map cluster-map--{variant}" alt="{escape(description)}" '
                f'src="data:image/svg+xml;base64,{encoded}">'
            )
        st.html("".join(images))
        st.caption(
            "Dots are training applicants. Diamonds and their halos mark centroids. "
            "The dashed line identifies the applicant’s assigned group."
        )
        with st.container(key="training-cluster-averages"):
            st.subheader("K-means cluster averages", anchor=False)
            st.caption("Counts and fitted centroids use training applications. Averages are in the original units.")
            rows = []
            for index, count in models.profile_training_counts.items():
                dti, coverage, utilization = models.centers[index]
                rows.append({
                    "Profile": models.profile_names[index],
                    "Training applications": f"{count:,}",
                    "Average projected DTI": f"{dti:.2%}",
                    "Average savings coverage (months)": f"{coverage:.2f}",
                    "Average revolving credit usage": f"{utilization:.2%}",
                })
            st.table(pd.DataFrame(rows).set_index("Profile"), border="horizontal")


def show_decision_details(models: Models, result: Assessment) -> None:
    with st.container(key="path-panel"):
        st.subheader("Fitted approval tree path", anchor=False)
        st.caption(
            "Teal shows the applicant’s route. Hover over, focus, or select a node for its detail. "
            "Select it again to unpin it. Scroll sideways on narrow screens."
        )
        st.html(approval_tree_html(approval_tiers(models, result)))
        with st.expander("Read the applicant’s route as text"):
            st.markdown("\n".join(
                f"{index}. **{title}** · {comparison}"
                for index, (title, comparison) in enumerate(map(format_condition, result.path), 1)
            ))
            st.markdown(f"Leaf decision **{result.decision}**")


if __name__ == "__main__":
    main()
