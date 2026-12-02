"""Streamlit controls and comparisons for the local approval advisor."""

from collections.abc import Callable
from sys import float_info

import streamlit as st

from approval_advisor import Recommendation, ScenarioBounds, find_paths, loan_to_value
from loan_model import Application, Assessment, Models


RATIONALE = {
    "Bank-first": "Favors the lowest bank penalty from simulated delinquency risk, savings coverage and LTV when supplied.",
    "Customer-first": "Favors the smallest combined changes to the four adjustable inputs.",
    "Balanced": "Favors a compromise between bank penalty and customer effort.",
}
MAX_WIDGET_INTEGER = 2**53 - 1


def show_advisor(
    models: Models, original: Application, assessment: Assessment,
    load_scenario: Callable[[Application], None],
) -> None:
    if st.button("Paths to Approval", type="primary", key="open-approval-advisor"):
        st.session_state.advisor_open = True
    if not st.session_state.get("advisor_open"):
        return

    version = st.session_state.get("advisor_version", 0)
    with st.container(key="paths-to-approval", border=True):
        st.header("Paths to Approval", anchor=False)
        st.caption(
            "Choose the changes to explore. Income, existing debt, missed payments and credit history stay fixed."
        )
        with st.form(f"path-search-{version}", border=False):
            collateral = st.number_input(
                "Collateral value (optional)", value=None, step=1.0, format="%.2f",
                help="Use the same currency as the loan. Leave blank if no collateral value is available.",
            )
            left, right = st.columns(2)
            with left:
                cut_principal = st.checkbox("Allow a smaller principal", value=True)
                min_principal = st.number_input(
                    "Minimum principal", max_value=original.principal,
                    value=original.principal / 2, format="%.2f",
                )
                extend_term = st.checkbox("Allow a longer term", value=True)
                max_term = st.number_input(
                    "Maximum term (months)", min_value=original.term_months,
                    value=min(MAX_WIDGET_INTEGER, max(60, original.term_months + 12)),
                )
            with right:
                increase_savings = st.checkbox("Allow additional savings", value=True)
                max_savings = st.number_input(
                    "Maximum liquid savings", min_value=original.liquid_savings, format="%.2f",
                    value=min(float_info.max, original.liquid_savings + 3 * (
                        original.existing_debt + assessment.payment
                    )),
                )
                reduce_utilization = st.checkbox("Allow lower utilization", value=True)
                min_utilization = st.number_input(
                    "Minimum credit utilization (%)", min_value=0.0,
                    max_value=original.utilization_percent, value=0.0, format="%.2f",
                )
            st.caption("Only checked changes are searched. The grid includes your current values and selected bounds.")
            submitted = st.form_submit_button("Find approval paths", type="primary")

        if submitted:
            st.session_state.pop("advisor_search", None)
            bounds = ScenarioBounds(
                min_principal if cut_principal else original.principal,
                max_term if extend_term else original.term_months,
                max_savings if increase_savings else original.liquid_savings,
                min_utilization if reduce_utilization else original.utilization_percent,
            )
            try:
                original_ltv = loan_to_value(original.principal, collateral)
                result = find_paths(models, original, bounds, collateral)
            except ValueError as error:
                st.error(str(error))
            else:
                st.session_state.advisor_search = result, original_ltv

        search = st.session_state.get("advisor_search")
        if search is None:
            return
        result, original_ltv = search
        ltv_label = "Unavailable" if original_ltv is None else f"{original_ltv:.2%}"
        st.caption(f"Original LTV · {ltv_label}")
        st.caption(
            f"The fitted tree approved {result.approved:,} of {result.checked:,} valid scenarios "
            "sampled within the last submitted bounds."
        )
        if not result.recommendations:
            st.info("No approved scenario was found in this grid. Unlock a change or widen an allowed bound to search again.")
            return
        if len(result.recommendations) < 3:
            st.caption("The search found fewer than three distinct approved scenarios.")
        for column, recommendation in zip(st.columns(3), result.recommendations):
            with column.container(key=f"advisor-card-{recommendation.name}", border=True):
                show_recommendation(models, original, original_ltv, recommendation, load_scenario, version)
        with st.expander("How paths are ranked"):
            st.markdown(
                "**Bank penalty.** 50% simulated delinquency risk, 30% reserve penalty "
                "(1 ÷ (1 + months of savings coverage)), and 20% LTV penalty (LTV ÷ (1 + LTV)). "
                "With collateral omitted, risk and reserves receive 62.5% and 37.5% of the weight.\n\n"
                "**Customer effort.** The average of principal cut ÷ original principal, extra months ÷ new term, "
                "added savings ÷ (monthly income + added savings), and utilization drop ÷ 100 percentage points "
                "(capped at 1). Locked inputs contribute zero.\n\n"
                "**Balanced.** Each score is scaled from 0 to 1 over the approved grid, then ranked by Euclidean "
                "distance from the lowest possible combination of those scores. Lower scores are better. "
                "Paths are selected in the displayed order, using the next distinct case when a top choice is already shown."
            )
        st.caption("Approval predictions and delinquency estimates use the lab’s fictional simulation.")


def show_recommendation(
    models: Models, original: Application, original_ltv: float | None, recommendation: Recommendation,
    load_scenario: Callable[[Application], None], version: int,
) -> None:
    scenario = recommendation.scenario
    app = scenario.application
    st.subheader(recommendation.name, anchor=False)
    st.caption(RATIONALE[recommendation.name])
    if not recommendation.best_score:
        st.caption("Next distinct choice. A higher-ranked case is already shown.")
    st.success("Model prediction · Approved")
    ltv = (
        f"{scenario.ltv:.2%} ({(scenario.ltv - original_ltv) * 100:+.2f} pp)"
        if scenario.ltv is not None and original_ltv is not None else "Unavailable"
    )
    st.markdown(
        f"- **Principal** {app.principal:,.2f} ({app.principal - original.principal:+,.2f})\n"
        f"- **Term** {app.term_months:,} months ({app.term_months - original.term_months:+,})\n"
        f"- **Savings** {app.liquid_savings:,.2f} ({app.liquid_savings - original.liquid_savings:+,.2f})\n"
        f"- **Utilization** {app.utilization_percent:.2f}% "
        f"({app.utilization_percent - original.utilization_percent:+.2f} pp)\n"
        f"- **LTV** {ltv}\n"
        f"- **Monthly payment** {scenario.payment:,.2f}\n"
        f"- **Projected DTI** {scenario.features.dti:.2%}\n"
        f"- **Savings coverage** {scenario.features.coverage:.2f} months\n"
        f"- **K-means profile** {models.profile_names[scenario.profile]}\n"
        f"- **Simulated delinquency risk** {scenario.risk:.2%}\n"
        f"- **Bank penalty / customer effort** {scenario.bank_penalty:.1%} / {scenario.effort:.1%}"
    )
    st.button(
        "Load This Scenario", key=f"load-scenario-{version}-{recommendation.name}",
        on_click=load_scenario, args=(app,), width="stretch",
    )
