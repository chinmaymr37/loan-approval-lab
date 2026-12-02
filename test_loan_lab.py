from dataclasses import replace
from pathlib import Path
import unittest
from xml.etree import ElementTree

import numpy as np
from sklearn.metrics import brier_score_loss, confusion_matrix
from sklearn.model_selection import train_test_split
from streamlit.testing.v1 import AppTest

from approval_advisor import ScenarioBounds, find_paths, loan_to_value
from approval_tree import approval_tiers, approval_tree_html, diagram_positions
from cluster_map import cluster_map_svg
from loan_model import (
    DEMOS,
    FEATURE_NAMES,
    PROFILE_COLUMNS,
    SEED,
    FinancialFeatures,
    application_features,
    assess,
    assign_profiles,
    fictional_label,
    synthetic_data,
    train_models,
    with_profiles,
)


class LoanModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.models = train_models()

    def test_advisor_collateral_and_input_validation(self):
        self.assertIsNone(loan_to_value(120_000, None))
        self.assertAlmostEqual(loan_to_value(120_000, 150_000), 0.8)
        with self.assertRaisesRegex(ValueError, "principal must be positive"):
            loan_to_value(0, 150_000)
        for collateral in (0, -1, float("inf"), float("nan")):
            with self.subTest(collateral=collateral), self.assertRaisesRegex(ValueError, "positive collateral"):
                loan_to_value(120_000, collateral)
        original = DEMOS[0][1]
        with self.assertRaisesRegex(ValueError, "principal floor"):
            find_paths(self.models, original, ScenarioBounds(0, 36, original.liquid_savings, 10))
        long_term = replace(original, term_months=72)
        with self.assertRaisesRegex(ValueError, "at least as long"):
            find_paths(self.models, long_term, ScenarioBounds(60_000, 60, original.liquid_savings, 10))
        result = find_paths(self.models, long_term, ScenarioBounds(60_000, 84, original.liquid_savings, 40))
        self.assertGreater(result.checked, 1)
        self.assertTrue(all(72 <= r.scenario.application.term_months <= 84 for r in result.recommendations))

    def test_advisor_paths_round_trip_through_assessment(self):
        original = DEMOS[0][1]
        self.assertEqual(assess(self.models, original).decision, "Denied")
        bounds = ScenarioBounds(60_000, 60, original.liquid_savings, 10)
        result = find_paths(self.models, original, bounds, 150_000)
        self.assertGreater(result.approved, 3)
        self.assertLess(result.approved, result.checked)
        self.assertEqual([r.name for r in result.recommendations], ["Bank-first", "Customer-first", "Balanced"])
        self.assertEqual(result, find_paths(self.models, original, bounds, 150_000))
        candidates = {r.scenario.application for r in result.recommendations}
        self.assertEqual(len(candidates), 3)
        for recommendation in result.recommendations:
            scenario = recommendation.scenario
            candidate = scenario.application
            with self.subTest(path=recommendation.name):
                self.assertTrue(bounds.min_principal <= candidate.principal <= original.principal)
                self.assertTrue(original.term_months <= candidate.term_months <= bounds.max_term_months)
                self.assertTrue(bounds.min_utilization <= candidate.utilization_percent <= original.utilization_percent)
                self.assertEqual(replace(
                    candidate, principal=original.principal, term_months=original.term_months,
                    utilization_percent=original.utilization_percent,
                ), original)
                assessment = assess(self.models, candidate)
                self.assertEqual(assessment.decision, "Approved")
                self.assertEqual(assessment.payment, scenario.payment)
                self.assertEqual(assessment.features, scenario.features)
                self.assertEqual(assessment.profile, scenario.profile)
                self.assertAlmostEqual(assessment.risk, scenario.risk)
                self.assertAlmostEqual(scenario.ltv, candidate.principal / 150_000)
                self.assertTrue(0 <= scenario.bank_penalty <= 1)
                self.assertTrue(0 <= scenario.effort <= 1)

    def test_advisor_valid_tight_bounds_return_no_paths(self):
        original = DEMOS[0][1]
        result = find_paths(self.models, original, ScenarioBounds(
            original.principal - 1, original.term_months, original.liquid_savings, original.utilization_percent,
        ))
        self.assertGreater(result.checked, 1)
        self.assertEqual(result.approved, 0)
        self.assertEqual(result.recommendations, ())

    def test_applicant_inputs_and_amortization(self):
        application = DEMOS[0][1]
        for field, invalid_value in (
            ("income", 0), ("existing_debt", -1), ("principal", 0), ("term_months", 0),
            ("term_months", 1.5), ("missed_payments", -1), ("missed_payments", 1.5),
            ("liquid_savings", -1), ("utilization_percent", -1), ("utilization_percent", float("nan")),
            ("history_months", -1), ("history_months", 1.5),
        ):
            with self.subTest(field=field, value=invalid_value), self.assertRaises(ValueError):
                application_features(replace(application, **{field: invalid_value}))

        payment, features = application_features(replace(
            application, existing_debt=0, principal=1_000, term_months=1, liquid_savings=2_020
        ))
        self.assertAlmostEqual(payment, 1_010)
        self.assertAlmostEqual(features.dti, 1_010 / application.income)
        self.assertAlmostEqual(features.coverage, 2)
        rate = 0.01
        payment, _ = application_features(application)
        self.assertAlmostEqual(
            payment, application.principal * rate / (1 - (1 + rate) ** -application.term_months),
            places=8,
        )

    def test_fictional_policy_boundaries(self):
        for inputs, expected in (
            ((0.4001, 1, 4, 0.30, 36), 0), ((0.25, 2, 4, 0.30, 36), 0),
            ((0.30, 1, 0, 0.95, 0), 1), ((0.3001, 1, 0, 0.95, 0), 0),
            ((0.40, 1, 1.99, 0.50, 36), 0), ((0.40, 1, 2, 0.50, 0), 1),
            ((0.40, 1, 2, 0.5001, 23), 0), ((0.40, 1, 2, 0.80, 24), 1),
            ((0.40, 1, 2, 0.8001, 24), 0), ((0.40, 1, 2, 1.10, 24), 0),
        ):
            with self.subTest(inputs=inputs):
                self.assertEqual(fictional_label(FinancialFeatures(*inputs)), expected)

    def test_shared_holdout_and_stochastic_risk(self):
        rows, approval, delinquent = synthetic_data()
        self.assertEqual(rows.shape, (4_800, 5))
        for first, repeated in zip((rows, approval, delinquent), synthetic_data()):
            np.testing.assert_array_equal(first, repeated)
        for decision in (0, 1):
            self.assertEqual(set(delinquent[approval == decision]), {0, 1})

        train, test = train_test_split(
            np.arange(len(rows)), test_size=0.20, random_state=SEED, stratify=approval,
        )
        models = self.models
        scaler = models.profile_model.named_steps["standardscaler"]
        self.assertEqual(scaler.n_samples_seen_, len(train))
        np.testing.assert_allclose(scaler.mean_, rows[train][:, PROFILE_COLUMNS].mean(axis=0))
        train_profiles = assign_profiles(models.profile_model, rows[train])
        self.assertEqual(sum(models.profile_training_counts.values()), len(train))
        for index, count in models.profile_training_counts.items():
            self.assertEqual(count, np.count_nonzero(train_profiles == index))
        np.testing.assert_allclose(
            models.centers,
            scaler.inverse_transform(models.profile_model.named_steps["kmeans"].cluster_centers_),
        )
        projection = models.cluster_projection
        standardized_train = scaler.transform(rows[train][:, PROFILE_COLUMNS])
        sample = np.random.default_rng(SEED).choice(len(train), size=300, replace=False)
        self.assertEqual(projection.pca.n_samples_, len(train))
        np.testing.assert_allclose(projection.pca.mean_, standardized_train.mean(axis=0))
        np.testing.assert_allclose(projection.sample_points, projection.pca.transform(standardized_train[sample]))
        np.testing.assert_array_equal(
            projection.sample_profiles, assign_profiles(models.profile_model, rows[train][sample]),
        )
        np.testing.assert_allclose(
            projection.centroid_points,
            projection.pca.transform(models.profile_model.named_steps["kmeans"].cluster_centers_),
        )
        profiles = assign_profiles(models.profile_model, rows[test])
        augmented = with_profiles(rows[test], profiles, len(models.profile_names))
        self.assertEqual(len(models.profile_names), 3)
        np.testing.assert_array_equal(augmented[:, len(FEATURE_NAMES):].sum(axis=1), 1)
        self.assertEqual(models.tree.tree_.n_node_samples[0], len(train))
        self.assertEqual(models.baseline_tree.tree_.n_node_samples[0], len(train))
        for model, predictors, matrix in (
            (models.tree, augmented, models.evaluation.profile_matrix),
            (models.baseline_tree, rows[test], models.evaluation.baseline_matrix),
        ):
            np.testing.assert_array_equal(matrix, confusion_matrix(approval[test], model.predict(predictors)))
        profile_nodes = np.flatnonzero(models.tree.tree_.feature >= len(FEATURE_NAMES))
        self.assertEqual(models.evaluation.profile_split_count, len(profile_nodes))
        paths = models.tree.decision_path(augmented)[:, profile_nodes]
        self.assertEqual(models.evaluation.profile_path_count, np.count_nonzero(paths.getnnz(axis=1)))

        self.assertEqual(models.risk_model.n_features_in_, len(FEATURE_NAMES))
        self.assertEqual(models.risk_model.class_count_.sum(), len(train))
        probability = models.risk_model.predict_proba(rows[test])[:, 1]
        self.assertAlmostEqual(models.evaluation.brier, brier_score_loss(delinquent[test], probability))
        self.assertAlmostEqual(
            models.evaluation.baseline_brier,
            brier_score_loss(delinquent[test], np.full(len(test), delinquent[train].mean())),
        )
        bands = models.evaluation.reliability
        self.assertEqual(sum(band.count for band in bands), len(test))
        self.assertAlmostEqual(sum(band.count * band.observed for band in bands), delinquent[test].sum())
        self.assertAlmostEqual(sum(band.count * band.predicted for band in bands), probability.sum())

    def test_presets_and_actual_tree_paths(self):
        self.assertEqual(replace(DEMOS[2][1], history_months=36), DEMOS[3][1])
        models = self.models
        presets = []
        for (name, application), expected in zip(DEMOS, ("Denied", "Approved", "Denied", "Approved", "Approved")):
            with self.subTest(preset=name):
                result = assess(models, application)
                presets.append(result)
                self.assertEqual(result.decision, expected)
                self.assertGreaterEqual(result.risk, 0)
                self.assertLessEqual(result.risk, 1)
                tree = models.tree.tree_
                node = 0
                for step in result.path:
                    self.assertEqual(step.node_id, node)
                    self.assertEqual(step.feature, models.tree_feature_names[tree.feature[node]])
                    self.assertEqual(step.threshold, tree.threshold[node])
                    if step.operator == "≤":
                        self.assertLessEqual(step.value, step.threshold)
                        node = tree.children_left[node]
                    else:
                        self.assertGreater(step.value, step.threshold)
                        node = tree.children_right[node]
                row = with_profiles(np.array([result.features]), np.array([result.profile]), 3)
                self.assertEqual(node, models.tree.apply(row)[0])
                self.assertLessEqual(len(result.path), models.tree.get_depth())
                scaler = models.profile_model.named_steps["standardscaler"]
                kmeans = models.profile_model.named_steps["kmeans"]
                standardized = scaler.transform(np.array([result.features])[:, PROFILE_COLUMNS])
                distances = np.linalg.norm(standardized - kmeans.cluster_centers_, axis=1)
                self.assertEqual(result.profile, int(distances.argmin()))
        self.assertLessEqual(models.tree.get_depth(), 7)
        self.assertLess(len(presets[4].path), len(presets[3].path))
        self.assertAlmostEqual(presets[2].features.coverage, 3)
        self.assertTrue(0.31 <= presets[2].features.dti <= 0.35)
        self.assertEqual(presets[2].profile, presets[3].profile)

    def test_approval_diagram_follows_fitted_nodes_on_both_branches(self):
        models = self.models
        tree = models.tree.tree_
        early = approval_tiers(models, assess(models, DEMOS[-1][1]))
        self.assertEqual([len(tier) for tier in early], [1, 2, 4])
        self.assertEqual(early[1][0].label, "At most one missed payment?")
        self.assertEqual([node.label for node in early[2][:2]], ["Approved", "Denied"])
        self.assertEqual(early[2][-1].kind, "continuation")
        for _, application in DEMOS:
            result = assess(models, application)
            tiers = approval_tiers(models, result)
            nodes = [node for tier in tiers for node in tier]
            rendered = approval_tree_html(tiers)
            self.assertEqual(rendered.count('name="approval-tree-pin"'), len(nodes))
            self.assertEqual([n.node_id for n in nodes if n.reached and n.kind == "question"],
                             [step.node_id for step in result.path])
            leaf = [node for node in nodes if node.reached and node.kind == "leaf"]
            self.assertEqual([node.label for node in leaf], [result.decision])
            self.assertIn(f"Outcome {result.decision}. Reached.", rendered)
            positions = diagram_positions(tiers)
            for tier in tiers:
                for left, right in zip(tier, tier[1:]):
                    lx, _, lw = positions[left.node_id]
                    rx, _, rw = positions[right.node_id]
                    self.assertLess(lx + lw / 2, rx - rw / 2)
            for node in nodes:
                if node.parent is not None:
                    child = tree.children_left if node.answer == "Yes" else tree.children_right
                    self.assertEqual(node.node_id, child[node.parent])
                if node.kind == "question":
                    self.assertEqual([n.answer for n in nodes if n.parent == node.node_id], ["Yes", "No"])
                if not node.reached:
                    self.assertIn("Not reached.", node.detail)

    def test_cluster_map_connects_the_projected_applicant_and_assigned_centroid(self):
        models = self.models
        application = DEMOS[2][1]
        first = assess(models, application)
        changed = assess(models, replace(application, utilization_percent=40))
        moved = assess(models, replace(application, liquid_savings=13_000))
        self.assertNotEqual(first.profile, changed.profile)
        self.assertNotEqual(first.profile_point, changed.profile_point)
        self.assertNotEqual(first.profile_point, moved.profile_point)
        for result in (first, changed, moved):
            standardized = models.profile_model.named_steps["standardscaler"].transform(
                np.array([result.features])[:, PROFILE_COLUMNS]
            )
            np.testing.assert_allclose(result.profile_point, models.cluster_projection.pca.transform(standardized)[0])
            for compact in (False, True):
                root = ElementTree.fromstring(cluster_map_svg(models, result, compact=compact))
                description = root.find("{http://www.w3.org/2000/svg}desc").text
                self.assertIn(models.profile_names[result.profile], description)
                self.assertNotRegex(description.lower(), r"distance|units away")
                find = lambda name: root.find(f".//*[@class='{name}']")
                self.assertEqual(len(root.findall(".//*[@class='map-dot']")), 300)
                self.assertEqual(len(root.findall(".//*[@class='map-halo']")), 3)
                self.assertEqual(len(root.findall(".//*[@class='map-group-label']")), 3)
                self.assertEqual(len(root.findall(".//*[@class='map-centroid-leader']")), 3)
                applicant = find("map-applicant")
                connector = find("map-assignment")
                centroid = next(
                    item for item in root.findall(".//*[@class='map-centroid']")
                    if int(item.get("data-profile")) == result.profile
                )
                center_xy = centroid.get("transform").removeprefix("translate(").removesuffix(")").split()
                self.assertEqual([connector.get("x1"), connector.get("y1")], [applicant.get("cx"), applicant.get("cy")])
                self.assertEqual([connector.get("x2"), connector.get("y2")], center_xy)
                self.assertEqual(connector.get("stroke-dasharray"), "5 3")
                self.assertEqual(find("map-applicant-label").text, "Current applicant")
                self.assertTrue(find("map-applicant-leader").get("d").startswith(
                    f"M{applicant.get('cx')} {applicant.get('cy')}"
                ))


class StreamlitTests(unittest.TestCase):
    def test_denied_application_advisor_search_and_load(self):
        app = AppTest.from_file(str(Path(__file__).with_name("app.py")), default_timeout=30).run()

        def click(label):
            next(button for button in app.button if button.label == label).click().run()
            self.assertFalse(app.exception)

        self.assertNotIn("Paths to Approval", [button.label for button in app.button])
        click("12-month term")
        click("Evaluate application")
        self.assertEqual(app.warning[0].value, "Model prediction · Denied")
        click("Paths to Approval")
        app.radio(key="color_theme").set_value("Dark").run()
        collateral = next(widget for widget in app.number_input if widget.label == "Collateral value (optional)")
        collateral.set_value(0.0)
        click("Find approval paths")
        self.assertIn("positive collateral", app.error[0].value)
        collateral = next(widget for widget in app.number_input if widget.label == "Collateral value (optional)")
        collateral.set_value(None)
        for checkbox in app.checkbox:
            checkbox.uncheck()
        click("Find approval paths")
        self.assertTrue(any("No approved scenario" in item.value for item in app.info))
        self.assertTrue(any(item.value == "Original LTV · Unavailable" for item in app.caption))
        for checkbox in app.checkbox:
            checkbox.check()
        click("Find approval paths")
        self.assertEqual([item.value for item in app.subheader if item.value in (
            "Bank-first", "Customer-first", "Balanced",
        )], ["Bank-first", "Customer-first", "Balanced"])
        self.assertEqual(sum(button.label == "Load This Scenario" for button in app.button), 3)
        collateral = next(widget for widget in app.number_input if widget.label == "Collateral value (optional)")
        collateral.set_value(150_000.0)
        click("Find approval paths")
        self.assertTrue(any(item.value == "Original LTV · 80.00%" for item in app.caption))
        result, original_ltv = app.session_state["advisor_search"]
        self.assertAlmostEqual(original_ltv, 0.8)
        chosen = result.recommendations[0].scenario.application
        click("Load This Scenario")
        self.assertEqual(app.session_state["evaluated_application"], chosen)
        self.assertEqual(app.number_input(key="principal").value, chosen.principal)
        self.assertEqual(app.number_input(key="term_months").value, chosen.term_months)
        self.assertEqual(app.number_input(key="liquid_savings").value, chosen.liquid_savings)
        self.assertEqual(app.number_input(key="utilization_percent").value, chosen.utilization_percent)
        self.assertEqual(app.radio(key="color_theme").value, "Dark")
        self.assertEqual(app.success[0].value, "Model prediction · Approved")
        self.assertFalse(any(button.label in ("Paths to Approval", "Load This Scenario") for button in app.button))
        rendered = " ".join(element.proto.body for element in app.get("html"))
        self.assertIn("Outcome Approved. Reached.", rendered)
        self.assertIn('class="cluster-map cluster-map--wide"', rendered)
        click("12-month term")
        click("Evaluate application")
        click("Paths to Approval")
        self.assertFalse(any(button.label == "Load This Scenario" for button in app.button))

    def test_presets_submission_evaluation_and_manual_validation(self):
        app = AppTest.from_file(str(Path(__file__).with_name("app.py")), default_timeout=30).run()

        def click(label):
            next(button for button in app.button if button.label == label).click().run()
            self.assertFalse(app.exception)

        def rendered_map():
            return next((element.proto.body for element in app.get("html")
                         if 'class="cluster-map cluster-map--wide"' in element.proto.body), None)

        def assert_cluster_display():
            text = " ".join(element.value for group in (app.caption, app.markdown, app.subheader) for element in group)
            self.assertIn("Assigned group **", text)
            self.assertNotRegex(text.lower(), r"distance|units away")
            self.assertNotIn("units away", rendered_map().lower())
            self.assertEqual(len(app.table), 4)

        self.assertFalse(app.exception)
        self.assertEqual(len(app.number_input), 8)
        self.assertEqual(len(app.metric), 0)
        theme = app.radio(key="color_theme")
        self.assertEqual(theme.value, "Light")
        expected = (
            ("Denied", "10,661.85", "41.32%", "2.90 months"),
            ("Approved", "5,648.82", "31.30%", "3.83 months"),
            ("Denied", "5,648.82", "33.30%", "3.00 months"),
            ("Approved", "5,648.82", "33.30%", "3.00 months"),
            ("Approved", "5,648.82", "27.30%", "0.00 months"),
        )
        for (name, application), (decision, payment, dti, coverage) in zip(DEMOS, expected):
            with self.subTest(preset=name):
                click(name)
                self.assertEqual(app.number_input(key="history_months").value, application.history_months)
                self.assertEqual(app.number_input(key="term_months").value, application.term_months)
                self.assertEqual(len(app.metric), 0)
                click("Evaluate application")
                status = app.success if decision == "Approved" else app.warning
                self.assertEqual(status[0].value, f"Model prediction · {decision}")
                metrics = {item.label: item.value for item in app.metric}
                self.assertEqual(metrics["Estimated monthly payment"], payment)
                self.assertEqual(metrics["Projected DTI"], dti)
                self.assertEqual(metrics["Savings coverage"], coverage)
                self.assertIn("Estimated simulated delinquency risk", metrics)
                self.assertTrue(any("Applicant profile" in item.value for item in app.markdown))
                rendered = " ".join(element.proto.body for element in app.get("html"))
                self.assertIn(f"Outcome {decision}. Reached.", rendered)
                self.assertIn("Interactive approval tree", rendered)
                self.assertTrue(rendered_map())
                self.assertLess(rendered.index("Interactive approval tree"), rendered.index('class="cluster-map '))
                assert_cluster_display()

        self.assertEqual(app.table[-2].value.to_numpy().sum(), 960)
        self.assertEqual(app.table[-1].value["Applications"].sum(), 960)
        averages = app.table[0].value
        self.assertEqual(list(averages.columns), [
            "Training applications", "Average projected DTI", "Average savings coverage (months)",
            "Average revolving credit usage",
        ])
        self.assertEqual(averages.to_dict("index"), {
            "Lower debt pressure": dict(zip(averages.columns, ["646", "39.12%", "7.63", "50.79%"])),
            "Moderate debt pressure": dict(zip(averages.columns, ["1,511", "39.26%", "2.41", "23.04%"])),
            "Higher debt pressure": dict(zip(averages.columns, ["1,683", "38.73%", "2.29", "74.75%"])),
        })
        click("12-month credit history")
        self.assertIsNone(rendered_map())
        click("Evaluate application")
        initial_map = rendered_map()
        app.number_input(key="utilization_percent").set_value(40.0)
        click("Evaluate application")
        edited_map = rendered_map()
        self.assertNotEqual(initial_map, edited_map)
        self.assertTrue(any("Assigned group **Moderate debt pressure**" in item.value for item in app.markdown))
        app.number_input(key="liquid_savings").set_value(13_000.0)
        click("Evaluate application")
        self.assertNotEqual(edited_map, rendered_map())
        click("Early approval")
        click("Evaluate application")
        app.radio(key="color_theme").set_value("Dark").run()
        self.assertFalse(app.exception)
        self.assertTrue(any("lab-heading lab-dark-mode" in e.proto.body for e in app.get("html")))
        assert_cluster_display()
        self.assertEqual(app.success[0].value, "Model prediction · Approved")
        app.number_input(key="missed_payments").set_value(2)
        click("Evaluate application")
        self.assertEqual(app.warning[0].value, "Model prediction · Denied")
        self.assertTrue(any("Outcome Denied. Reached." in e.proto.body for e in app.get("html")))
        app.radio(key="color_theme").set_value("Light").run()
        self.assertFalse(app.exception)
        self.assertFalse(any("lab-heading lab-dark-mode" in e.proto.body for e in app.get("html")))
        assert_cluster_display()
        self.assertEqual(app.warning[0].value, "Model prediction · Denied")
        app.number_input(key="income").set_value(0.0)
        click("Evaluate application")
        self.assertEqual(app.error[0].value, "Gross monthly income must be positive.")
        self.assertEqual(len(app.metric), 0)
        self.assertIsNone(rendered_map())


if __name__ == "__main__":
    unittest.main()
