"""Build the visible portion of the fitted approval tree for one assessment."""

from base64 import b64encode
from dataclasses import dataclass
from html import escape
from math import floor

from loan_model import OUTCOMES, PROFILE_PREFIX, Assessment, Models


WIDTH = 1000
TIER = 194
NODE_HEIGHT = 70


@dataclass(frozen=True)
class TreeNode:
    node_id: int
    parent: int | None
    answer: str
    reached: bool
    kind: str
    label: str
    detail: str


def question(feature: str, value: float, cutoff: float) -> tuple[str, str]:
    if feature == "Projected DTI":
        return f"Projected debt-to-income ≤ {cutoff:.2%}?", f"Projected DTI {value:.8%}. Fitted cutoff {cutoff:.8%}."
    if feature == "Revolving utilization":
        return f"Revolving utilization ≤ {cutoff:.2%}?", f"Utilization {value:.8%}. Fitted cutoff {cutoff:.8%}."
    if feature == "Missed payments":
        maximum = floor(cutoff)
        label = "At most one missed payment?" if maximum == 1 else f"At most {maximum} missed payments?"
        return label, f"{value:.0f} missed payments in the last 12 months. Fitted cutoff {cutoff:g}."
    if feature.startswith(PROFILE_PREFIX):
        profile = feature.removeprefix(PROFILE_PREFIX)
        membership = "Yes" if value else "No"
        return f"Outside {profile}?", f"In {profile}? {membership}. Encoded value {value:g}, fitted cutoff {cutoff:g}."
    limit = f"{floor(cutoff)}" if feature == "Credit history" else f"{cutoff:.2f}"
    return f"{feature} ≤ {limit} months?", f"{feature} {value:.8g} months. Fitted cutoff {cutoff:.8g}."


def approval_tiers(models: Models, result: Assessment) -> list[list[TreeNode]]:
    """Expand the real route and one split from every adjacent alternate branch."""
    tree = models.tree.tree_
    route = {step.node_id: step.operator for step in result.path}
    tiers = []
    pending = [(0, None, "", True, True)]
    while pending:
        tier, following = [], []
        for node, parent, answer, reached, expand in pending:
            left, right = int(tree.children_left[node]), int(tree.children_right[node])
            status = "Reached." if reached else "Not reached."
            if left == right:
                outcome = OUTCOMES[models.tree.classes_[tree.value[node][0].argmax()]]
                tier.append(TreeNode(node, parent, answer, reached, "leaf", outcome, f"Outcome {outcome}. {status}"))
                continue

            feature_index = tree.feature[node]
            feature = models.tree_feature_names[feature_index]
            label, detail = question(feature, result.tree_values[feature_index], tree.threshold[node])
            if expand:
                operator = route.get(node)
                following.extend([
                    (left, node, "Yes", reached and operator == "≤", reached),
                    (right, node, "No", reached and operator == ">", reached),
                ])
                tier.append(TreeNode(node, parent, answer, reached, "question", label, f"{detail} {status}"))
            else:
                next_feature = "projected DTI" if feature == "Projected DTI" else feature.lower()
                tier.append(TreeNode(
                    node, parent, answer, reached, "continuation",
                    f"Continue to {next_feature}", f"{label} {detail} {status}",
                ))
        tiers.append(tier)
        pending = following
    return tiers


def diagram_positions(tiers: list[list[TreeNode]]) -> dict[int, tuple[float, int, float]]:
    positions = {}
    for level, tier in enumerate(tiers):
        slots = {1: (230,), 2: (175, 680), 3: (155, 500, 845), 4: (115, 325, 620, 910)}
        centers = slots.get(len(tier), tuple(WIDTH * (i + .5) / len(tier) for i in range(len(tier))))
        desired = [166 if node.kind == "leaf" else 318 for node in tier]
        for index, (node, x) in enumerate(zip(tier, centers)):
            available = min(desired[index], x * 2 - 12, (WIDTH - x) * 2 - 12)
            for neighbor in (index - 1, index + 1):
                if 0 <= neighbor < len(tier):
                    gap = abs(x - centers[neighbor]) - 12
                    if (desired[index] + desired[neighbor]) / 2 > gap:
                        available = min(available, gap)
            positions[node.node_id] = (x, 12 + level * TIER, available)
    return positions


def edge_path(source: float, target: float, top: int, bottom: int) -> str:
    if abs(source - target) < 16:
        return f"M{source:g} {top} L{target:g} {bottom}"
    bend = top + 23
    radius = 8 if target > source else -8
    return (
        f"M{source:g} {top} V{bend - 8} Q{source:g} {bend} {source + radius:g} {bend} "
        f"H{target - radius:g} Q{target:g} {bend} {target:g} {bend + 8} V{bottom}"
    )


def approval_tree_html(tiers: list[list[TreeNode]]) -> str:
    positions = diagram_positions(tiers)
    height = (len(tiers) - 1) * TIER + NODE_HEIGHT + 114
    edges, labels, buttons = [], [], []
    for tier in tiers:
        for node in tier:
            x, y, width = positions[node.node_id]
            state = " reached" if node.reached else ""
            alignment = " right" if x > 790 else ""
            detail_id = f"approval-node-{node.node_id}-detail"
            buttons.append(
                f'<div class="tree-node {node.kind}{state}{alignment}" data-node="{node.node_id}" '
                f'style="left:{x / 10:g}%;top:{y}px;width:{width / 10:g}%">'
                f'<details name="approval-tree-pin"><summary aria-describedby="{detail_id}">'
                f'{escape(node.label)}</summary></details>'
                f'<span class="tree-node-detail" id="{detail_id}">{escape(node.detail)}</span></div>'
            )
            if node.parent is None:
                continue
            px, py, pw = positions[node.parent]
            start = px + (-1 if node.answer == "Yes" else 1) * pw / 6
            color, line_width, marker = ("#1ba99b", 4, "route") if node.reached else ("#a1a1a1", 1.15, "other")
            path = edge_path(start, x, py + NODE_HEIGHT, y - 9)
            edges.append(f'<path d="{path}" fill="none" stroke="{color}" stroke-width="{line_width}" marker-end="url(#{marker})"/>')
            route_text = " · applicant’s route" if node.reached else ""
            labels.append(
                f'<span class="tree-branch{state}" style="left:{x / 10:g}%;top:{py + 142}px">'
                f'{node.answer}{route_text}</span>'
            )

    edge_svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {height}" preserveAspectRatio="none">'
        '<defs><marker id="route" markerUnits="userSpaceOnUse" markerWidth="10" markerHeight="10" '
        'refX="8" refY="5" orient="auto"><path d="M2 1 L8 5 2 9" fill="none" stroke="#1ba99b" stroke-width="2"/></marker>'
        '<marker id="other" markerUnits="userSpaceOnUse" markerWidth="8" markerHeight="8" '
        'refX="6" refY="4" orient="auto"><path d="M1 1 L6 4 1 7" fill="none" stroke="#a1a1a1"/></marker></defs>'
        f'{"".join(edges)}</svg>'
    )
    encoded = b64encode(edge_svg.encode()).decode("ascii")
    return (
        '<div class="approval-tree-scroll" role="region" aria-label="Interactive approval tree" tabindex="0">'
        f'<div class="approval-tree-canvas" style="height:{height}px">'
        f'<img class="tree-edges" src="data:image/svg+xml;base64,{encoded}" alt="">'
        f'{"".join(labels)}{"".join(buttons)}</div></div>'
    )
