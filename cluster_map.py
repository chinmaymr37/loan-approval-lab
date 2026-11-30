"""Render the fitted cluster projection as a responsive, self-contained diagram."""

from html import escape

import numpy as np

from loan_model import Assessment, Models


def cluster_map_svg(
    models: Models, assessment: Assessment, *, compact: bool = False, dark: bool = False,
) -> str:
    projection = models.cluster_projection
    variant = "compact" if compact else "wide"
    width = 350 if compact else 650
    left, right = 26, width - (111 if compact else 155)
    top, bottom = 16, 260
    points = np.vstack((projection.sample_points, projection.centroid_points, assessment.profile_point))
    lower, upper = points.min(axis=0), points.max(axis=0)
    mid_x, mid_y = (lower + upper) / 2
    span_x, span_y = upper - lower + 0.6
    scale = min((right - left) / span_x, (bottom - top) / span_y)

    def position(point) -> tuple[float, float]:
        x, y = point
        return (left + right) / 2 + scale * (x - mid_x), (top + bottom) / 2 - scale * (y - mid_y)

    centers = [position(point) for point in projection.centroid_points]
    ax, ay = position(assessment.profile_point)
    cx, cy = centers[assessment.profile]
    label_x = max(left + 57, min(ax - 22, right - 53))
    group = escape(models.profile_names[assessment.profile])
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" class="cluster-map cluster-map--{variant}" '
        f'viewBox="0 0 {width} 332" role="img" aria-labelledby="map-title-{variant} map-desc-{variant}">',
        f'<title id="map-title-{variant}">Applicant cluster map</title>',
        f'<desc id="map-desc-{variant}">Current applicant belongs to {group}. '
        'The dashed line identifies that group in the two-dimensional PCA projection.</desc>',
        map_style(dark),
        '<defs>',
        f'<clipPath id="map-plot-{variant}"><rect x="{left}" y="{top}" '
        f'width="{right - left}" height="{bottom - top}"/></clipPath>',
    ]
    for index in range(len(centers)):
        parts.append(
            f'<radialGradient id="map-halo-{variant}-{index}">'
            f'<stop offset="0%" stop-color="var(--map-series-{index})" stop-opacity=".37"/>'
            f'<stop offset="48%" stop-color="var(--map-series-{index})" stop-opacity=".16"/>'
            f'<stop offset="100%" stop-color="var(--map-series-{index})" stop-opacity="0"/>'
            '</radialGradient>'
        )
    parts.extend([
        '</defs>',
        f'<path class="map-axis" d="M{left} {top} V{bottom} H{right}"/>',
        f'<text class="map-axis-label" x="{right}" y="{bottom + 18}" text-anchor="end">PC1</text>',
        '<text class="map-axis-label" transform="translate(12 138) rotate(-90)" '
        'text-anchor="middle">PC2</text>',
        f'<g clip-path="url(#map-plot-{variant})">',
    ])
    radius = 48 if compact else 60
    for index, (x, y) in enumerate(centers):
        parts.append(
            f'<circle class="map-halo" cx="{x:.3f}" cy="{y:.3f}" r="{radius}" '
            f'fill="url(#map-halo-{variant}-{index})"/>'
        )
    for point, index in zip(projection.sample_points, projection.sample_profiles):
        x, y = position(point)
        parts.append(
            f'<circle class="map-dot" data-profile="{index}" cx="{x:.3f}" cy="{y:.3f}" '
            f'r="2.5" fill="var(--map-series-{index})"/>'
        )
    parts.append('</g>')

    # Reserve the right-hand lane for labels and keep them in centroid order on screen.
    ordered_centers = sorted(enumerate(centers), key=lambda center: center[1][1])
    label_y = top + 4
    for index, (x, y) in ordered_centers:
        label_y = max(label_y + 33, min(y, bottom - 90))
        color = f"var(--map-series-{index})"
        leader_end = right + 11
        text_x = right + 21
        first, _, remainder = models.profile_names[index].partition(" ")
        parts.extend([
            f'<path class="map-centroid-leader" d="M{x:.3f} {y:.3f} H{right - 6} '
            f'L{leader_end} {label_y:.3f}" stroke="{color}"/>',
            f'<path class="map-label-diamond" d="M{leader_end} {label_y - 4:.3f} '
            f'l4 4 -4 4 -4 -4 Z" fill="{color}"/>',
            f'<text class="map-group-label" data-profile="{index}" x="{text_x}" y="{label_y - 2:.3f}">'
            f'<tspan class="map-group-name">{escape(first)}</tspan>'
            f'<tspan x="{text_x}" dy="14">{escape(remainder)}</tspan></text>',
        ])

    parts.append(
        f'<line class="map-assignment" x1="{ax:.3f}" y1="{ay:.3f}" '
        f'x2="{cx:.3f}" y2="{cy:.3f}" stroke-dasharray="5 3"/>'
    )
    leader = f"M{ax:.3f} {ay:.3f} L{label_x:.3f} {bottom + 2} V300"
    parts.extend([
        f'<path class="map-applicant-leader-cover" d="{leader}"/>',
        f'<path class="map-applicant-leader" d="{leader}"/>',
    ])
    for index, (x, y) in enumerate(centers):
        parts.append(
            f'<path class="map-centroid" data-profile="{index}" transform="translate({x:.3f} {y:.3f})" '
            f'd="M0 -8 L8 0 0 8 -8 0 Z" fill="var(--map-series-{index})"/>'
        )
    parts.extend([
        f'<circle class="map-applicant" cx="{ax:.3f}" cy="{ay:.3f}" r="6"/>',
        f'<text class="map-applicant-label" x="{label_x:.3f}" y="322" '
        'text-anchor="middle">Current applicant</text>',
        '</svg>',
    ])
    return "".join(parts)


def map_style(dark: bool) -> str:
    series, ink, muted, line, surface = (
        ("#68d4bc #ff8195 #b7a2ff", "#e9f0ff", "#b8c9e1", "#566b88", "#1a2639") if dark
        else ("#187f73 #ba4656 #7051b4", "#152744", "#485d79", "#cbd6e6", "#ffffff")
    )
    first, second, third = series.split()
    return f"""<style>
        svg {{
            --map-series-0: {first};
            --map-series-1: {second};
            --map-series-2: {third};
            font-family: system-ui, sans-serif;
        }}
        text {{ font-size: 13px; fill: {ink}; }}
        .map-axis {{ fill: none; stroke: {line}; }}
        .map-axis-label {{ fill: {muted}; font-size: 12px; }}
        .map-dot {{ opacity: .56; }}
        .map-centroid-leader {{ fill: none; opacity: .76; }}
        .map-group-name, .map-applicant-label {{ font-weight: 700; }}
        .map-assignment, .map-applicant-leader {{ fill: none; stroke: {ink}; }}
        .map-assignment {{ stroke-width: 1.7; }}
        .map-applicant-leader {{ stroke-width: 1.3; }}
        .map-applicant-leader-cover {{ fill: none; stroke: {surface}; stroke-width: 3.5; }}
        .map-centroid {{ stroke: {ink}; }}
        .map-applicant {{ fill: {surface}; stroke: {ink}; stroke-width: 2.6; }}
    </style>"""
