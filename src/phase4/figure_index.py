"""Connect every visual plate to its released numerical observations and uncertainty."""

from .common import FIG, OUT, ROOT


def index(cards):
    net = "networks/"
    default = {
        "net_reproducible": [net + m + "_reproducible.gexf" for m in ("qwen", "phi", "nemo")],
        "net_time": [net + f"qwen_time_{n:02}_edges.csv.gz" for n in (0, 8, 32)],
        "community_flow": [net + "community_matrix.csv", net + "coordinates.csv"],
        "community_network": [net + m + "_communities.gexf" for m in ("qwen", "phi", "nemo")],
        "matched_orders": ["family_estimates.csv", "calibration.json"],
        "family_order_excess": ["family_estimates.csv", "factual_exclusions.csv"],
        "rewrite_matching": ["family_estimates.csv", "findings.json"],
        "rewrite_heatmap": ["cohorts/qwen/F10.npz", "cohorts/phi/F10.npz", "cohorts/nemo/F10.npz"],
        "missing_mass": ["cue_distribution_bounds.csv.gz", "family_estimates.csv", "theory_checks.json"],
        "adaptive_coverage": [
            "adaptive_coverage.json",
            "full_dictionary_pairs.csv",
            "dictionary_method_audit.csv",
        ],
        "unrestricted_check": ["sampling_families.csv", "secondary_findings.json"],
        "decay_paths": ["temporal_estimates.csv"],
        "exposure_controls": ["exposure_controls.csv", "exposure_directions.csv"],
        "forecast_gain": ["forecast_errors.csv.gz", "findings.json"],
        "trajectory_coordinates": ["forecast_coordinates.csv.gz"],
        "layer_displacement": ["family_estimates.csv"],
        "numerical_precision": ["calibration.json"],
        "network_stability": ["family_estimates.csv", "network_diagnostics.json"],
        "common_coordinates": ["joint_coordinates.csv", "network_diagnostics.json"],
        "competing_dynamics": ["temporal_model_profiles.csv", "forecast_errors.csv.gz"],
        "access_routes": ["access_estimates.csv", "secondary_findings.json"],
        "activation_controls": ["access_estimates.csv", "secondary_findings.json"],
    }
    for m in ("qwen", "phi"):
        default["net_pair_" + m] = [net + m + "_" + a + "_edges.csv.gz" for a in ("AB", "BA")]
    for arm in ("AB", "BA"):
        default["gephi_qwen_" + arm] = [
            net + "qwen_" + arm + ".gexf",
            net + "qwen_" + arm + "_edges.csv.gz",
        ]
    section = [
        "# Phase 4 figures and numerical sources",
        "",
        "Each SVG and PDF is a vector rendering of the compact measurements. In a paired network the arrow runs from the elicited cue to the scored response. Edge tables retain both absolute probabilities, each wording’s captured mass and the calibrated uncertainty. Complete matrices include self responses in the raw observations. Display graphs omit self arrows.",
        "",
        "[Experimental report](../../report/phase4/Phase_4_Experimental_Report.pdf) · [Compiled atlas](../../report/phase4/Phase_4_Network_Atlas.pdf) · [Data dictionary](../../results/ada_associations_v4/DATA_DICTIONARY.md)",
        "",
        "| Plate | Vector figures | Numerical source |",
        "|---|---|---|",
    ]
    for c in cards:
        name = c["file"]
        sources = ["cases.json", "panel.json"] if name.startswith("case_") else default[name]
        for s in sources:
            assert (OUT / s).is_file(), (name, s)
        c["sources"] = [str((OUT / s).relative_to(ROOT)) for s in sources]
        links = " · ".join(
            "[" + s.split("/")[-1] + "](../../" + p + ")" for s, p in zip(sources, c["sources"])
        )
        section.append(f"| {c['title']} | [SVG]({name}.svg) · [PDF]({name}.pdf) | {links} |")
    (FIG / "README.md").write_text("\n".join(section) + "\n")
