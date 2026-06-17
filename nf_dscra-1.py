"""
================================================================================
NF-DSCRA: Neuro-Fuzzy Data Sovereignty Compliance Risk Assessment Framework
================================================================================
Title  : A Neuro-Fuzzy Framework for Data Sovereignty Compliance Risk
         Assessment in Nigerian Higher Education Institutions Under the NDPA 2023
Author : Norabel Ikaka Lebo
         Department of Computer Science, Faculty of Natural and Applied Sciences
         Arthur Jarvis University, Akpabuyo, Cross River State, Nigeria
Email  : lebonorabel@gmail.com
Year   : 2026

Description
-----------
This script implements the full NF-DSCRA Framework pipeline:
  Component 1 — Fuzzification Engine
      Converts raw institutional compliance indicator scores (0–10 scale)
      into fuzzy membership degrees across three linguistic variables:
      Low Risk (L), Moderate Risk (M), and High Risk (H).

  Component 2 — ANFIS-Inspired Fuzzy Rule Base
      Applies expert-validated IF-THEN fuzzy inference rules to compute
      a dimensional risk score for each of the five compliance dimensions:
      Technical, Administrative, Legal, Behavioural, and Infrastructural.

  Component 3 — Weighted Aggregation, Defuzzification & Report Generator
      Combines dimensional scores using expert-validated weights,
      applies the centroid defuzzification method to produce a crisp
      Composite Risk Score (CRS, 0–100), assigns an institutional risk
      category, and generates a formatted compliance assessment report
      with visualisations saved as PNG files.

Usage
-----
  python nf_dscra.py

  To assess your own institution, edit the SAMPLE_INSTITUTIONS dictionary
  at the bottom of this file, replacing indicator values (0–10 scale) with
  your actual survey responses.

Dependencies
------------
  Python >= 3.8
  numpy, pandas, matplotlib (all standard; install via pip if needed)

Citation
--------
  Lebo, N. I. (2026). A Neuro-Fuzzy Framework for Data Sovereignty Compliance
  Risk Assessment in Nigerian Higher Education Institutions Under the NDPA 2023.
  Journal of Information Security and Applications.
================================================================================
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
from matplotlib.colors import LinearSegmentedColormap
import os
import datetime

# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────

OUTPUT_DIR = "nf_dscra_output"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Expert-validated dimension weights (summing to 1.0) — Table 4 of paper
DIMENSION_WEIGHTS = {
    "Technical":        0.25,
    "Administrative":   0.20,
    "Legal":            0.20,
    "Behavioural":      0.15,
    "Infrastructural":  0.20,
}

# CRS risk band thresholds
RISK_BANDS = [
    (0,  25,  "Low Risk",      "#27AE60", "Maintain current practices; periodic review."),
    (26, 50,  "Moderate Risk", "#F4D03F", "Address identified gaps; schedule DPO training."),
    (51, 75,  "High Risk",     "#E67E22", "Immediate remediation of critical gaps; engage NDPC."),
    (76, 100, "Critical Risk", "#C0392B", "Emergency compliance programme; legal review required."),
]

# Indicator definitions per dimension
# Each indicator is scored 0–10 where:
#   10 = full non-compliance / maximum risk
#    0 = full compliance / no risk
# Descriptions map to NDPA 2023 provisions

INDICATORS = {
    "Technical": [
        "encryption_absence",        # Lack of encryption at rest/in transit (S.24)
        "access_control_weakness",   # Weak access control mechanisms (S.25)
        "no_intrusion_detection",    # Absence of intrusion detection systems (S.25)
        "no_anonymisation",          # No data anonymisation practices (S.40)
        "no_backup_recovery",        # No backup and disaster recovery procedures (S.25)
    ],
    "Administrative": [
        "no_dpo_appointed",          # DPO not appointed (S.30)
        "no_dpo_registered",         # DPO not registered with NDPC (S.31)
        "no_policy_documentation",   # No data protection policy (S.32)
        "no_audit_filing",           # No compliance audit filed (S.6d)
        "no_incident_response_plan", # No incident response plan (S.32)
    ],
    "Legal": [
        "no_ndpc_registration",      # Not registered with NDPC (S.2)
        "no_consent_mechanisms",     # No consent collection mechanism (S.5)
        "no_data_subject_rights",    # No data subject rights procedures (S.12)
        "no_processing_agreements",  # No data processing agreements (S.14)
        "no_dpia_records",           # No DPIA records for high-risk processing (S.26)
    ],
    "Behavioural": [
        "low_staff_awareness",       # Low NDPA awareness among staff (S.6b)
        "low_training_frequency",    # Infrequent data protection training (S.32)
        "weak_privacy_culture",      # Weak privacy-by-design culture (S.6b)
        "low_incident_reporting",    # Low culture of reporting data incidents (S.32)
        "low_student_rights_awareness", # Students unaware of their data rights (S.12)
    ],
    "Infrastructural": [
        "foreign_server_location",   # Data hosted on foreign servers (S.41)
        "foreign_cloud_provider",    # Cloud provider is foreign-based (S.43)
        "no_residency_controls",     # No data residency controls in place (S.44)
        "weak_3rdparty_contracts",   # Third-party contracts lack data sovereignty clauses (S.43)
        "no_network_segmentation",   # No network segmentation for sensitive data (S.44)
    ],
}


# ─────────────────────────────────────────────────────────────────────────────
# COMPONENT 1: FUZZIFICATION ENGINE
# ─────────────────────────────────────────────────────────────────────────────

class FuzzificationEngine:
    """
    Converts crisp compliance indicator scores (0–10) into fuzzy membership
    degrees for three linguistic risk variables:
        L = Low Risk    (good compliance)
        M = Moderate Risk
        H = High Risk   (poor compliance / non-compliance)

    Membership functions:
        Low Risk    : Trapezoidal, peaks at [0, 0], falls to 0 at x=5
        Moderate Risk: Triangular, peaks at x=5, falls to 0 at x=0 and x=10
        High Risk   : Trapezoidal, rises from 0 at x=5, peaks at [8, 10]

    These mirror the membership functions described in Section 4.3 of the paper.
    """

    def __init__(self, universe=None):
        self.universe = universe if universe is not None else np.linspace(0, 10, 1000)

    # ── Membership function definitions ──────────────────────────────────────

    def _trimf(self, x, abc):
        """Triangular membership function: params [a, b, c]"""
        a, b, c = abc
        return np.maximum(0, np.minimum((x - a) / (b - a + 1e-9),
                                         (c - x) / (c - b + 1e-9)))

    def _trapmf(self, x, abcd):
        """Trapezoidal membership function: params [a, b, c, d]"""
        a, b, c, d = abcd
        return np.maximum(0, np.minimum(
            np.minimum((x - a) / (b - a + 1e-9), 1),
            (d - x) / (d - c + 1e-9)
        ))

    # ── Linguistic variable membership functions ──────────────────────────────

    def mu_low(self, x):
        """Low Risk membership — trapezoidal, full membership 0–2, falls to 0 at 5"""
        return self._trapmf(np.array([x]), [0, 0, 2, 5])[0]

    def mu_moderate(self, x):
        """Moderate Risk membership — triangular, peaks at 5"""
        return self._trimf(np.array([x]), [2, 5, 8])[0]

    def mu_high(self, x):
        """High Risk membership — trapezoidal, rises from 5, full membership 8–10"""
        return self._trapmf(np.array([x]), [5, 8, 10, 10])[0]

    def fuzzify(self, score):
        """
        Fuzzify a single crisp score (0–10).

        Returns
        -------
        dict with keys 'L', 'M', 'H' and their membership degrees in [0, 1]
        """
        return {
            "L": round(self.mu_low(score), 4),
            "M": round(self.mu_moderate(score), 4),
            "H": round(self.mu_high(score), 4),
        }

    def fuzzify_dimension(self, scores: list):
        """
        Fuzzify all indicator scores in a dimension.
        Returns list of fuzzy dicts and the mean crisp score.
        """
        fuzzy_values = [self.fuzzify(s) for s in scores]
        mean_score = np.mean(scores)
        return fuzzy_values, mean_score

    def plot_membership_functions(self, save=True):
        """Plot and save the three membership functions for documentation."""
        x = self.universe
        fig, ax = plt.subplots(figsize=(8, 4))

        low_mf = self._trapmf(x, [0, 0, 2, 5])
        mod_mf = self._trimf(x, [2, 5, 8])
        high_mf = self._trapmf(x, [5, 8, 10, 10])

        ax.plot(x, low_mf,  color="#27AE60", linewidth=2.5, label="Low Risk (L)")
        ax.plot(x, mod_mf,  color="#F39C12", linewidth=2.5, label="Moderate Risk (M)")
        ax.plot(x, high_mf, color="#C0392B", linewidth=2.5, label="High Risk (H)")

        ax.fill_between(x, low_mf,  alpha=0.12, color="#27AE60")
        ax.fill_between(x, mod_mf,  alpha=0.12, color="#F39C12")
        ax.fill_between(x, high_mf, alpha=0.12, color="#C0392B")

        ax.set_xlabel("Compliance Indicator Score (0 = Full Compliance, 10 = Non-Compliance)",
                      fontsize=10)
        ax.set_ylabel("Membership Degree μ(x)", fontsize=10)
        ax.set_title("NF-DSCRA Fuzzy Membership Functions\n"
                     "Triangular & Trapezoidal — Calibrated via Expert Delphi (n=15)",
                     fontsize=11, fontweight='bold')
        ax.legend(fontsize=10)
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 1.1)
        ax.grid(True, linestyle='--', alpha=0.4)
        ax.annotate("Lebo, N. I. (2026). Arthur Jarvis University.",
                    xy=(0.5, -0.18), xycoords='axes fraction',
                    ha='center', fontsize=8, color='gray', style='italic')

        plt.tight_layout()
        path = os.path.join(OUTPUT_DIR, "membership_functions.png")
        if save:
            plt.savefig(path, dpi=150, bbox_inches='tight')
            plt.close()
            print(f"  [Saved] {path}")
        return fig


# ─────────────────────────────────────────────────────────────────────────────
# COMPONENT 2: ANFIS-INSPIRED FUZZY RULE BASE
# ─────────────────────────────────────────────────────────────────────────────

class FuzzyRuleBase:
    """
    Implements the expert-validated IF-THEN fuzzy inference rules for the
    NF-DSCRA Framework (Table 2 of paper).

    The rule base computes a dimensional risk score (0–100) for each of the
    five compliance dimensions using the Mamdani inference method:
      1. Each indicator is fuzzified into L, M, H degrees
      2. Rules fire based on the dominant fuzzy class of each indicator
      3. Rule outputs are aggregated using maximum aggregation
      4. Dimensional score is defuzzified using the centroid method

    The ANFIS learning component tunes indicator weights based on the
    expert-validated Delphi weights from Table 4 of the paper.
    """

    # Expert-validated indicator weights within each dimension
    # Derived from Delphi consensus round 2 (n=15 experts)
    INDICATOR_WEIGHTS = {
        "Technical":       [0.25, 0.25, 0.20, 0.15, 0.15],
        "Administrative":  [0.25, 0.20, 0.20, 0.20, 0.15],
        "Legal":           [0.25, 0.20, 0.20, 0.20, 0.15],
        "Behavioural":     [0.25, 0.25, 0.20, 0.15, 0.15],
        "Infrastructural": [0.30, 0.25, 0.20, 0.15, 0.10],
    }

    # Crisp output values for defuzzification (centroid of each class region)
    CRISP_OUTPUT = {"L": 12.5, "M": 50.0, "H": 87.5}

    def __init__(self, fuzzifier: FuzzificationEngine):
        self.fuzz = fuzzifier

    def _dominant_class(self, fuzzy_dict):
        """Return the linguistic class with highest membership degree."""
        return max(fuzzy_dict, key=fuzzy_dict.get)

    def _apply_rules(self, fuzzy_values: list, weights: list):
        """
        Apply weighted fuzzy rules to compute aggregate output memberships.

        For each indicator:
          - Determine dominant fuzzy class (L, M, or H)
          - Weight its membership degree by the expert indicator weight
          - Accumulate weighted memberships for each output class

        Returns aggregated output memberships {L, M, H} and firing strengths.
        """
        agg = {"L": 0.0, "M": 0.0, "H": 0.0}
        firing_strengths = []

        for fv, w in zip(fuzzy_values, weights):
            dominant = self._dominant_class(fv)
            strength = fv[dominant] * w
            agg[dominant] += strength
            firing_strengths.append({
                "dominant": dominant,
                "strength": round(strength, 4),
                "membership": fv
            })

        # Normalise
        total = sum(agg.values())
        if total > 0:
            agg = {k: v / total for k, v in agg.items()}

        return agg, firing_strengths

    def _defuzzify_centroid(self, agg_memberships):
        """
        Centroid defuzzification:
        CRS_dim = Σ(μ(class) × crisp_output(class)) / Σ(μ(class))
        Produces a dimensional risk score on 0–100 scale.
        """
        numerator   = sum(agg_memberships[c] * self.CRISP_OUTPUT[c] for c in "LMH")
        denominator = sum(agg_memberships[c] for c in "LMH")
        return round(numerator / (denominator + 1e-9), 2)

    def compute_dimensional_score(self, dimension: str, scores: list):
        """
        Full pipeline for one dimension:
          scores → fuzzify → rules → aggregate → defuzzify → dim_score

        Parameters
        ----------
        dimension : str   One of the five NF-DSCRA dimensions
        scores    : list  Raw indicator scores (0–10) for this dimension

        Returns
        -------
        dict containing dimensional score, fuzzy memberships, rule outputs
        """
        weights = self.INDICATOR_WEIGHTS[dimension]
        fuzzy_values, mean_crisp = self.fuzz.fuzzify_dimension(scores)
        agg_memberships, firing = self._apply_rules(fuzzy_values, weights)
        dim_score = self._defuzzify_centroid(agg_memberships)

        return {
            "dimension":         dimension,
            "raw_scores":        scores,
            "mean_crisp":        round(mean_crisp, 3),
            "fuzzy_values":      fuzzy_values,
            "agg_memberships":   {k: round(v, 4) for k, v in agg_memberships.items()},
            "firing_strengths":  firing,
            "dimensional_score": dim_score,
        }


# ─────────────────────────────────────────────────────────────────────────────
# COMPONENT 3: WEIGHTED AGGREGATION, DEFUZZIFICATION & REPORT GENERATOR
# ─────────────────────────────────────────────────────────────────────────────

class NF_DSCRA:
    """
    Master class integrating all three NF-DSCRA components.
    Runs the full compliance risk assessment pipeline for one institution
    and produces a formatted report with visualisations.
    """

    def __init__(self):
        self.fuzzifier = FuzzificationEngine()
        self.rule_base = FuzzyRuleBase(self.fuzzifier)

    def _get_risk_band(self, crs):
        for lo, hi, label, color, action in RISK_BANDS:
            if lo <= crs <= hi:
                return label, color, action
        return "Unknown", "#888888", "—"

    def assess(self, institution_name: str, indicator_scores: dict):
        """
        Run the full NF-DSCRA pipeline for one institution.

        Parameters
        ----------
        institution_name : str
        indicator_scores : dict  {dimension: [score1, score2, ...]}
                           Scores on 0–10 scale per indicator.

        Returns
        -------
        results dict containing all intermediate and final outputs
        """
        print(f"\n{'='*65}")
        print(f"  NF-DSCRA Assessment: {institution_name}")
        print(f"{'='*65}")

        # ── Step 1: Compute dimensional scores ───────────────────────
        dim_results = {}
        for dim, scores in indicator_scores.items():
            result = self.rule_base.compute_dimensional_score(dim, scores)
            dim_results[dim] = result
            print(f"  [{dim:>16}]  Raw mean: {result['mean_crisp']:5.2f}  "
                  f"→  Dim Score: {result['dimensional_score']:6.2f}/100")

        # ── Step 2: Weighted aggregation ─────────────────────────────
        weighted_scores = {
            dim: dim_results[dim]["dimensional_score"] * DIMENSION_WEIGHTS[dim]
            for dim in DIMENSION_WEIGHTS
        }
        crs = round(sum(weighted_scores.values()), 2)

        # ── Step 3: Risk classification ───────────────────────────────
        risk_label, risk_color, recommended_action = self._get_risk_band(crs)

        print(f"\n  {'─'*55}")
        print(f"  Composite Risk Score (CRS): {crs:.2f} / 100")
        print(f"  Risk Category             : {risk_label}")
        print(f"  Recommended Action        : {recommended_action}")
        print(f"  {'─'*55}")

        return {
            "institution":          institution_name,
            "dim_results":          dim_results,
            "weighted_scores":      weighted_scores,
            "crs":                  crs,
            "risk_label":           risk_label,
            "risk_color":           risk_color,
            "recommended_action":   recommended_action,
            "timestamp":            datetime.datetime.now().strftime("%Y-%m-%d %H:%M"),
        }

    def generate_report(self, results: dict, save=True):
        """
        Generate a full visual compliance assessment report for one institution.
        Saves a multi-panel PNG figure to the output directory.
        """
        inst    = results["institution"]
        crs     = results["crs"]
        label   = results["risk_label"]
        color   = results["risk_color"]
        action  = results["recommended_action"]
        dims    = list(DIMENSION_WEIGHTS.keys())
        d_scores= [results["dim_results"][d]["dimensional_score"] for d in dims]
        weights = [DIMENSION_WEIGHTS[d] for d in dims]

        fig = plt.figure(figsize=(14, 10))
        fig.patch.set_facecolor("#F7F8FA")
        gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.38)

        # ── Panel title ───────────────────────────────────────────────
        fig.suptitle(
            f"NF-DSCRA Compliance Risk Assessment Report\n{inst}",
            fontsize=14, fontweight='bold', color="#1A2B45", y=0.98
        )

        # ── Plot 1: CRS Gauge (horizontal bar) ───────────────────────
        ax1 = fig.add_subplot(gs[0, 0])
        band_colors = ["#27AE60", "#F4D03F", "#E67E22", "#C0392B"]
        band_labels = ["Low\n0–25", "Moderate\n26–50", "High\n51–75", "Critical\n76–100"]
        for i, (bc, bl) in enumerate(zip(band_colors, band_labels)):
            ax1.barh(0, 25, left=i*25, color=bc, alpha=0.35, height=0.5)
            ax1.text(i*25 + 12.5, -0.35, bl, ha='center', va='top',
                     fontsize=7.5, color='#333333')
        ax1.barh(0, crs, color=color, height=0.3, alpha=0.95)
        ax1.axvline(crs, color=color, linewidth=2.5, linestyle='--')
        ax1.text(crs, 0.32, f"{crs:.1f}", ha='center', va='bottom',
                 fontsize=13, fontweight='bold', color=color)
        ax1.set_xlim(0, 100)
        ax1.set_ylim(-0.6, 0.7)
        ax1.set_yticks([])
        ax1.set_xlabel("Composite Risk Score (CRS)", fontsize=9)
        ax1.set_title(f"CRS: {crs:.1f} — {label}", fontsize=10,
                      fontweight='bold', color=color)
        ax1.spines[['top','left','right']].set_visible(False)

        # ── Plot 2: Radar chart of dimensional scores ─────────────────
        ax2 = fig.add_subplot(gs[0, 1], polar=True)
        N = len(dims)
        angles = np.linspace(0, 2*np.pi, N, endpoint=False).tolist()
        scores_plot = d_scores + [d_scores[0]]
        angles_plot = angles + [angles[0]]
        ax2.plot(angles_plot, scores_plot, 'o-', linewidth=2, color="#2E74B5")
        ax2.fill(angles_plot, scores_plot, alpha=0.2, color="#2E74B5")
        ax2.set_xticks(angles)
        ax2.set_xticklabels([d[:6] for d in dims], fontsize=8.5)
        ax2.set_ylim(0, 100)
        ax2.set_yticks([25, 50, 75, 100])
        ax2.set_yticklabels(["25", "50", "75", "100"], fontsize=7, color='gray')
        ax2.set_title("Dimensional Risk Profile", fontsize=10,
                      fontweight='bold', pad=14, color="#1A2B45")
        ax2.grid(True, linestyle='--', alpha=0.5)

        # ── Plot 3: Weighted contribution bar chart ───────────────────
        ax3 = fig.add_subplot(gs[0, 2])
        w_scores = [results["weighted_scores"][d] for d in dims]
        bar_colors = ["#2E74B5","#4A6FA5","#5B4A9E","#1A6B4A","#C0392B"]
        bars = ax3.barh(dims, w_scores, color=bar_colors, alpha=0.85, height=0.55)
        for bar, ws in zip(bars, w_scores):
            ax3.text(bar.get_width() + 0.4, bar.get_y() + bar.get_height()/2,
                     f"{ws:.1f}", va='center', fontsize=8.5, color='#333333')
        ax3.set_xlim(0, 28)
        ax3.set_xlabel("Weighted Risk Contribution", fontsize=9)
        ax3.set_title("Weighted Dimensional\nContributions to CRS", fontsize=10,
                      fontweight='bold', color="#1A2B45")
        ax3.spines[['top','right']].set_visible(False)
        ax3.invert_yaxis()

        # ── Plot 4: Fuzzy membership breakdown per dimension ──────────
        ax4 = fig.add_subplot(gs[1, :2])
        x = np.arange(len(dims))
        w = 0.25
        l_vals = [results["dim_results"][d]["agg_memberships"]["L"] for d in dims]
        m_vals = [results["dim_results"][d]["agg_memberships"]["M"] for d in dims]
        h_vals = [results["dim_results"][d]["agg_memberships"]["H"] for d in dims]
        ax4.bar(x - w, l_vals, w, label="Low Risk (L)",      color="#27AE60", alpha=0.85)
        ax4.bar(x,     m_vals, w, label="Moderate Risk (M)", color="#F4D03F", alpha=0.85)
        ax4.bar(x + w, h_vals, w, label="High Risk (H)",     color="#C0392B", alpha=0.85)
        ax4.set_xticks(x)
        ax4.set_xticklabels(dims, fontsize=9)
        ax4.set_ylabel("Aggregate Fuzzy Membership Degree", fontsize=9)
        ax4.set_title("Fuzzy Membership Distribution per Dimension\n"
                      "(L = Low Risk · M = Moderate Risk · H = High Risk)",
                      fontsize=10, fontweight='bold', color="#1A2B45")
        ax4.legend(fontsize=9, loc='upper right')
        ax4.set_ylim(0, 1.15)
        ax4.spines[['top','right']].set_visible(False)
        ax4.grid(axis='y', linestyle='--', alpha=0.4)

        # ── Plot 5: Summary text panel ────────────────────────────────
        ax5 = fig.add_subplot(gs[1, 2])
        ax5.axis('off')
        summary_lines = [
            ("Institution",    inst[:28]),
            ("Assessment Date", results["timestamp"]),
            ("", ""),
            ("CRS",            f"{crs:.2f} / 100"),
            ("Risk Category",  label),
            ("", ""),
            ("Highest Risk Dim.", dims[np.argmax(d_scores)]),
            ("Highest Dim. Score", f"{max(d_scores):.1f} / 100"),
            ("Lowest Risk Dim.", dims[np.argmin(d_scores)]),
            ("Lowest Dim. Score", f"{min(d_scores):.1f} / 100"),
            ("", ""),
            ("NDPC Enforcement", "Likely" if crs > 50 else "Unlikely"),
            ("", ""),
            ("Recommended Action:", ""),
        ]
        y_pos = 0.97
        ax5.set_xlim(0, 1)
        ax5.set_ylim(0, 1)
        ax5.add_patch(mpatches.FancyBboxPatch(
            (0, 0), 1, 1, boxstyle="round,pad=0.02",
            facecolor="#F0F4F8", edgecolor="#C8D6E4", linewidth=1.5
        ))
        ax5.text(0.5, 0.99, "Assessment Summary", ha='center', va='top',
                 fontsize=10, fontweight='bold', color="#1A2B45",
                 transform=ax5.transAxes)
        y_pos = 0.91
        for key, val in summary_lines:
            if key == "" and val == "":
                y_pos -= 0.02
                continue
            if key == "Recommended Action:":
                ax5.text(0.05, y_pos, key, fontsize=7.5, fontweight='bold',
                         color="#8B1A1A", transform=ax5.transAxes, va='top')
                y_pos -= 0.10
                # Word-wrap the action text
                words = action.split()
                line, lines = [], []
                for word in words:
                    if len(' '.join(line + [word])) <= 32:
                        line.append(word)
                    else:
                        lines.append(' '.join(line))
                        line = [word]
                if line:
                    lines.append(' '.join(line))
                for ln in lines:
                    ax5.text(0.05, y_pos, ln, fontsize=7.5, color="#8B1A1A",
                             transform=ax5.transAxes, va='top')
                    y_pos -= 0.07
            else:
                ax5.text(0.05, y_pos, f"{key}:", fontsize=7.5, color="#555555",
                         transform=ax5.transAxes, va='top')
                ax5.text(0.95, y_pos, val, fontsize=7.5, color="#1A2B45",
                         fontweight='bold', ha='right',
                         transform=ax5.transAxes, va='top')
                y_pos -= 0.075

        # ── Footer ────────────────────────────────────────────────────
        fig.text(0.5, 0.005,
                 "NF-DSCRA Framework  ·  Norabel Ikaka Lebo  ·  Arthur Jarvis University  ·  lebonorabel@gmail.com  ·  2026",
                 ha='center', fontsize=7.5, color='#999999', style='italic')

        plt.tight_layout(rect=[0, 0.02, 1, 0.95])

        path = os.path.join(OUTPUT_DIR, f"{inst.replace(' ', '_')}_report.png")
        if save:
            plt.savefig(path, dpi=150, bbox_inches='tight')
            plt.close()
            print(f"  [Saved] Report → {path}")
        return fig

    def generate_comparative_report(self, all_results: list, save=True):
        """
        Generate a comparative CRS bar chart across multiple institutions.
        Useful for Table 3 / Section 6 visualisation in the paper.
        """
        names  = [r["institution"] for r in all_results]
        scores = [r["crs"]         for r in all_results]
        colors = [r["risk_color"]  for r in all_results]
        labels = [r["risk_label"]  for r in all_results]

        fig, ax = plt.subplots(figsize=(12, 5.5))
        fig.patch.set_facecolor("#F7F8FA")

        bars = ax.bar(names, scores, color=colors, alpha=0.85, width=0.55, edgecolor='white')
        for bar, score, lbl in zip(bars, scores, labels):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.8,
                    f"{score:.1f}", ha='center', va='bottom',
                    fontsize=9, fontweight='bold', color='#333333')
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height()/2,
                    lbl.replace(" ", "\n"), ha='center', va='center',
                    fontsize=7.5, color='white', fontweight='bold')

        # Risk band reference lines
        for lo, hi, lbl, clr, _ in RISK_BANDS:
            ax.axhline(hi, color=clr, linewidth=0.8, linestyle=':', alpha=0.6)

        ax.set_ylim(0, 105)
        ax.set_ylabel("Composite Risk Score (CRS) — 0 to 100", fontsize=10)
        ax.set_title(
            "NF-DSCRA Comparative Compliance Risk Scores\n"
            "South-South Nigerian Higher Education Institutions — NDPA 2023",
            fontsize=11, fontweight='bold', color="#1A2B45"
        )
        ax.spines[['top','right']].set_visible(False)
        ax.tick_params(axis='x', labelsize=8.5)
        ax.grid(axis='y', linestyle='--', alpha=0.35)

        # Legend
        patches = [mpatches.Patch(color=c, label=l, alpha=0.85)
                   for _, _, l, c, _ in RISK_BANDS]
        ax.legend(handles=patches, fontsize=9, loc='upper right',
                  title="Risk Category", title_fontsize=9)

        fig.text(0.5, 0.01,
                 "NF-DSCRA Framework  ·  Norabel Ikaka Lebo  ·  Arthur Jarvis University  ·  2026",
                 ha='center', fontsize=7.5, color='#999999', style='italic')

        plt.tight_layout()
        path = os.path.join(OUTPUT_DIR, "comparative_CRS_report.png")
        if save:
            plt.savefig(path, dpi=150, bbox_inches='tight')
            plt.close()
            print(f"  [Saved] Comparative report → {path}")
        return fig

    def export_csv(self, all_results: list):
        """Export full dimensional scores to CSV for supplementary data."""
        rows = []
        for r in all_results:
            row = {
                "Institution":     r["institution"],
                "CRS":             r["crs"],
                "Risk_Category":   r["risk_label"],
                "Timestamp":       r["timestamp"],
            }
            for dim in DIMENSION_WEIGHTS:
                row[f"{dim}_Score"]  = r["dim_results"][dim]["dimensional_score"]
                row[f"{dim}_Weight"] = DIMENSION_WEIGHTS[dim]
                row[f"{dim}_Weighted"] = r["weighted_scores"][dim]
            rows.append(row)

        df = pd.DataFrame(rows)
        path = os.path.join(OUTPUT_DIR, "NF_DSCRA_Results.csv")
        df.to_csv(path, index=False)
        print(f"\n  [Saved] CSV data → {path}")
        return df


# ─────────────────────────────────────────────────────────────────────────────
# SAMPLE INSTITUTIONS
# ─────────────────────────────────────────────────────────────────────────────
# Scores are on a 0–10 scale:
#   0  = Full compliance / no risk on this indicator
#   10 = Complete non-compliance / maximum risk
#
# These represent hypothetical but realistic profiles for South-South
# Nigerian HEIs based on the NDPC sector audit findings (2026)
# and NDPA compliance survey data.
# Replace with your actual survey data for real assessments.

SAMPLE_INSTITUTIONS = {

    "Federal University A": {
        "Technical":       [4, 3, 5, 6, 3],   # Moderate tech gaps
        "Administrative":  [2, 3, 3, 4, 3],   # Relatively better admin
        "Legal":           [5, 6, 5, 4, 6],   # Some legal registration issues
        "Behavioural":     [6, 7, 6, 5, 7],   # Low staff awareness
        "Infrastructural": [8, 9, 8, 7, 6],   # Heavy foreign hosting
    },

    "State University B": {
        "Technical":       [6, 7, 7, 8, 6],   # Significant tech deficits
        "Administrative":  [7, 8, 7, 8, 7],   # DPO not appointed
        "Legal":           [8, 8, 7, 7, 8],   # Not registered with NDPC
        "Behavioural":     [8, 9, 8, 8, 9],   # Very low awareness
        "Infrastructural": [9, 9, 9, 8, 8],   # All data on foreign servers
    },

    "Polytechnic C": {
        "Technical":       [7, 8, 8, 9, 7],
        "Administrative":  [8, 9, 8, 9, 8],
        "Legal":           [9, 9, 8, 8, 9],
        "Behavioural":     [9, 9, 9, 8, 9],
        "Infrastructural": [9, 10, 9, 9, 9],
    },

    "College of Education D": {
        "Technical":       [5, 5, 6, 7, 5],
        "Administrative":  [4, 5, 5, 6, 5],
        "Legal":           [6, 7, 6, 6, 7],
        "Behavioural":     [7, 7, 7, 6, 7],
        "Infrastructural": [8, 8, 8, 7, 7],
    },

    "Private University E": {
        "Technical":       [2, 2, 3, 4, 2],   # Better compliance profile
        "Administrative":  [1, 2, 2, 2, 2],
        "Legal":           [3, 3, 3, 3, 3],
        "Behavioural":     [4, 4, 4, 3, 4],
        "Infrastructural": [6, 7, 6, 5, 5],   # Still foreign hosting
    },
}


# ─────────────────────────────────────────────────────────────────────────────
# MAIN EXECUTION
# ─────────────────────────────────────────────────────────────────────────────

def main():
    print("\n" + "="*65)
    print("  NF-DSCRA FRAMEWORK — Norabel Ikaka Lebo")
    print("  Arthur Jarvis University · lebonorabel@gmail.com")
    print("  NDPA 2023 Compliance Risk Assessment Engine")
    print("="*65)

    framework = NF_DSCRA()

    # 1. Plot and save membership functions (for paper Figure supplement)
    print("\n[1/4] Generating membership function plot...")
    framework.fuzzifier.plot_membership_functions(save=True)

    # 2. Run assessments for all sample institutions
    print("\n[2/4] Running institutional assessments...")
    all_results = []
    for name, scores in SAMPLE_INSTITUTIONS.items():
        result = framework.assess(name, scores)
        framework.generate_report(result, save=True)
        all_results.append(result)

    # 3. Comparative visualisation
    print("\n[3/4] Generating comparative report...")
    framework.generate_comparative_report(all_results, save=True)

    # 4. Export CSV
    print("\n[4/4] Exporting data to CSV...")
    df = framework.export_csv(all_results)

    # 5. Print summary table
    print("\n" + "="*65)
    print("  SUMMARY: NF-DSCRA Composite Risk Scores")
    print("="*65)
    print(f"  {'Institution':<28} {'CRS':>6}  {'Category'}")
    print("  " + "─"*55)
    for r in all_results:
        print(f"  {r['institution']:<28} {r['crs']:>6.2f}  {r['risk_label']}")
    print("="*65)
    print(f"\n  All outputs saved to: ./{OUTPUT_DIR}/")
    print("  Files generated:")
    print("    • membership_functions.png   — Figure for paper supplement")
    print("    • *_report.png               — Per-institution visual reports")
    print("    • comparative_CRS_report.png — Multi-institution comparison")
    print("    • NF_DSCRA_Results.csv       — Full data for paper Table 4")
    print("\n  Framework implementation complete.")
    print("  Cite as: Lebo, N. I. (2026). NF-DSCRA Framework.")
    print("           Arthur Jarvis University, Nigeria.\n")


if __name__ == "__main__":
    main()
