"""
=============================================================================
PHYSICS-BASED SYNTHETIC I-V CURVE GENERATION  (CORRECTED)
PV Degradation Detection Project
Framework: pvlib + Single-Diode Model (Hopwood et al., Energies 2022, DOI:
10.3390/en15145085), with substring/bypass-diode modeling per the paper's
own Algorithm 1, and Latin Hypercube Sampling per the paper's stated method.
=============================================================================

CHANGES FROM THE ORIGINAL SCRIPT (and why)
--------------------------------------------
1. MATCHED REFERENCE CURVE (Channel 1 fix)
   Original: one frozen reference curve reused for every sample regardless
   of that sample's actual (G, Tc) -> confirmed experimentally to make the
   "no fault" noise floor LARGER than the real crack signal.
   Fixed: build a healthy-panel reference at the SAME (G, Tc) as each
   sample, matching Hopwood et al.'s own definition (Fig. 4 caption:
   "a simulated unstressed curve AT THE MEASURED CURVE'S ENVIRONMENTAL
   CONDITIONS").

2. SUBSTRING + BYPASS-DIODE SHADING MODEL
   Original: shading modeled as ONE uniform IL_env_mult applied to the
   whole module -- mathematically "the whole panel got dimmer everywhere,"
   which cannot reproduce the stepped "knee" real partial shading produces.
   The paper's own Algorithm 1 exists specifically to reproduce this: cells
   are grouped into substrings, each behind a bypass diode; only the
   SHADED substring(s) get reduced irradiance; substrings are combined in
   series with a bypass-diode voltage clamp (V >= -Vbypass).
   Fixed: `simulate_shaded_module()` implements this directly -- a genuine,
   if simplified, reimplementation of Algorithm 1 for a single small
   module (as opposed to a 12-module string like the paper's own case
   study), producing the correct knee/step signature.

3. LATIN HYPERCUBE SAMPLING
   The paper explicitly states (Section 2.2): "a statistical distribution
   ...can be passed and sampled (using Latin hypercube sampling [50])."
   Original script used independent scipy.stats.truncnorm.rvs() draws per
   parameter. Fixed: `lhs_truncnorm_samples()` draws a proper joint LHS
   design over (Rs_mult, Rsh_mult, IL_mult) together, matching both the
   paper's stated method and the same approach used in the paper's own
   official companion package (pvops.iv.simulator.Simulator.generate_many_
   samples, confirmed by inspecting its source directly).

4. DISCOLORATION IS NOT IN THE BASE PAPER -- CALIBRATION UTILITY ADDED
   Hopwood et al. only define 3 classes: baseline, partial soiling, cracked
   cells. There is NO discoloration case study to calibrate against, so
   the multiplier ranges below for Discoloration are still estimates, not
   paper-derived values -- clearly flagged as such. A `fit_diode_params()`
   utility is included so that once you load REAL Panel2/PanelB
   (discoloration) and Panel3/PanelC (cracks) curves via
   preprocess_pv_dataset.py, you can fit the single-diode model directly
   to the measured data and derive empirically-grounded multipliers,
   instead of guessing. Run `calibrate_from_real_data()` (bottom of this
   file) once you have those real curves.

5. NOISE MODEL FLAGGED AS UNVALIDATED
   The paper does not state a measurement-noise magnitude anywhere.
   `NOISE_PCT_OPTIONS` below is kept as a clearly-labeled placeholder --
   replace with a value derived from real repeated measurements or your
   instruments' datasheet accuracy spec once available.

WHAT THIS GENERATES
--------------------
  Electrical faults   : Normal (0) | Cracks (1) | Discoloration (2)
  Environmental cond. : Clean  (0) | Dirty  (1) | Shadow        (2)
  Each curve has TWO labels: env_label, fault_label (multi-task ready)

OUTPUTS (saved to ./synthetic_dataset_v2/)
  iv_curves_combined.npy   shape (N, 3, 100)
  labels_combined.npy      shape (N, 2)
  metadata_combined.csv
=============================================================================
"""

import os, warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import interpolate, optimize
from scipy.stats import truncnorm as sp_truncnorm
import pvlib
from pyDOE import lhs
from pathlib import Path

warnings.filterwarnings('ignore')

OUT_DIR = Path.home() / "synthetic_dataset3"
OUT_DIR.mkdir(parents=True, exist_ok=True)
N_PER_CLASS   = 200
V_GRID_PTS    = 100
RANDOM_SEED   = 42
PANEL_TECH    = "both"

# Unvalidated placeholder -- see item 5 above. Replace once real
# repeated-measurement noise or instrument spec is available.
NOISE_PCT_OPTIONS = [0.005, 0.012, 0.020]

rng = np.random.default_rng(RANDOM_SEED)


# =============================================================================
# SECTION 1 — PANEL PARAMETERS (Paper 6, Table 2)
# =============================================================================
PANELS = {
    "SP090P": {
        "I_sc_ref": 5.41, "V_oc_ref": 22.5, "I_mp_ref": 5.00, "V_mp_ref": 18.0,
        "N_s": 36, "n_substrings": 3,   # ASSUMPTION: typical for a small 36-cell
                                          # module -- verify against the real
                                          # panel's actual bypass-diode count if
                                          # datasheet/teardown info is available
        "a_ref": 1.3 * 36 * 0.02585,
        "I_L_ref": 5.41,
        "I_o_ref": 5.41 / np.exp(22.5 / (1.3 * 36 * 0.02585)),
        "R_s": 0.25, "R_sh_ref": 150.0,
        "alpha_sc": 0.0053, "v_bypass": 0.5,
    },
    "M5-30112": {
        "I_sc_ref": 1.93, "V_oc_ref": 21.6, "I_mp_ref": 1.74, "V_mp_ref": 17.2,
        "N_s": 36, "n_substrings": 3,
        "a_ref": 1.3 * 36 * 0.02585,
        "I_L_ref": 1.93,
        "I_o_ref": 1.93 / np.exp(21.6 / (1.3 * 36 * 0.02585)),
        "R_s": 0.68, "R_sh_ref": 400.0,
        "alpha_sc": 0.0019, "v_bypass": 0.5,
    },
}


# =============================================================================
# SECTION 2 — FAULT DEFINITIONS
#   Cracks Rs_mult/Rsh_mult: FROM the paper's Section 3.3 case study.
#   Cracks IL_mult, and ALL Discoloration values: NOT in the paper -- flagged
#   as estimates pending calibration against real Panel2/Panel3 data (see
#   calibrate_from_real_data() at the bottom of this file).
# =============================================================================
FAULT_DEFS = {
    "Normal": {
        "Rs_mult":  (1.00, 0.05, 0.90, 1.15),
        "Rsh_mult": (1.00, 0.08, 0.85, 1.20),
        "IL_mult":  (1.00, 0.02, 0.96, 1.04),
        "fault_label": 0,
        "source": "manufacturing variation, not a paper-calibrated fault",
    },
    "Cracks": {
        # Rs_mult, Rsh_mult: paper Section 3.3 "a cracked cell is defined
        # with an impact on Rs_mult (mu=1.3,sigma=0.5,min=1.1,max=1.8) and
        # Rsh_mult (mu=0.5,sigma=0.6,min=0.3,max=0.7)" -- USING PAPER'S OWN
        # NUMBERS DIRECTLY NOW (previous script had drifted from these).
        "Rs_mult":  (1.30, 0.50, 1.10, 1.80),
        "Rsh_mult": (0.50, 0.60, 0.30, 0.70),
        "IL_mult":  (0.97, 0.02, 0.93, 1.00),   # NOT in paper -- estimate
        "fault_label": 1,
        "source": "Rs_mult/Rsh_mult from paper Sec 3.3; IL_mult is an estimate",
    },
    "Discoloration": {
        # IL_mult: 4 independent real measurements now available, spanning
        # mild to severe:
        #   Pern et al. (1991), 22nd IEEE PVSC, Table 1: light yellow-brown
        #     EVA -> ~9% efficiency loss (corrected for light scattering: 8.6%)
        #   Jang (2022), Microelec. Reliab. 138, Table 3: real 25-yr aged
        #     module, controlled virgin-vs-discolored EVA swap -> Isc -22.2%
        #   Park et al. (2013), Microelec. Reliab. 53, Fig. 6/7: real
        #     25-yr module, worst discolored cells (#4,#6) vs clean cell (#1)
        #     -> Isc -45%
        #   Pern et al. (1991), Table 2: dark brown EVA -> ~50% loss
        #     (corrected: 42%)
        # Center on the Jang value (cleanest single controlled study) with
        # range covering Pern's mild case to Park's severe case.
        "IL_mult":  (0.78, 0.12, 0.50, 0.91),
        # Rs_mult: Jang measured +15.3% (0.01->0.01 Ohm, tiny in absolute
        # terms); Park measured +10% independently on a different real
        # module. Two independent controlled measurements agree closely.
        "Rs_mult":  (1.12, 0.04, 1.05, 1.20),
        # Rsh_mult: CORRECTED from earlier versions of this script, which
        # assumed Rsh decreases with discoloration. Two controlled
        # experiments (Jang 2022 Table 3: 11.70->31.26 Ohm, +167%; Park et
        # al. 2013: FF "stable or even somewhat increased", consistent with
        # Rsh NOT decreasing) both show Rsh INCREASES, not decreases, with
        # discoloration -- discoloration is an optical transmittance
        # problem, not a junction-shunting problem. (Pern et al. 1991
        # Table 3 suggested the opposite from 3 different uncontrolled
        # weathered modules, but that paper explicitly states "the original
        # data...are unavailable, which prevents an accurate interpretation"
        # -- weighted lower than the two controlled same-cell comparisons.)
        "Rsh_mult": (1.50, 0.35, 1.10, 2.70),
        "fault_label": 2,
        "source": "IL_mult: Pern et al. 1991 + Jang 2022 + Park et al. 2013 "
                   "(3 independent sources, 4 measurements, mild-to-severe); "
                   "Rs_mult: Jang 2022 + Park et al. 2013 (2 independent, agree "
                   "closely: +15.3% and +10%); Rsh_mult: Jang 2022 (controlled) "
                   "+ Park et al. 2013 (FF trend corroborates) -- INCREASES, "
                   "correcting the earlier (wrong) assumption of a decrease",
    },
}

CONDITION_DEFS = {
    "Clean":  {"G_range": (900, 1000), "Tc_range": (35, 50), "env_label": 0},
    "Dirty":  {"G_range": (900, 1000), "Tc_range": (35, 50),
               "IL_env_mult": (0.88, 0.04, 0.78, 0.96),   # from Paper 6 Table 3/4, not Hopwood
               "env_label": 1},
    "Shadow": {"G_range": (900, 1000), "Tc_range": (38, 46),
               "shade_severity_range": (0.80, 0.97),  # fraction of light BLOCKED on the shaded substring
               "n_shaded_substrings": 1,               # how many of n_substrings are covered
               "env_label": 2},
}


# =============================================================================
# SECTION 3 — LATIN HYPERCUBE SAMPLING (paper Section 2.2; matches pvops'
# own generate_many_samples implementation, confirmed by inspecting its
# source directly)
# =============================================================================
def lhs_truncnorm_samples(fault_def, n, rng_obj):
    """
    Jointly sample (Rs_mult, Rsh_mult, IL_mult) for n curves using Latin
    Hypercube Sampling, mapped through each parameter's truncated-Gaussian
    quantile function -- this is what the paper's Section 2.2 specifies,
    and what pvops.iv.simulator.Simulator.generate_many_samples() actually
    does internally (uses pyDOE.lhs then truncnorm.ppf per column).
    """
    keys = ["Rs_mult", "Rsh_mult", "IL_mult"]
    design = lhs(len(keys), samples=n, random_state=int(rng_obj.integers(0, 2**31 - 1)))
    out = {}
    for i, k in enumerate(keys):
        mean, std, lo, hi = fault_def[k]
        a, b = (lo - mean) / std, (hi - mean) / std
        out[k] = sp_truncnorm.ppf(design[:, i], a, b, loc=mean, scale=std)
    return out  # dict of arrays, each shape (n,)


# =============================================================================
# SECTION 4 — WHOLE-MODULE CURVE (used for Clean/Dirty/Cracks/Discoloration
# -- these are reasonably uniform across a small single module, unlike
# external shading, so the simpler whole-module treatment is appropriate)
# =============================================================================
def simulate_whole_module(panel, G, Tc, Rs_mult, Rsh_mult, IL_mult, n_points=300):
    Rs_eff  = panel["R_s"]      * Rs_mult
    Rsh_eff = panel["R_sh_ref"] * Rsh_mult
    IL_eff  = panel["I_L_ref"]  * IL_mult

    try:
        IL_c, I0, Rs_c, Rsh_c, nNs = pvlib.pvsystem.calcparams_desoto(
            effective_irradiance=G, temp_cell=Tc,
            alpha_sc=panel["alpha_sc"], a_ref=panel["a_ref"],
            I_L_ref=IL_eff, I_o_ref=panel["I_o_ref"],
            R_sh_ref=Rsh_eff, R_s=Rs_eff,
            EgRef=1.121, dEgdT=-0.0002677,
        )
    except Exception:
        return None
    if IL_c <= 0 or I0 <= 0 or Rsh_c <= 0 or Rs_c < 0:
        return None

    try:
        Voc_est = float(nNs * np.log(max(IL_c / I0, 1.0)))
        Voc_est = min(Voc_est, panel["V_oc_ref"] * 1.05)
    except Exception:
        Voc_est = panel["V_oc_ref"]

    V_sweep = np.linspace(0.0, Voc_est * 0.995, n_points)
    try:
        I_sweep = pvlib.pvsystem.i_from_v(
            voltage=V_sweep, photocurrent=IL_c, saturation_current=I0,
            resistance_series=Rs_c, resistance_shunt=Rsh_c, nNsVth=nNs,
            method='lambertw',
        )
    except Exception:
        return None
    I_sweep = np.clip(np.asarray(I_sweep, dtype=float), 0.0, None)
    valid = I_sweep >= 1e-4
    if valid.sum() < 10:
        return None
    return V_sweep[valid], I_sweep[valid]


# =============================================================================
# SECTION 5 — SUBSTRING + BYPASS-DIODE SHADING MODEL (Algorithm 1)
# =============================================================================
def simulate_substring(panel, G, Tc, ns_sub, Rs_mult=1.0, Rsh_mult=1.0, IL_mult=1.0,
                        n_points=200):
    """
    Simulate ONE substring of ns_sub cells (out of the module's total N_s).
    a_ref, Rs, Rsh scale linearly with cell count (standard lumped-parameter
    convention); I_L_ref is a per-cell property and does NOT scale with
    cell count (series cells share the same current).

    IMPORTANT: I_o_ref must be RECOMPUTED for the substring's own (scaled)
    a_ref and Voc -- I0 and 'a' are only physically meaningful as a matched
    pair (they always appear together as exp(V/a) with I0 as the
    prefactor). Reusing the full module's I_o_ref with a substring's
    smaller a_ref silently breaks that consistency and gives a wrong
    (inflated) Isc once solved -- confirmed by testing: doing this wrong
    gave Isc=6.98A for a substring whose module-level Isc is ~5.2A.
    """
    frac = ns_sub / panel["N_s"]
    a_ref_sub  = panel["a_ref"]     * frac
    Rs_ref_sub = panel["R_s"]       * frac * Rs_mult
    Rsh_ref_sub= panel["R_sh_ref"]  * frac * Rsh_mult
    IL_ref_sub = panel["I_L_ref"]   * IL_mult
    Voc_ref_sub = panel["V_oc_ref"] * frac   # cells identical & in series -> Voc scales with count
    I_o_ref_sub = IL_ref_sub / (np.exp(Voc_ref_sub / a_ref_sub) - 1)

    try:
        IL_c, I0, Rs_c, Rsh_c, nNs = pvlib.pvsystem.calcparams_desoto(
            effective_irradiance=G, temp_cell=Tc,
            alpha_sc=panel["alpha_sc"], a_ref=a_ref_sub,
            I_L_ref=IL_ref_sub, I_o_ref=I_o_ref_sub,
            R_sh_ref=Rsh_ref_sub, R_s=Rs_ref_sub,
            EgRef=1.121, dEgdT=-0.0002677,
        )
    except Exception:
        return None
    if IL_c <= 0 or I0 <= 0 or Rsh_c <= 0 or Rs_c < 0:
        return None

    Voc_est = float(nNs * np.log(max(IL_c / I0, 1.0)))
    V_sweep = np.linspace(0.0, max(Voc_est, 0.05) * 1.02, n_points)
    try:
        I_sweep = pvlib.pvsystem.i_from_v(
            voltage=V_sweep, photocurrent=IL_c, saturation_current=I0,
            resistance_series=Rs_c, resistance_shunt=Rsh_c, nNsVth=nNs,
            method='lambertw',
        )
    except Exception:
        return None
    return V_sweep, np.clip(np.asarray(I_sweep, dtype=float), 0.0, None)


def combine_series_with_bypass(substring_curves, v_bypass, n_common=400):
    """
    Combine substrings in series with a bypass-diode voltage clamp --
    a direct (simplified) implementation of Hopwood et al.'s Algorithm 1:
    at a common current I, sum each substring's voltage; if a substring
    cannot sustain that much current on its own, its bypass diode
    activates and clamps its voltage contribution at -v_bypass.
    """
    Isc_list = [I[0] for _, I in substring_curves]
    I_common = np.linspace(0, max(Isc_list) * 1.15, n_common)

    V_total = np.zeros(n_common)
    for V_s, I_s in substring_curves:
        order = np.argsort(I_s)
        I_sorted, V_sorted = I_s[order], V_s[order]
        Isc_sub = I_sorted[-1]
        V_contribution = np.interp(I_common, I_sorted, V_sorted,
                                    left=V_sorted[-1], right=-v_bypass)
        V_contribution = np.where(I_common > Isc_sub, -v_bypass, V_contribution)
        V_total += V_contribution

    valid = V_total >= 0
    V_out, I_out = V_total[valid], I_common[valid]
    order = np.argsort(V_out)   # ascending V, required for correct downstream interpolation
    return V_out[order], I_out[order]


def simulate_shaded_module(panel, G_ambient, Tc, shade_severity, n_shaded,
                            Rs_mult=1.0, Rsh_mult=1.0, IL_mult=1.0):
    """
    Build a full module curve where n_shaded of panel['n_substrings'] are
    covered (reduced irradiance), the rest see full ambient G. THIS is
    what produces the real bypass-diode knee/step -- a uniform IL_env_mult
    applied to the whole module (the original script's approach) cannot.
    """
    n_sub = panel["n_substrings"]
    ns_per_sub = panel["N_s"] // n_sub
    curves = []
    for i in range(n_sub):
        G_sub = G_ambient * (1 - shade_severity) if i < n_shaded else G_ambient
        c = simulate_substring(panel, G_sub, Tc, ns_per_sub, Rs_mult, Rsh_mult, IL_mult)
        if c is None:
            return None
        curves.append(c)
    V, I = combine_series_with_bypass(curves, panel["v_bypass"])
    if len(V) < 10:
        return None
    return V, I


# =============================================================================
# SECTION 6 — MATCHED REFERENCE CURVE (per-sample, same G & Tc)
# =============================================================================
def build_matched_reference(panel, G, Tc, V_grid):
    r = simulate_whole_module(panel, G, Tc, 1.0, 1.0, 1.0)
    if r is None:
        return panel["I_sc_ref"] * (G / 1000.0) * np.ones_like(V_grid)
    V, I = r
    fn = interpolate.interp1d(V, I, kind='linear', bounds_error=False, fill_value=0.0)
    return np.clip(fn(V_grid), 0.0, None)


# =============================================================================
# SECTION 7 — 3-CHANNEL TENSOR
# =============================================================================
def make_tensor(V, I, I_ref):
    ch0 = I
    ch1 = I - I_ref
    ch2 = np.gradient(I, V + 1e-9)
    return np.stack([ch0, ch1, ch2], axis=0)


# =============================================================================
# SECTION 8 — CALIBRATION UTILITY (run once real Panel2/Panel3 data exists)
# =============================================================================
def fit_diode_params(V_meas, I_meas, panel, G, Tc):
    """
    Fit (Rs_mult, Rsh_mult, IL_mult) to a REAL measured curve by
    least-squares against simulate_whole_module(). Use this on your real
    Paper 6 Panel2 (discoloration), Panel3 (cracks), PanelB, PanelC curves
    once loaded via preprocess_pv_dataset.py, to replace the placeholder
    multiplier ranges above with empirically-grounded ones.

    Returns dict(Rs_mult, Rsh_mult, IL_mult) that best reproduces the
    measured curve.
    """
    V_meas = np.asarray(V_meas, dtype=float)
    I_meas = np.asarray(I_meas, dtype=float)

    def resid(x):
        Rs_m, Rsh_m, IL_m = x
        r = simulate_whole_module(panel, G, Tc, Rs_m, Rsh_m, IL_m)
        if r is None:
            return np.full_like(V_meas, 1e3)
        V_s, I_s = r
        fn = interpolate.interp1d(V_s, I_s, kind='linear',
                                   bounds_error=False, fill_value=0.0)
        I_pred = fn(V_meas)
        return I_pred - I_meas

    x0 = [1.0, 1.0, 1.0]
    bounds = ([0.5, 0.1, 0.3], [8.0, 1.3, 1.1])
    result = optimize.least_squares(resid, x0, bounds=bounds)
    return dict(Rs_mult=result.x[0], Rsh_mult=result.x[1], IL_mult=result.x[2],
                cost=result.cost)


def calibrate_from_real_data(real_curves_dict, panels=PANELS):
    """
    real_curves_dict format:
        {
          "SP090P": {
              "healthy":       (V_array, I_array, G, Tc),
              "discoloration": (V_array, I_array, G, Tc),
              "cracks":        (V_array, I_array, G, Tc),
          },
          "M5-30112": {...}
        }
    Load these from your real Paper 6 dataset (via preprocess_pv_dataset.py)
    and call this function to print empirically-derived multiplier ranges
    to replace the placeholders in FAULT_DEFS above.
    """
    for tech, curves in real_curves_dict.items():
        panel = panels[tech]
        print(f"\n=== {tech} ===")
        healthy_fit = None
        if "healthy" in curves:
            V, I, G, Tc = curves["healthy"]
            healthy_fit = fit_diode_params(V, I, panel, G, Tc)
            print(f"  healthy fit: {healthy_fit}")
        for fault_name in ["discoloration", "cracks"]:
            if fault_name not in curves:
                continue
            V, I, G, Tc = curves[fault_name]
            fit = fit_diode_params(V, I, panel, G, Tc)
            print(f"  {fault_name} fit: {fit}")
            if healthy_fit:
                print(f"    -> relative multipliers vs healthy: "
                      f"Rs_mult={fit['Rs_mult']/healthy_fit['Rs_mult']:.3f}, "
                      f"Rsh_mult={fit['Rsh_mult']/healthy_fit['Rsh_mult']:.3f}, "
                      f"IL_mult={fit['IL_mult']/healthy_fit['IL_mult']:.3f}")


# =============================================================================
# SECTION 9 — GENERATE ONE PANEL'S FULL DATASET
# =============================================================================
def generate_panel_dataset(panel_name, panel, n=N_PER_CLASS):
    print(f"\n{'='*62}\n  Panel: {panel_name}\n{'='*62}")
    V_grid = np.linspace(0.0, panel["V_oc_ref"] * 0.98, V_GRID_PTS)

    tensors, labels, meta = [], [], []

    for fault_name, fault_def in FAULT_DEFS.items():
        for cond_name, cond_def in CONDITION_DEFS.items():
            print(f"  [{fault_name:15s}|{cond_name:6s}] generating {n} "
                  f"(LHS over Rs/Rsh/IL_mult)...", end="", flush=True)

            # Latin Hypercube Sample the fault multipliers jointly, oversample
            # a bit since some draws will fail to converge physically
            lhs_n = int(n * 1.5)
            samples = lhs_truncnorm_samples(fault_def, lhs_n, rng)

            ok = 0
            for i in range(lhs_n):
                if ok >= n:
                    break
                Rs_m, Rsh_m, IL_m = samples["Rs_mult"][i], samples["Rsh_mult"][i], samples["IL_mult"][i]
                G  = float(rng.uniform(*cond_def["G_range"]))
                Tc = float(rng.uniform(*cond_def["Tc_range"]))

                if cond_name == "Shadow":
                    sev = float(rng.uniform(*cond_def["shade_severity_range"]))
                    r = simulate_shaded_module(panel, G, Tc, sev,
                                                cond_def["n_shaded_substrings"],
                                                Rs_m, Rsh_m, IL_m)
                else:
                    IL_env = 1.0
                    if "IL_env_mult" in cond_def:
                        mean, std, lo, hi = cond_def["IL_env_mult"]
                        IL_env = float(sp_truncnorm.rvs(
                            (lo-mean)/std, (hi-mean)/std, loc=mean, scale=std,
                            random_state=int(rng.integers(0, 2**31-1))))
                    r = simulate_whole_module(panel, G, Tc, Rs_m, Rsh_m, IL_m * IL_env)

                if r is None:
                    continue
                V_s, I_s = r
                fn = interpolate.interp1d(V_s, I_s, kind='linear', bounds_error=False,
                                           fill_value=(I_s[0], 0.0))  # below range -> near-Isc, above -> 0
                I_g = np.clip(fn(V_grid), 0.0, None)
                if I_g[0] < 0.02:
                    continue

                I_ref = build_matched_reference(panel, G, Tc, V_grid)

                noise_pct = float(rng.choice(NOISE_PCT_OPTIONS))
                I_g_noisy = np.clip(I_g + rng.normal(0, noise_pct * max(I_g[0], 1e-3), V_GRID_PTS), 0.0, None)

                tensors.append(make_tensor(V_grid, I_g_noisy, I_ref))
                labels.append([cond_def["env_label"], fault_def["fault_label"]])

                P = V_grid * I_g_noisy
                mpp = int(np.argmax(P))
                meta.append(dict(
                    sample_id=f"{panel_name}_{fault_name}_{cond_name}_{ok:04d}",
                    tech=panel_name, fault=fault_name, condition=cond_name,
                    env_label=cond_def["env_label"], fault_label=fault_def["fault_label"],
                    Isc=I_g_noisy[0], Voc=V_grid[-1], Pmpp=P[mpp],
                    Rs_mult=Rs_m, Rsh_mult=Rsh_m, IL_mult=IL_m, G=G, Tc=Tc,
                    noise_pct=noise_pct,
                ))
                ok += 1

            print(f" ✓ {ok}/{n}")

    T = np.stack(tensors, axis=0)
    L = np.array(labels)
    return T, L, meta, V_grid


def normalise(T):
    T = T.copy()
    for i in range(len(T)):
        Isc = T[i, 0, 0]
        if Isc > 1e-3:
            T[i, 0, :] /= Isc
            T[i, 1, :] /= Isc
        peak = np.abs(T[i, 2, :]).max()
        if peak > 1e-6:
            T[i, 2, :] /= peak
    return T


def main():
    panels_to_run = list(PANELS.keys()) if PANEL_TECH == "both" else [PANEL_TECH]
    all_T, all_L, all_meta = [], [], []

    for panel_name in panels_to_run:
        T, L, meta, V_grid = generate_panel_dataset(panel_name, PANELS[panel_name])
        s = panel_name.replace("-", "_")
        np.save(os.path.join(OUT_DIR, f"iv_curves_{s}.npy"), T.astype(np.float32))
        np.save(os.path.join(OUT_DIR, f"labels_{s}.npy"), L.astype(np.int64))
        pd.DataFrame(meta).to_csv(os.path.join(OUT_DIR, f"metadata_{s}.csv"), index=False)
        all_T.append(normalise(T)); all_L.append(L); all_meta.append(pd.DataFrame(meta))

    T_all = np.concatenate(all_T, axis=0)
    L_all = np.concatenate(all_L, axis=0)
    df_all = pd.concat(all_meta, ignore_index=True)
    idx = np.random.default_rng(RANDOM_SEED).permutation(len(T_all))
    np.save(os.path.join(OUT_DIR, "iv_curves_combined.npy"), T_all[idx].astype(np.float32))
    np.save(os.path.join(OUT_DIR, "labels_combined.npy"), L_all[idx].astype(np.int64))
    df_all.iloc[idx].reset_index(drop=True).to_csv(
        os.path.join(OUT_DIR, "metadata_combined.csv"), index=False)

    print(f"\nTotal samples: {len(T_all)}")
    print(f"Saved to: {os.path.abspath(OUT_DIR)}")
    print("\nNEXT STEP: once you have real Panel2/Panel3 (or PanelB/PanelC) curves,\n"
          "call calibrate_from_real_data() to replace the placeholder Discoloration\n"
          "(and refine Cracks) multiplier ranges with empirically-fit values.")


if __name__ == "__main__":
    main()