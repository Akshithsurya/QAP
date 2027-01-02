"""QAP: Quantum Architectural Processor: 3D Superconducting Quantum Processor EDA,
Materials Foundry, Hover Learning Guide, VNA/Cryo Lab & Multi-Engine Simulator.

Install: pip install numpy fastapi uvicorn stim pymatching
Run:     python q_architect_omni.py          -> open http://127.0.0.1:8000
Verify:  python q_architect_omni.py --selftest
"""
import ast
import functools
import gzip
import hashlib
import json
import math
import operator
import os
import re
import sys
import threading
import urllib.request
from collections import Counter, OrderedDict, deque
from pathlib import Path

stim = None
pymatching = None
_QEC_LIBS_LOADED = False


def _load_qec_libs():
    """Lazy-load stim and pymatching only when surface-code QEC is requested."""
    global stim, pymatching, _QEC_LIBS_LOADED
    if not _QEC_LIBS_LOADED:
        _QEC_LIBS_LOADED = True
        try:
            import stim as _stim
            import pymatching as _pm
            stim = _stim
            pymatching = _pm
        except ImportError:
            stim = None
            pymatching = None
    return stim, pymatching


import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import HTMLResponse, RedirectResponse, Response
from pydantic import BaseModel, Field

# ============================================================================
# 1. MATERIALS SCIENCE, BCS / TLS PHYSICS & 3D-IC VIA FOUNDRY CATALOG
# ============================================================================
SUBSTRATES = {
    "sapphire": {
        "name": "C-Plane Sapphire (Al2O3)", "short": "Sapphire",
        "eps_r": 9.4, "tan_d": 1.8e-7, "k_4k": 42.0, "wafer_mm": 100,
        "color_3d": "#c8e3f8", "color_dark": "#102130",
        "plain": "Ultra-clean synthetic crystal. Absorbs almost no microwave energy, giving the longest qubit lifetimes.",
        "notes": "Ultra-low bulk dielectric loss; premier substrate for >300 us alpha-Ta transmons.",
    },
    "si_hr": {
        "name": "High-Res Silicon <100>", "short": "HR-Si",
        "eps_r": 11.7, "tan_d": 5.0e-7, "k_4k": 25.0, "wafer_mm": 200,
        "color_3d": "#c2cfd9", "color_dark": "#16202a",
        "plain": "Industry-standard semiconductor wafer. Easy to etch 3D through-silicon vias (TSVs) for large chips.",
        "notes": "CMOS-compatible >10 kOhm-cm wafer; standard for TSVs and flip-chip interposers.",
    },
    "si_fz": {
        "name": "Float-Zone Silicon (FZ-Si)", "short": "FZ-Si",
        "eps_r": 11.7, "tan_d": 2.4e-7, "k_4k": 35.0, "wafer_mm": 150,
        "color_3d": "#cedbe6", "color_dark": "#14222c",
        "plain": "Extra-pure silicon grown without a crucible so oxygen defects stay out. Great balance of T1 and 3D fab.",
        "notes": "Ultra-pure oxygen-free silicon with suppressed bulk TLS loss.",
    },
    "sic": {
        "name": "4H Silicon Carbide (SiC)", "short": "4H-SiC",
        "eps_r": 9.7, "tan_d": 4.2e-7, "k_4k": 60.0, "wafer_mm": 150,
        "color_3d": "#bdd6cf", "color_dark": "#122422",
        "plain": "Rugged crystal that conducts heat well and also hosts spin-defect quantum memories.",
        "notes": "High thermal conductivity and spin-defect compatibility.",
    },
    "diamond": {
        "name": "Single-Crystal Diamond", "short": "Diamond",
        "eps_r": 5.7, "tan_d": 1.2e-7, "k_4k": 180.0, "wafer_mm": 25,
        "color_3d": "#dcf0ff", "color_dark": "#142636",
        "plain": "Lowest dielectric loss and best thermal conductor, but only available in tiny expensive wafers.",
        "notes": "Lowest bulk loss & highest thermal conductivity; small wafer diameter.",
    },
    "soi": {
        "name": "Silicon-on-Insulator (SOI)", "short": "SOI",
        "eps_r": 11.2, "tan_d": 3.5e-6, "k_4k": 12.0, "wafer_mm": 200,
        "color_3d": "#cbd3dc", "color_dark": "#1d222b",
        "plain": "Silicon with a buried glass layer. Useful for photonics and membranes, but the glass lowers T1.",
        "notes": "Buried SiO2 oxide adds TLS loss; used for membrane/photonic integration.",
    },
    "mgo": {
        "name": "Magnesium Oxide (MgO)", "short": "MgO",
        "eps_r": 9.8, "tan_d": 6.0e-7, "k_4k": 30.0, "wafer_mm": 50,
        "color_3d": "#d8e0e8", "color_dark": "#1b242c",
        "plain": "Crystal lattice matches nitride superconductors (NbN, TiN) for very clean epitaxial films.",
        "notes": "Epitaxial match for NbN and TiN thin films.",
    },
    "quartz": {
        "name": "Fused Quartz (SiO2)", "short": "Quartz",
        "eps_r": 3.8, "tan_d": 1.2e-5, "k_4k": 0.4, "wafer_mm": 100,
        "color_3d": "#ddd8ee", "color_dark": "#1e1b2e",
        "plain": "Amorphous glass. Cheap and low permittivity, but full of atomic two-level defects that drain qubit energy.",
        "notes": "Low permittivity but high amorphous-oxide TLS loss (limits T1).",
    },
}

METALS = {
    "ta_alpha": {
        "name": "Alpha-Tantalum (a-Ta)", "short": "a-Ta",
        "tc_k": 4.4, "lk_ph_sq": 0.12, "lambda_l_nm": 110.0, "xi_0_nm": 93.0,
        "oxide_nm": 2.5, "surf_tan_d": 1.1e-3, "color_3d": "#0ea5e9",
        "plain": "The coherence champion. Forms a thin, stoichiometric Ta2O5 surface oxide with very few lossy defects.",
        "notes": "BCC alpha-phase Ta forms clean Ta2O5 oxide; state-of-the-art T1 coherence.",
    },
    "nb": {
        "name": "Niobium (Nb)", "short": "Nb",
        "tc_k": 9.2, "lk_ph_sq": 0.08, "lambda_l_nm": 45.0, "xi_0_nm": 38.0,
        "oxide_nm": 5.0, "surf_tan_d": 2.4e-3, "color_3d": "#3b82f6",
        "plain": "The industry workhorse. Superconducts up to 9.2 K, though its mixed surface sub-oxides add microwave loss.",
        "notes": "High Tc (9.2 K) and low kinetic inductance; Nb2O5 sub-oxides increase TLS.",
    },
    "al": {
        "name": "Aluminum (Al)", "short": "Al",
        "tc_k": 1.2, "lk_ph_sq": 0.25, "lambda_l_nm": 50.0, "xi_0_nm": 1600.0,
        "oxide_nm": 3.0, "surf_tan_d": 1.6e-3, "color_3d": "#94a3b8",
        "plain": "Used for almost every Josephson junction because AlOx grows uniformly. Sensitive to heat above ~100 mK.",
        "notes": "Standard Josephson junction material; low Tc makes it sensitive above 100 mK.",
    },
    "tin": {
        "name": "Titanium Nitride (TiN)", "short": "TiN",
        "tc_k": 4.5, "lk_ph_sq": 1.80, "lambda_l_nm": 260.0, "xi_0_nm": 12.0,
        "oxide_nm": 2.0, "surf_tan_d": 1.3e-3, "color_3d": "#f59e0b",
        "plain": "Chemically tough ceramic-like metal. High kinetic inductance lets you shrink readout resonators.",
        "notes": "Chemically inert nitride; high kinetic inductance enables compact resonators.",
    },
    "nbtin": {
        "name": "NbTiN", "short": "NbTiN",
        "tc_k": 14.0, "lk_ph_sq": 2.40, "lambda_l_nm": 220.0, "xi_0_nm": 6.0,
        "oxide_nm": 3.2, "surf_tan_d": 1.8e-3, "color_3d": "#eab308",
        "plain": "Stays superconducting at high temperatures (14 K) and strong magnetic fields without losing coherence.",
        "notes": "Ultra-high Tc (14 K) and magnetic-field resilience for flux-tunable circuits.",
    },
    "nbn": {
        "name": "Niobium Nitride (NbN)", "short": "NbN",
        "tc_k": 15.5, "lk_ph_sq": 3.10, "lambda_l_nm": 280.0, "xi_0_nm": 5.0,
        "oxide_nm": 3.5, "surf_tan_d": 2.0e-3, "color_3d": "#8b5cf6",
        "plain": "Highest critical temperature in the catalog (15.5 K). Great for high-impedance circuits and TSV liners.",
        "notes": "Highest Tc nitride film; ideal for high-impedance resonators & TSV liners.",
    },
    "gral": {
        "name": "Granular Aluminum (grAl)", "short": "grAl",
        "tc_k": 2.1, "lk_ph_sq": 45.0, "lambda_l_nm": 1200.0, "xi_0_nm": 8.0,
        "oxide_nm": 4.0, "surf_tan_d": 2.6e-3, "color_3d": "#10b981",
        "plain": "Nanoscale aluminum grains in oxide. Acts like a compact superinductor (>40 pH/sq) for fluxonium qubits.",
        "notes": "Extreme kinetic inductance (>40 pH/sq) for superinductors & fluxonium.",
    },
    "more": {
        "name": "Molybdenum Rhenium (MoRe)", "short": "MoRe",
        "tc_k": 9.8, "lk_ph_sq": 0.90, "lambda_l_nm": 160.0, "xi_0_nm": 10.0,
        "oxide_nm": 3.0, "surf_tan_d": 2.1e-3, "color_3d": "#ec4899",
        "plain": "Low-stress amorphous alloy that bonds cleanly to semiconductors in hybrid spin-superconducting chips.",
        "notes": "Low-stress amorphous alloy; popular for hybrid spin/superconducting devices.",
    },
}

PASSIVATIONS = {
    "uhv_anneal": {
        "name": "UHV Thermal Anneal + Ar Mill", "tls_mult": 0.72,
        "plain": "Bakes the wafer in ultra-high vacuum to strip water and carbon before metal deposition.",
        "notes": "Removes surface hydrocarbons and densifies metal-substrate interface.",
    },
    "hf_boe": {
        "name": "HF / BOE Oxide Strip", "tls_mult": 0.85,
        "plain": "Chemical dip that dissolves messy native oxide right before patterning.",
        "notes": "Strips native SiO2/Nb2O5 prior to metallization.",
    },
    "standard": {
        "name": "Standard Solvent + O2 Asher", "tls_mult": 1.00,
        "plain": "Routine cleanroom wash. Reliable baseline, leaves moderate surface defects.",
        "notes": "Baseline cleanroom lithography prep.",
    },
    "ald_al2o3": {
        "name": "Al2O3 ALD Passivation Cap", "tls_mult": 1.15,
        "plain": "Protective atomic-layer blanket that stops oxidation over months, at a small T1 cost.",
        "notes": "Prevents aging but adds thin conformal dielectric layer.",
    },
    "uncleaned": {
        "name": "Uncleaned Native Oxide", "tls_mult": 1.65,
        "plain": "Skipped surface prep. Leftover resist and thick oxide rapidly drain qubit energy.",
        "notes": "Thick amorphous oxide & resist residue severely degrade T1.",
    },
}

VIA_TYPES = {
    "indium_bump": {
        "name": "Indium Bump Bond", "l_ph": 12.0, "loss_per_via": 1.4e-7, "tc_k": 3.4,
        "plain": "Soft superconducting indium pillars that cold-weld two facing chips together (flip-chip).",
    },
    "tsv": {
        "name": "TiN/Nb-Lined TSV", "l_ph": 28.0, "loss_per_via": 3.2e-7, "tc_k": 9.0,
        "plain": "Through-Silicon Via: vertical hole etched straight through the wafer and plated with superconductor.",
    },
    "airbridge": {
        "name": "Al Airbridge Crossover", "l_ph": 7.5, "loss_per_via": 0.9e-7, "tc_k": 1.2,
        "plain": "Microscopic suspended aluminum arch that hops a signal line over another with minimal capacitance.",
    },
}


@functools.lru_cache(maxsize=512)
def _elliptic_k_cached(m_round):
    a, b = 1.0, math.sqrt(1.0 - m_round)
    for _ in range(18):
        a, b = 0.5 * (a + b), math.sqrt(a * b)
        if abs(a - b) < 1e-14:
            break
    return math.pi / (2.0 * a)


def elliptic_k(m):
    """Complete elliptic integral of the first kind K(m) via AGM (cached)."""
    m_clamped = max(1e-12, min(1.0 - 1e-12, float(m)))
    return _elliptic_k_cached(round(m_clamped, 10))


@functools.lru_cache(maxsize=512)
def _transmon_exact_cached(ej_r, ec_r, n_cut):
    ns = np.arange(-n_cut, n_cut + 1, dtype=float)
    diag = 4.0 * ec_r * (ns ** 2)
    off = np.full(len(ns) - 1, -0.5 * ej_r, dtype=float)
    h_mat = np.diag(diag) + np.diag(off, 1) + np.diag(off, -1)
    ev = np.linalg.eigvalsh(h_mat)
    f01_exact = max(0.5, float(ev[1] - ev[0]))
    alpha_exact_mhz = float(((ev[2] - ev[1]) - (ev[1] - ev[0])) * 1000.0)
    return f01_exact, alpha_exact_mhz


def transmon_exact_spectrum(ej_ghz, ec_ghz, n_cut=25):
    """Exact transmon Hamiltonian diagonalization in the charge basis |n>, n in [-n_cut, n_cut]."""
    return _transmon_exact_cached(round(float(ej_ghz), 5), round(float(ec_ghz), 5), int(n_cut))


def allocate_frequencies(n_q, edges, f01_ghz, alpha_mhz):
    """Collision-free frequency assignment using DSATUR graph coloring."""
    if n_q <= 0:
        return []
    abs_alpha = abs(float(alpha_mhz)) / 1000.0
    adj = [set() for _ in range(n_q)]
    for a, b in (edges or []):
        if 0 <= a < n_q and 0 <= b < n_q and a != b:
            adj[a].add(b)
            adj[b].add(a)

    colors = [-1] * n_q
    sat = [set() for _ in range(n_q)]
    for _ in range(n_q):
        u = max(
            (i for i in range(n_q) if colors[i] == -1),
            key=lambda i: (len(sat[i]), len(adj[i]), -i),
        )
        c = 0
        while c in sat[u]:
            c += 1
        colors[u] = c
        for nb in adj[u]:
            if colors[nb] == -1:
                sat[nb].add(c)

    k = max(colors) + 1 if colors else 1
    cr_max = abs_alpha - 0.040

    if k == 1:
        offsets = [0.0]
    elif (k - 1) * 0.070 <= cr_max:
        step = min(0.095, cr_max / (k - 1))
        step = max(0.070, round(step, 3))
        if (k - 1) * step > cr_max:
            step = math.floor((cr_max / (k - 1)) * 1000.0) / 1000.0
        center = (k - 1) * step / 2.0
        offsets = [round(c * step - center, 3) for c in range(k)]
    else:
        offsets = [0.0]
        cands = []
        for s in range(1, 180):
            cands.append(round(s * 0.005, 3))
            cands.append(round(-s * 0.005, 3))
        while len(offsets) < k:
            best = None
            best_score = (1e9, 1e9)
            for cand in cands:
                ok = True
                above_cr = 0
                for prev in offsets:
                    df = abs(cand - prev)
                    if df < 0.068 or abs(df - abs_alpha) < 0.040:
                        ok = False
                        break
                    if df >= abs_alpha:
                        above_cr += 1
                if ok:
                    score = (above_cr, abs(cand))
                    if score < best_score:
                        best_score = score
                        best = cand
            offsets.append(best if best is not None else round(offsets[-1] + 0.080, 3))
        mean_off = sum(offsets) / len(offsets)
        offsets = [round(o - mean_off, 3) for o in offsets]

    return [round(float(f01_ghz) + offsets[colors[i]], 3) for i in range(n_q)]


def _suggest_detune_freq(node, q_freqs, edges, f01_ghz, alpha_mhz):
    """Find a collision-free replacement frequency for a single qubit, preferring df < |alpha|."""
    n_q = len(q_freqs)
    abs_alpha = abs(float(alpha_mhz)) / 1000.0
    nbs = [b if a == node else a for a, b in (edges or []) if (a == node or b == node) and 0 <= a < n_q and 0 <= b < n_q]
    nb_freqs = [q_freqs[nb] for nb in nbs]
    best = None
    best_score = (1e9, 1e9)
    for step in range(-120, 121):
        cand = round(float(f01_ghz) + step * 0.005, 3)
        ok = True
        above_cr = 0
        for nf in nb_freqs:
            df = abs(cand - nf)
            if df < 0.068 or abs(df - abs_alpha) < 0.040:
                ok = False
                break
            if df >= abs_alpha:
                above_cr += 1
        if ok:
            score = (above_cr, abs(cand - float(f01_ghz)))
            if score < best_score:
                best_score = score
                best = cand
    return best if best is not None else round(float(q_freqs[node]) + 0.090, 3)


def compute_material_stack(spec):
    """Compute superconducting transmon + CPW + BCS + TLS + cQED readout + 3D-IC VIA physics."""
    sub = SUBSTRATES.get(spec.substrate, SUBSTRATES["sapphire"])
    met = METALS.get(spec.metal, METALS["ta_alpha"])
    pas = PASSIVATIONS.get(spec.passivation, PASSIVATIONS["uhv_anneal"])
    vt = VIA_TYPES.get(spec.via_type, VIA_TYPES["indium_bump"])

    temp_k = max(0.008, spec.temp_mk / 1000.0)
    # Ambegaokar-Baratoff Al/AlOx/Al junction with finite-T BCS gap suppression (Tc_Al = 1.20 K)
    exposure = max(0.05, spec.ox_pressure_torr * spec.ox_time_min)
    d_ox_nm = 0.92 + 0.145 * math.log1p(exposure)
    jc_ua_um2 = 4.9 * math.exp(-(d_ox_nm - 1.15) / 0.115)
    al_gap_ratio = math.sqrt(max(0.05, 1.0 - (temp_k / 1.20) ** 4))
    delta_al_mev = 0.18 * al_gap_ratio
    ic_na = max(3.0, jc_ua_um2 * spec.jj_area_um2 * 1000.0 * al_gap_ratio * math.tanh(0.18 * 11.6045 / (2.0 * temp_k)))
    rn_kohm = (math.pi * delta_al_mev / 2.0) / (ic_na * 1e-3)
    lj_nh = 329.105 / ic_na

    ej_ghz = 0.49669 * ic_na
    eps_eff = 0.5 * (1.0 + sub["eps_r"])
    c_shunt_ff = 14.0 + 0.20 * eps_eff * (spec.pad_width_um / max(6.0, spec.pad_gap_um)) * 12.0
    c_shunt_ff = max(25.0, min(180.0, c_shunt_ff))
    ec_ghz = 19.3703 / c_shunt_ff
    f01_approx_ghz = max(1.2, math.sqrt(8.0 * ej_ghz * ec_ghz) - ec_ghz)
    alpha_approx_mhz = -ec_ghz * 1000.0
    f01_exact_ghz, alpha_exact_mhz = transmon_exact_spectrum(ej_ghz, ec_ghz)
    f01_ghz = f01_exact_ghz
    alpha_mhz = alpha_exact_mhz
    f01_diff_mhz = round((f01_exact_ghz - f01_approx_ghz) * 1000.0, 1)
    alpha_diff_mhz = round(alpha_exact_mhz - alpha_approx_mhz, 1)
    ej_ec = ej_ghz / ec_ghz

    # Koch et al. (2007) asymptotic peak-to-peak charge dispersion epsilon_0 (MHz)
    charge_disp_mhz = 16.0 * math.sqrt(2.0 / math.pi) * ((ej_ec / 2.0) ** 0.75) * math.exp(-math.sqrt(8.0 * ej_ec)) * ec_ghz * 1000.0

    # Exact conformal-mapping CPW geometric inductance L_g + sheet kinetic inductance L_k (Gao 2008)
    k0 = spec.cpw_w_um / (spec.cpw_w_um + 2.0 * spec.cpw_s_um)
    k0p = math.sqrt(max(1e-12, 1.0 - k0 * k0))
    ratio_k = elliptic_k(k0p * k0p) / elliptic_k(k0 * k0)
    mu0 = 4.0 * math.pi * 1e-7
    lg_h_per_m = (mu0 / 4.0) * ratio_k
    lk_h_per_m = (met["lk_ph_sq"] * 1e-12) / (max(3.0, spec.cpw_w_um) * 1e-6)
    lk_corr = (lg_h_per_m + lk_h_per_m) / max(1e-12, lg_h_per_m)
    alpha_k = lk_h_per_m / max(1e-12, lg_h_per_m + lk_h_per_m)
    z0_geom = (30.0 * math.pi / math.sqrt(eps_eff)) * ratio_k
    z0_ohm = z0_geom * math.sqrt(lk_corr)
    v_ph = 2.99792458e8 / math.sqrt(eps_eff * lk_corr)
    f_res_ghz = v_ph / (4.0 * spec.res_len_mm * 1e-3) / 1e9

    n_q = max(1, len(spec.qubits)) if spec.qubits else 4
    n_vias = max(0, len(spec.vias)) if spec.vias else 0
    via_l_total_ph = n_vias * vt["l_ph"]
    via_loss = (n_vias / max(1.0, n_q)) * vt["loss_per_via"]

    # Multi-interface TLS participation model (MA, MS, SA) with thermal TLS saturation tanh(hf / 2kBT)
    omega = 2.0 * math.pi * f01_ghz * 1e9
    gap_scale = (20.0 / max(6.0, spec.pad_gap_um)) ** 0.85
    p_ma = 0.45e-4 * gap_scale * (met["oxide_nm"] / 3.0)
    p_ms = 0.70e-4 * gap_scale * (9.4 / max(3.5, sub["eps_r"])) ** 0.25
    p_sa = 0.45e-4 * gap_scale * (9.4 / max(3.5, sub["eps_r"])) ** 0.35
    hf_kt = (0.0479924 * f01_ghz) / temp_k
    tls_sat = math.tanh(min(40.0, 0.5 * hf_kt))
    loss_bulk = sub["tan_d"] * 0.82 * tls_sat
    loss_ma = p_ma * met["surf_tan_d"] * pas["tls_mult"] * tls_sat
    loss_ms = p_ms * (0.75 * met["surf_tan_d"] + 0.25 * 2.5e-3) * pas["tls_mult"] * tls_sat
    loss_sa = p_sa * (1.8e-3 * pas["tls_mult"]) * tls_sat
    loss_surf = loss_ma + loss_ms + loss_sa
    tan_d_eff = loss_bulk + loss_surf + via_loss
    q_int = 1.0 / max(1e-9, tan_d_eff)
    t1_bulk_us = (1.0 / max(1e-12, loss_bulk) / omega) * 1e6
    t1_surf_us = (1.0 / max(1e-12, loss_surf) / omega) * 1e6
    t1_via_us = (1.0 / max(1e-12, via_loss) / omega) * 1e6 if via_loss > 0 else 1e9
    t1_tls_us = (q_int / omega) * 1e6

    # Self-consistent resonator Q_ext, loaded Q_L, linewidth kappa/2pi, and Purcell limit
    q_ext = 1.15e4
    q_tot = 1.0 / (1.0 / q_int + 1.0 / q_ext)
    kappa_mhz = (f_res_ghz * 1000.0) / q_tot
    delta_signed_ghz = f01_ghz - f_res_ghz
    delta_ghz = max(0.08, abs(delta_signed_ghz))
    g_ghz = spec.coupling_g_mhz / 1000.0
    purcell_supp = 18.0 if getattr(spec, "purcell_filter", False) else 1.0
    gamma_purcell_hz = ((g_ghz / delta_ghz) ** 2 * (kappa_mhz * 1e6) * 2.0 * math.pi) / purcell_supp
    t1_purcell_us = 1e6 / max(1.0, gamma_purcell_hz)

    # BCS quasiparticle relaxation
    tc_eff = min(met["tc_k"], vt["tc_k"]) if n_vias > 0 else met["tc_k"]
    bcs_gap_uev = 1.764 * 86.1733 * met["tc_k"]
    pair_break_ghz = 2.0 * bcs_gap_uev * 0.241799
    delta_k = 1.764 * tc_eff * math.sqrt(max(0.01, 1.0 - (temp_k / max(0.05, tc_eff)) ** 4))
    x_qp = math.sqrt(2.0 * math.pi * temp_k / max(0.1, delta_k)) * math.exp(-delta_k / temp_k) + 1e-7
    gamma_qp_hz = x_qp * omega * 0.045
    t1_qp_us = 1e6 / max(1.0, gamma_qp_hz)

    t1_us = 1.0 / (1.0 / t1_tls_us + 1.0 / t1_purcell_us + 1.0 / t1_qp_us)

    # Exact dispersive shift chi/2pi (MHz) using exact |alpha| and signed detuning
    abs_alpha_exact_ghz = abs(alpha_mhz) / 1000.0
    denom_chi = delta_signed_ghz - abs_alpha_exact_ghz if delta_signed_ghz < 0 else delta_signed_ghz + abs_alpha_exact_ghz
    if abs(denom_chi) < 0.06:
        denom_chi = 0.06 if denom_chi >= 0 else -0.06
    chi_mhz = -(g_ghz ** 2 / max(0.08, abs(delta_signed_ghz))) * (abs_alpha_exact_ghz / max(0.06, abs(denom_chi))) * 1000.0

    # Physics-based pure dephasing T_phi: Clerk-Utami thermal photon shot noise + charge dispersion + 1/f TLS floor
    t_eff_rad_k = max(temp_k, 0.042)
    n_th_res = 1.0 / max(1e-6, math.exp(min(60.0, (0.0479924 * f_res_ghz) / t_eff_rad_k)) - 1.0)
    kappa_rad_s = 2.0 * math.pi * kappa_mhz * 1e6
    chi_rad_s = 2.0 * math.pi * abs(chi_mhz) * 1e6
    z_cu = (1.0 + 2j * chi_rad_s / kappa_rad_s) ** 2 + (8j * chi_rad_s * n_th_res) / kappa_rad_s
    gamma_phi_th = max(0.0, 0.5 * kappa_rad_s * (np.sqrt(z_cu).real - 1.0))
    gamma_phi_charge = 2.0 * math.pi * (charge_disp_mhz * 1e6) * 0.08
    gamma_phi_1f = (1.0 / max(40e-6, t1_us * 1e-6 * 1.9 / pas["tls_mult"]))
    t_phi_us = 1e6 / max(1.0, gamma_phi_th + gamma_phi_charge + gamma_phi_1f)
    t_phi_echo_us = 1e6 / max(1.0, gamma_phi_th + 0.18 * gamma_phi_charge + 0.35 * gamma_phi_1f)
    t2_us = 1.0 / (1.0 / (2.0 * t1_us) + 1.0 / t_phi_us)
    t2_echo_us = 1.0 / (1.0 / (2.0 * t1_us) + 1.0 / t_phi_echo_us)

    # Thermal qubit population
    p_th = 1.0 / (1.0 + math.exp(min(60.0, hf_kt)))

    # Analytical cQED single-shot dispersive readout fidelity (Blais et al. 2021)
    n_crit = (delta_ghz ** 2) / max(1e-6, 4.0 * g_ghz * g_ghz)
    n_ro = min(0.25 * n_crit, 12.0)
    tau_ro_us = 0.40
    eta_chain = 0.45
    ratio_2chi_k = (2.0 * abs(chi_mhz)) / max(0.05, kappa_mhz)
    snr_ro = 2.0 * math.sqrt(max(0.0, eta_chain * n_ro * kappa_rad_s * (tau_ro_us * 1e-6))) * (
        ratio_2chi_k / math.sqrt(1.0 + ratio_2chi_k * ratio_2chi_k)
    )
    err_sep = 0.5 * math.erfc(snr_ro / (2.0 * math.sqrt(2.0)))
    err_t1_ro = 0.5 * (1.0 - math.exp(-tau_ro_us / max(0.5, 2.0 * t1_us)))
    err_th_ro = p_th
    readout_err = min(0.35, max(0.001, err_sep + err_t1_ro + err_th_ro))
    readout_fid_pct = round((1.0 - readout_err) * 100.0, 2)

    layers_used = sorted({int(q[2]) for q in spec.qubits}) if spec.qubits else [0]
    auto_freqs = allocate_frequencies(n_q, spec.edges or [], f01_ghz, alpha_mhz)
    q_freqs = []
    for idx in range(n_q):
        if spec.qubit_freqs and idx < len(spec.qubit_freqs) and spec.qubit_freqs[idx]:
            q_freqs.append(round(float(spec.qubit_freqs[idx]), 3))
        else:
            q_freqs.append(auto_freqs[idx])

    collisions = []
    collision_edges = []
    abs_alpha_ghz = abs(alpha_mhz) / 1000.0
    for a, b in (spec.edges or []):
        if 0 <= a < n_q and 0 <= b < n_q:
            df = abs(q_freqs[a] - q_freqs[b])
            df_mhz = round(df * 1000.0, 1)
            if df < 0.065:
                reason = f"Frequency crowding: |f(q{a}) - f(q{b})| = {df_mhz:.0f} MHz is below the 65 MHz minimum neighbor spacing."
                collisions.append(f"q{a}-q{b} (df={df_mhz:.0f} MHz < 65 MHz)")
                collision_edges.append({
                    "a": a, "b": b, "df_mhz": df_mhz, "kind": "crowding",
                    "reason": reason, "fa_ghz": q_freqs[a], "fb_ghz": q_freqs[b],
                    "suggested_freq_b": _suggest_detune_freq(b, q_freqs, spec.edges, f01_ghz, alpha_mhz),
                })
            elif abs(df - abs_alpha_ghz) < 0.035:
                reason = f"|02> straddling collision: |f(q{a}) - f(q{b})| = {df_mhz:.0f} MHz sits within 35 MHz of |alpha| ({abs(alpha_mhz):.1f} MHz), driving leakage."
                collisions.append(f"q{a}-q{b} |02> straddling collision")
                collision_edges.append({
                    "a": a, "b": b, "df_mhz": df_mhz, "kind": "straddling",
                    "reason": reason, "fa_ghz": q_freqs[a], "fb_ghz": q_freqs[b],
                    "suggested_freq_b": _suggest_detune_freq(b, q_freqs, spec.edges, f01_ghz, alpha_mhz),
                })

    p2q_base = min(0.12, max(0.0018, (0.28 / max(10.0, t1_us)) + 0.0022 + 0.004 * len(collisions)))
    p1q_base = p2q_base / 8.0
    zz_khz = round(min(200.0, max(2.0, 12.0 + 18.0 * (g_ghz / 0.075) ** 2 + 25.0 * len(collisions))), 1)

    p_th_surface = 0.01
    qec_ratio = round(p2q_base / p_th_surface, 2)
    qv_log2 = min(n_q, max(1, int(math.floor(math.sqrt(max(1.0, 1.0 / max(1e-4, p2q_base * 1.15)))))))
    yield_pct = round(100.0 * math.exp(-0.0065 * n_q - 0.004 * n_vias - 0.12 * len(collisions)), 1)

    warnings = []
    if ej_ec < 25:
        warnings.append(f"Charge-noise sensitive: EJ/EC={ej_ec:.1f} (<25, eps0={charge_disp_mhz:.3f} MHz). Increase JJ area or shorten oxidation.")
    if ej_ec > 110:
        warnings.append(f"Weak anharmonicity: EJ/EC={ej_ec:.1f} (>110). Leakage risk on fast gates.")
    if abs(z0_ohm - 50.0) > 6.0:
        warnings.append(f"CPW impedance mismatch: Z0={z0_ohm:.1f} Ohm (target 50 +/- 6 Ohm). Adjust W/S ratio.")
    purcell_thresh = 0.20 if getattr(spec, "purcell_filter", False) else 0.45
    if delta_ghz < purcell_thresh:
        warnings.append(f"Purcell risk: |f01 - fr|={delta_ghz:.2f} GHz (<{purcell_thresh:.2f} GHz). Detune resonator length or enable Purcell filter.")
    if snr_ro < 3.5:
        warnings.append(f"Low readout SNR ({snr_ro:.2f}, F_ro={readout_fid_pct:.1f}%): increase coupling g/2pi or optimize 2|chi|/kappa.")
    if spec.temp_mk > 45:
        warnings.append(f"Elevated MXC temp ({spec.temp_mk} mK): thermal excitation P(1)={p_th*100:.2f}%.")
    if collisions:
        warnings.append(f"Frequency collisions ({len(collisions)}): " + ", ".join(collisions[:3]) + ". Click Auto-Tune.")
    if n_vias > n_q * 3:
        warnings.append(f"High VIA density ({n_vias} vias for {n_q} qubits): excess parasitic inductance ({via_l_total_ph:.0f} pH).")

    # Vectorized VNA Multiplexed |S21(f)| Spectroscopy for BOTH |0> and |1> states
    chi_ghz = chi_mhz / 1000.0
    res_freqs = [round(f_res_ghz + (i - (n_q - 1) / 2.0) * 0.042, 4) for i in range(n_q)]
    rf0 = np.asarray(res_freqs, dtype=float) + chi_ghz
    rf1 = np.asarray(res_freqs, dtype=float) - chi_ghz
    f_lo = float(min(rf0[0], rf1[0])) - 0.075
    f_hi = float(max(rf0[-1], rf1[-1])) + 0.075
    coarse = np.linspace(f_lo, f_hi, 220)
    fine_offsets = np.linspace(-0.004, 0.004, 15)
    f_grid = np.unique(np.concatenate([
        coarse,
        (rf0[:, None] + fine_offsets[None, :]).ravel(),
        (rf1[:, None] + fine_offsets[None, :]).ravel(),
    ]))
    det0 = 2.0 * q_tot * (f_grid[:, None] - rf0[None, :]) / rf0[None, :]
    det1 = 2.0 * q_tot * (f_grid[:, None] - rf1[None, :]) / rf1[None, :]
    s_tot0 = np.prod(1.0 - (q_tot / q_ext) / (1.0 + 1j * det0), axis=1)
    s_tot1 = np.prod(1.0 - (q_tot / q_ext) / (1.0 + 1j * det1), axis=1)
    s21_db = np.round(20.0 * np.log10(np.maximum(1e-5, np.abs(s_tot0))), 2).tolist()
    s21_db_1 = np.round(20.0 * np.log10(np.maximum(1e-5, np.abs(s_tot1))), 2).tolist()

    # Zoomed single-resonator dispersive doublet around q0 (showing exact 2*chi separation vs kappa)
    f_mid0 = float(res_freqs[0])
    span_z = max(0.0035, abs(chi_ghz) * 3.8 + (kappa_mhz / 1000.0) * 3.5)
    f_zoom = np.linspace(f_mid0 - span_z, f_mid0 + span_z, 120)
    sz0 = 1.0 - (q_tot / q_ext) / (1.0 + 1j * 2.0 * q_tot * (f_zoom - (f_mid0 + chi_ghz)) / (f_mid0 + chi_ghz))
    sz1 = 1.0 - (q_tot / q_ext) / (1.0 + 1j * 2.0 * q_tot * (f_zoom - (f_mid0 - chi_ghz)) / (f_mid0 - chi_ghz))
    s21_zoom_0 = np.round(20.0 * np.log10(np.maximum(1e-5, np.abs(sz0))), 2).tolist()
    s21_zoom_1 = np.round(20.0 * np.log10(np.maximum(1e-5, np.abs(sz1))), 2).tolist()

    # Deterministic Single-Shot IQ Constellation (44 shots per state with T1 decay & thermal flips)
    iq_rng = np.random.default_rng(1337)
    sep_half = min(3.8, max(0.35, snr_ro * 0.5))
    iq0_pts = iq_rng.normal(loc=[-sep_half, 0.0], scale=1.0, size=(44, 2))
    iq1_pts = iq_rng.normal(loc=[sep_half, 0.0], scale=1.0, size=(44, 2))
    n_t1_flip = int(round(44 * min(0.45, err_t1_ro)))
    if n_t1_flip > 0:
        iq1_pts[:n_t1_flip] = iq_rng.normal(loc=[-sep_half * 0.7, 0.0], scale=1.0, size=(n_t1_flip, 2))

    # Time-Domain Traces: T1, Ramsey T2*, and Hahn Echo T2E envelope
    t_us_grid = np.linspace(0.0, min(350.0, t1_us * 3.0), 56)
    t1_trace = np.round(np.exp(-t_us_grid / max(1.0, t1_us)), 4).tolist()
    ramsey_trace = np.round(0.5 * (1.0 + np.exp(-t_us_grid / max(1.0, t2_us)) * np.cos(2.0 * math.pi * 0.08 * t_us_grid)), 4).tolist()
    echo_trace = np.round(0.5 * (1.0 + np.exp(-t_us_grid / max(1.0, t2_echo_us))), 4).tolist()

    cryo_stages = [
        {"stage": "50 K Shield", "temp": "50 K", "load_uw": round(18000 + n_q * 420, 1), "cap_uw": 40000},
        {"stage": "4 K Pulse Tube", "temp": "4.0 K", "load_uw": round(1200 + n_q * 85, 1), "cap_uw": 15000},
        {"stage": "Still Flange", "temp": "800 mK", "load_uw": round(45 + n_q * 6.5, 1), "cap_uw": 3000},
        {"stage": "Cold Plate", "temp": "100 mK", "load_uw": round(6.0 + n_q * 1.1, 1), "cap_uw": 120},
        {"stage": "MXC Stage", "temp": f"{spec.temp_mk} mK", "load_uw": round(0.8 + n_q * 0.14 + n_vias * 0.02, 2), "cap_uw": 15.0},
    ]

    return {
        "substrate": sub, "metal": met, "passivation": pas, "via_info": vt,
        "d_ox_nm": round(d_ox_nm, 2), "jc_ua_um2": round(jc_ua_um2, 2),
        "ic_na": round(ic_na, 1), "rn_kohm": round(rn_kohm, 2),
        "lj_nh": round(lj_nh, 2), "c_shunt_ff": round(c_shunt_ff, 1),
        "bcs_gap_uev": round(bcs_gap_uev, 1), "pair_break_ghz": round(pair_break_ghz, 0),
        "alpha_k_pct": round(alpha_k * 100.0, 2), "x_qp": float(f"{x_qp:.2e}"),
        "charge_disp_mhz": round(charge_disp_mhz, 4),
        "p_interfaces": {
            "ma_ppm": round(p_ma * 1e6, 1), "ms_ppm": round(p_ms * 1e6, 1), "sa_ppm": round(p_sa * 1e6, 1),
            "tls_sat": round(tls_sat, 3),
        },
        "ej_ghz": round(ej_ghz, 2), "ec_ghz": round(ec_ghz, 3), "ej_ec": round(ej_ec, 1),
        "f01_ghz": round(f01_ghz, 3), "alpha_mhz": round(alpha_mhz, 1),
        "f01_approx_ghz": round(f01_approx_ghz, 3), "alpha_approx_mhz": round(alpha_approx_mhz, 1),
        "f01_exact_ghz": round(f01_exact_ghz, 3), "alpha_exact_mhz": round(alpha_exact_mhz, 1),
        "f01_diff_mhz": f01_diff_mhz, "alpha_diff_mhz": alpha_diff_mhz,
        "z0_ohm": round(z0_ohm, 1), "f_res_ghz": round(f_res_ghz, 3),
        "chi_mhz": round(chi_mhz, 2), "kappa_mhz": round(kappa_mhz, 3),
        "q_ext": round(q_ext, 0), "q_tot": round(q_tot, 0),
        "q_int": round(q_int, 0), "t1_us": round(t1_us, 1), "t2_us": round(t2_us, 1),
        "t2_echo_us": round(t2_echo_us, 1), "t_phi_us": round(t_phi_us, 1),
        "n_th_res": float(f"{n_th_res:.2e}"),
        "t1_bulk_us": round(t1_bulk_us, 1), "t1_surf_us": round(t1_surf_us, 1),
        "t1_via_us": round(t1_via_us, 1), "t1_tls_us": round(t1_tls_us, 1),
        "t1_purcell_us": round(t1_purcell_us, 1), "t1_qp_us": round(t1_qp_us, 1),
        "p_th": round(p_th, 5), "layers_used": layers_used, "n_qubits": n_q,
        "n_vias": n_vias, "via_l_total_ph": round(via_l_total_ph, 1),
        "qubit_freqs": q_freqs, "res_freqs": res_freqs, "collisions": collisions,
        "collision_edges": collision_edges,
        "readout_metrics": {
            "fidelity_pct": readout_fid_pct, "snr": round(snr_ro, 2),
            "n_crit": round(n_crit, 1), "n_ro": round(n_ro, 1),
            "tau_ro_ns": int(tau_ro_us * 1000), "two_chi_over_kappa": round(ratio_2chi_k, 2),
            "err_sep_pct": round(err_sep * 100.0, 3), "err_t1_pct": round(err_t1_ro * 100.0, 3),
            "err_th_pct": round(err_th_ro * 100.0, 3),
            "iq0": np.round(iq0_pts, 2).tolist(), "iq1": np.round(iq1_pts, 2).tolist(),
            "sep_half": round(sep_half, 2),
        },
        "qv_log2": qv_log2, "qec_ratio": qec_ratio, "yield_pct": yield_pct,
        "estimates": {"yield_pct": True, "qv_log2": True, "zz_khz": True},
        "provenance": {
            "f01_ghz": {"kind": "computed", "method": "Exact charge-basis Hamiltonian diagonalization (N=41)"},
            "alpha_mhz": {"kind": "computed", "method": "Exact charge-basis (f12 - f01)"},
            "f01_approx_ghz": {"kind": "computed", "method": "Perturbative transmon sqrt(8*EJ*EC) - EC (Koch et al. 2007)"},
            "alpha_approx_mhz": {"kind": "computed", "method": "Perturbative transmon -EC (Koch et al. 2007)"},
            "z0_ohm": {"kind": "computed", "method": "Exact conformal-mapping CPW L_g + sheet kinetic inductance L_k"},
            "f_res_ghz": {"kind": "computed", "method": "Quarter-wave CPW resonator frequency with exact kinetic inductance"},
            "chi_mhz": {"kind": "computed", "method": "Dispersive shift using exact |alpha| and signed detuning"},
            "kappa_mhz": {"kind": "computed", "method": "Self-consistent loaded resonator linewidth fr / QL"},
            "bcs_gap_uev": {"kind": "computed", "method": "Weak-coupling BCS 1.764*kB*Tc from published Tc"},
            "t1_us": {"kind": "computed", "method": "Bulk + MA/MS/SA TLS (with tanh saturation) + Purcell + BCS quasiparticle budget"},
            "t2_us": {"kind": "computed", "method": "Clerk-Utami thermal photon shot noise + charge dispersion + 1/f TLS dephasing"},
            "readout_fidelity": {"kind": "computed", "method": "Analytical cQED IQ SNR + T1 mid-readout decay + thermal population"},
            "yield_pct": {"kind": "estimate", "method": "Heuristic collision and wafer-size yield model"},
            "qv_log2": {"kind": "estimate", "method": "Heuristic effective-depth estimate"},
            "zz_khz": {"kind": "estimate", "method": "Effective coupling ZZ crosstalk estimate"},
        },
        "warnings": warnings,
        "vna": {
            "f_ghz": np.round(f_grid, 4).tolist(), "s21_db": s21_db, "s21_db_1": s21_db_1,
            "f_zoom_ghz": np.round(f_zoom, 5).tolist(), "s21_zoom_0": s21_zoom_0, "s21_zoom_1": s21_zoom_1,
        },
        "traces": {"t_us": np.round(t_us_grid, 1).tolist(), "t1": t1_trace, "ramsey": ramsey_trace, "echo": echo_trace},
        "cryo_stages": cryo_stages,
        "sim_params": {
            "t1": round(t1_us, 1), "t2": round(t2_us, 1),
            "p1q": round(p1q_base, 5), "p2q": round(p2q_base, 4),
            "readout": round(readout_err, 4), "zz_khz": zz_khz,
        },
    }


# ============================================================================
# 1B. ATOMIC CRYSTAL ENGINE (LATTICES, DEFECTS, SLABS, INTERFACES, XRD, I/O)
# ============================================================================
ELEMENTS_DATA = {
    "H":  {"Z": 1,  "mass": 1.008,   "r_cov": 0.31, "color": "#e2e8f0", "cm": (0.489918, 20.6593, 0.262003, 7.74039, 0.196767, 49.5519, 0.049879, 2.20159, 0.001305)},
    "B":  {"Z": 5,  "mass": 10.81,   "r_cov": 0.84, "color": "#f59e0b", "cm": (2.0545, 23.2185, 1.3326, 1.0210, 1.0979, 60.3498, 0.7068, 0.1403, -0.1932)},
    "C":  {"Z": 6,  "mass": 12.011,  "r_cov": 0.76, "color": "#475569", "cm": (2.3100, 20.8439, 1.0200, 10.2075, 1.5886, 0.5687, 0.8650, 51.6512, 0.2156)},
    "N":  {"Z": 7,  "mass": 14.007,  "r_cov": 0.71, "color": "#2563eb", "cm": (12.2126, 0.0057, 3.1322, 9.8933, 2.0125, 28.9975, 1.1663, 0.5826, -11.529)},
    "O":  {"Z": 8,  "mass": 15.999,  "r_cov": 0.66, "color": "#dc2626", "cm": (3.0485, 13.2771, 2.2868, 5.7011, 1.5463, 0.3239, 0.8670, 32.9089, 0.2508)},
    "F":  {"Z": 9,  "mass": 18.998,  "r_cov": 0.57, "color": "#84cc16", "cm": (3.5392, 10.2825, 2.6412, 4.2944, 1.5170, 0.2615, 1.0243, 26.1476, 0.2776)},
    "Mg": {"Z": 12, "mass": 24.305,  "r_cov": 1.41, "color": "#16a34a", "cm": (5.4204, 2.8275, 2.1735, 79.2611, 1.2269, 0.3808, 2.3073, 7.1937, 0.8584)},
    "Al": {"Z": 13, "mass": 26.982,  "r_cov": 1.21, "color": "#94a3b8", "cm": (6.4202, 3.0387, 1.9002, 0.7426, 1.5936, 31.5472, 1.9646, 85.0886, 1.1151)},
    "Si": {"Z": 14, "mass": 28.085,  "r_cov": 1.11, "color": "#d97706", "cm": (6.2915, 2.4386, 3.0353, 32.3337, 1.9891, 0.6785, 1.5410, 81.6937, 1.1407)},
    "P":  {"Z": 15, "mass": 30.974,  "r_cov": 1.07, "color": "#ea580c", "cm": (6.4345, 1.9067, 4.1791, 27.1570, 1.7800, 0.5260, 1.4908, 68.1645, 1.1149)},
    "Ti": {"Z": 22, "mass": 47.867,  "r_cov": 1.60, "color": "#64748b", "cm": (9.7595, 7.8508, 7.3558, 0.5000, 1.6991, 35.6338, 1.9021, 116.105, 1.2807)},
    "Cr": {"Z": 24, "mass": 51.996,  "r_cov": 1.39, "color": "#6366f1", "cm": (10.6406, 6.1038, 7.3537, 0.3920, 3.3240, 20.2626, 1.4922, 98.7399, 1.1832)},
    "Cu": {"Z": 29, "mass": 63.546,  "r_cov": 1.32, "color": "#b45309", "cm": (13.3380, 3.5828, 7.1676, 0.2470, 5.6158, 11.3966, 1.6735, 64.8126, 1.1910)},
    "Ge": {"Z": 32, "mass": 72.630,  "r_cov": 1.20, "color": "#0d9488", "cm": (16.0816, 2.8509, 6.3747, 0.2516, 3.7068, 11.4468, 3.6830, 54.7625, 2.1313)},
    "Nb": {"Z": 41, "mass": 92.906,  "r_cov": 1.64, "color": "#3b82f6", "cm": (17.6142, 1.1886, 12.0144, 11.7660, 4.0418, 0.2048, 3.5335, 69.7957, 3.7559)},
    "Mo": {"Z": 42, "mass": 95.95,   "r_cov": 1.54, "color": "#0284c7", "cm": (3.7025, 0.2772, 17.2356, 1.0958, 12.8876, 11.0040, 3.7429, 61.6584, 4.3875)},
    "In": {"Z": 49, "mass": 114.818, "r_cov": 1.42, "color": "#a855f7", "cm": (19.1624, 0.5476, 18.5596, 6.3776, 4.2948, 25.8499, 2.0396, 92.8029, 4.9391)},
    "Ta": {"Z": 73, "mass": 180.948, "r_cov": 1.70, "color": "#0ea5e9", "cm": (29.2024, 4.3402, 15.2293, 0.3814, 14.5135, 27.7660, 4.7649, 128.771, 9.2854)},
    "W":  {"Z": 74, "mass": 183.84,  "r_cov": 1.62, "color": "#0369a1", "cm": (29.0818, 1.7203, 15.4300, 9.2259, 14.4327, 0.3217, 5.1198, 57.0560, 9.8875)},
    "Re": {"Z": 75, "mass": 186.207, "r_cov": 1.51, "color": "#ec4899", "cm": (28.7621, 1.7244, 15.7189, 8.9265, 14.5564, 0.3095, 5.4417, 54.2368, 10.472)},
    "Au": {"Z": 79, "mass": 196.967, "r_cov": 1.36, "color": "#eab308", "cm": (16.8819, 0.4611, 18.5913, 8.6216, 25.5582, 1.4826, 5.8600, 36.3956, 12.0658)},
}


def _gen_corundum_basis():
    """Generate 30-atom hexagonal conventional cell of alpha-Al2O3 (R-3c, #167)."""
    z_al = 0.35216
    x_o = 0.30624
    shifts = [(0.0, 0.0, 0.0), (2.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0), (1.0 / 3.0, 2.0 / 3.0, 2.0 / 3.0)]
    al_base = [(0.0, 0.0, z_al), (0.0, 0.0, -z_al), (0.0, 0.0, 0.5 + z_al), (0.0, 0.0, 0.5 - z_al)]
    o_base = [
        (x_o, 0.0, 0.25), (0.0, x_o, 0.25), (-x_o, -x_o, 0.25),
        (-x_o, 0.0, 0.75), (0.0, -x_o, 0.75), (x_o, x_o, 0.75),
    ]
    basis = []
    for sx, sy, sz in shifts:
        for x, y, z in al_base:
            basis.append(("Al", (x + sx) % 1.0, (y + sy) % 1.0, (z + sz) % 1.0))
        for x, y, z in o_base:
            basis.append(("O", (x + sx) % 1.0, (y + sy) % 1.0, (z + sz) % 1.0))
    return basis


def _gen_quartz_basis():
    """Generate 9-atom alpha-quartz SiO2 cell (P3_221, #154)."""
    u = 0.4697
    x, y, z = 0.4135, 0.2669, 0.1191
    si = [(u, 0.0, 0.0), (0.0, u, 2.0 / 3.0), (-u, -u, 1.0 / 3.0)]
    ox = [
        (x, y, z), (-y, x - y, z + 2.0 / 3.0), (y - x, -x, z + 1.0 / 3.0),
        (y, x, -z), (x - y, -y, -z + 1.0 / 3.0), (-x, y - x, -z + 2.0 / 3.0),
    ]
    return [("Si", a % 1.0, b % 1.0, c % 1.0) for a, b, c in si] + [
        ("O", a % 1.0, b % 1.0, c % 1.0) for a, b, c in ox
    ]


_DIAMOND_FRAC = [
    (0.0, 0.0, 0.0), (0.5, 0.5, 0.0), (0.5, 0.0, 0.5), (0.0, 0.5, 0.5),
    (0.25, 0.25, 0.25), (0.75, 0.75, 0.25), (0.75, 0.25, 0.75), (0.25, 0.75, 0.75),
]
_BCC_FRAC = [(0.0, 0.0, 0.0), (0.5, 0.5, 0.5)]
_FCC_FRAC = [(0.0, 0.0, 0.0), (0.5, 0.5, 0.0), (0.5, 0.0, 0.5), (0.0, 0.5, 0.5)]
_OCT_FRAC = [(0.5, 0.0, 0.0), (0.0, 0.5, 0.0), (0.0, 0.0, 0.5), (0.5, 0.5, 0.5)]

CRYSTAL_DB = {
    "ta_alpha": {
        "name": "Alpha-Tantalum (bcc Ta)", "category": "metal", "space_group": "Im-3m (#229)",
        "cell": {"a": 3.3058, "b": 3.3058, "c": 3.3058, "alpha": 90.0, "beta": 90.0, "gamma": 90.0},
        "basis": [("Ta", *p) for p in _BCC_FRAC],
        "source": "Wyckoff, Crystal Structures Vol. 1 (1963); NBS Circular 539 Vol. 1",
        "provenance": "published",
        "notes": "Body-centered cubic alpha-phase Ta (superconducting phase; beta-Ta is tetragonal).",
    },
    "nb": {
        "name": "Niobium (bcc Nb)", "category": "metal", "space_group": "Im-3m (#229)",
        "cell": {"a": 3.3004, "b": 3.3004, "c": 3.3004, "alpha": 90.0, "beta": 90.0, "gamma": 90.0},
        "basis": [("Nb", *p) for p in _BCC_FRAC],
        "source": "Kittel, Intro. to Solid State Physics 8th ed.; Straumanis & Zyszczynski (1970)",
        "provenance": "published",
        "notes": "Body-centered cubic Nb.",
    },
    "al": {
        "name": "Aluminum (fcc Al)", "category": "metal", "space_group": "Fm-3m (#225)",
        "cell": {"a": 4.0495, "b": 4.0495, "c": 4.0495, "alpha": 90.0, "beta": 90.0, "gamma": 90.0},
        "basis": [("Al", *p) for p in _FCC_FRAC],
        "source": "Wyckoff, Crystal Structures Vol. 1 (1963); NBS Circular 539 Vol. 1",
        "provenance": "published",
        "notes": "Face-centered cubic Al used for Josephson junction electrodes.",
    },
    "tin": {
        "name": "Titanium Nitride (rocksalt TiN)", "category": "metal", "space_group": "Fm-3m (#225)",
        "cell": {"a": 4.2417, "b": 4.2417, "c": 4.2417, "alpha": 90.0, "beta": 90.0, "gamma": 90.0},
        "basis": [("Ti", *p) for p in _FCC_FRAC] + [("N", *p) for p in _OCT_FRAC],
        "source": "ICDD PDF 00-038-1420; Christensen, Acta Chem. Scand. A29 (1975)",
        "provenance": "published",
        "notes": "B1 rocksalt stoichiometric TiN.",
    },
    "nbtin": {
        "name": "NbTiN (ordered rocksalt proxy)", "category": "metal", "space_group": "Fm-3m (#225)",
        "cell": {"a": 4.320, "b": 4.320, "c": 4.320, "alpha": 90.0, "beta": 90.0, "gamma": 90.0},
        "basis": [
            ("Nb", 0.0, 0.0, 0.0), ("Nb", 0.5, 0.5, 0.0),
            ("Ti", 0.5, 0.0, 0.5), ("Ti", 0.0, 0.5, 0.5),
        ] + [("N", *p) for p in _OCT_FRAC],
        "source": "Vegard interpolation of NbN (4.392 A) and TiN (4.242 A); Makise et al. (2011)",
        "provenance": "estimate",
        "notes": "Ordered 50:50 Nb:Ti B1 rocksalt proxy for disordered NbTiN solid solution.",
    },
    "nbn": {
        "name": "Niobium Nitride (rocksalt delta-NbN)", "category": "metal", "space_group": "Fm-3m (#225)",
        "cell": {"a": 4.392, "b": 4.392, "c": 4.392, "alpha": 90.0, "beta": 90.0, "gamma": 90.0},
        "basis": [("Nb", *p) for p in _FCC_FRAC] + [("N", *p) for p in _OCT_FRAC],
        "source": "ICDD PDF 00-038-1155; Heger et al. (1979)",
        "provenance": "published",
        "notes": "Cubic delta-NbN B1 rocksalt phase.",
    },
    "gral": {
        "name": "Granular Aluminum (fcc Al grain core)", "category": "metal", "space_group": "Fm-3m (#225)",
        "cell": {"a": 4.0495, "b": 4.0495, "c": 4.0495, "alpha": 90.0, "beta": 90.0, "gamma": 90.0},
        "basis": [("Al", *p) for p in _FCC_FRAC],
        "source": "Wyckoff (1963) for fcc Al grain core; Deutscher et al. (1973)",
        "provenance": "published",
        "notes": "Crystalline fcc Al grain core; real grAl embeds ~3-4 nm grains in amorphous AlOx.",
    },
    "more": {
        "name": "Molybdenum Rhenium (bcc MoRe proxy)", "category": "metal", "space_group": "Im-3m (#229)",
        "cell": {"a": 3.130, "b": 3.130, "c": 3.130, "alpha": 90.0, "beta": 90.0, "gamma": 90.0},
        "basis": [("Mo", 0.0, 0.0, 0.0), ("Re", 0.5, 0.5, 0.5)],
        "source": "Dickinson & Richardson (1959); Pearson's Handbook of Crystallographic Data",
        "provenance": "estimate",
        "notes": "Ordered bcc proxy for Mo60Re40 alloy; sputtered thin films may be amorphous.",
    },
    "si_hr": {
        "name": "Silicon (diamond cubic Si)", "category": "substrate", "space_group": "Fd-3m (#227)",
        "cell": {"a": 5.43102, "b": 5.43102, "c": 5.43102, "alpha": 90.0, "beta": 90.0, "gamma": 90.0},
        "basis": [("Si", *p) for p in _DIAMOND_FRAC],
        "source": "CODATA 2018 / NIST SRM 640f (a = 5.431020511 A at 22.5 C)",
        "provenance": "published",
        "notes": "High-resistivity single-crystal diamond cubic silicon.",
    },
    "si_fz": {
        "name": "Float-Zone Silicon (diamond cubic Si)", "category": "substrate", "space_group": "Fd-3m (#227)",
        "cell": {"a": 5.43102, "b": 5.43102, "c": 5.43102, "alpha": 90.0, "beta": 90.0, "gamma": 90.0},
        "basis": [("Si", *p) for p in _DIAMOND_FRAC],
        "source": "CODATA 2018 / NIST SRM 640f (a = 5.431020511 A at 22.5 C)",
        "provenance": "published",
        "notes": "Ultra-pure float-zone diamond cubic silicon (low interstitial O).",
    },
    "sapphire": {
        "name": "C-Plane Sapphire (alpha-Al2O3)", "category": "substrate", "space_group": "R-3c (#167)",
        "cell": {"a": 4.7589, "b": 4.7589, "c": 12.991, "alpha": 90.0, "beta": 90.0, "gamma": 120.0},
        "basis": _gen_corundum_basis(),
        "source": "Lewis, Schwarzenbach & Flack, Acta Cryst. A38 (1982) 733; NIST SRM 676a",
        "provenance": "published",
        "notes": "Hexagonal conventional cell of corundum alpha-Al2O3 (30 atoms/cell).",
    },
    "diamond": {
        "name": "Single-Crystal Diamond (C)", "category": "substrate", "space_group": "Fd-3m (#227)",
        "cell": {"a": 3.5670, "b": 3.5670, "c": 3.5670, "alpha": 90.0, "beta": 90.0, "gamma": 90.0},
        "basis": [("C", *p) for p in _DIAMOND_FRAC],
        "source": "Wyckoff, Crystal Structures Vol. 1 (1963); Hom et al. (1975)",
        "provenance": "published",
        "notes": "Diamond cubic carbon.",
    },
    "sic": {
        "name": "4H Silicon Carbide (4H-SiC)", "category": "substrate", "space_group": "P6_3mc (#186)",
        "cell": {"a": 3.0730, "b": 3.0730, "c": 10.053, "alpha": 90.0, "beta": 90.0, "gamma": 120.0},
        "basis": [
            ("Si", 0.0, 0.0, 0.0), ("Si", 1.0 / 3.0, 2.0 / 3.0, 0.25),
            ("Si", 0.0, 0.0, 0.5), ("Si", 2.0 / 3.0, 1.0 / 3.0, 0.75),
            ("C",  0.0, 0.0, 0.1875), ("C",  1.0 / 3.0, 2.0 / 3.0, 0.4375),
            ("C",  0.0, 0.0, 0.6875), ("C",  2.0 / 3.0, 1.0 / 3.0, 0.9375),
        ],
        "source": "Bauer et al. (1998); ICDD PDF 00-029-1127",
        "provenance": "published",
        "notes": "4H polytype hexagonal SiC (ABCB bilayer stacking).",
    },
    "mgo": {
        "name": "Magnesium Oxide (rocksalt MgO)", "category": "substrate", "space_group": "Fm-3m (#225)",
        "cell": {"a": 4.2112, "b": 4.2112, "c": 4.2112, "alpha": 90.0, "beta": 90.0, "gamma": 90.0},
        "basis": [("Mg", *p) for p in _FCC_FRAC] + [("O", *p) for p in _OCT_FRAC],
        "source": "Wyckoff, Crystal Structures Vol. 1 (1963); ICDD PDF 00-045-0946",
        "provenance": "published",
        "notes": "B1 rocksalt periclase MgO.",
    },
    "quartz": {
        "name": "Alpha-Quartz Reference (SiO2)", "category": "substrate", "space_group": "P3_221 (#154)",
        "cell": {"a": 4.9134, "b": 4.9134, "c": 5.4052, "alpha": 90.0, "beta": 90.0, "gamma": 120.0},
        "basis": _gen_quartz_basis(),
        "source": "Levien, Prewitt & Weidner, Am. Mineral. 65 (1980) 920",
        "provenance": "published",
        "notes": "Crystalline alpha-quartz reference; fused quartz substrates are amorphous SiO2.",
    },
    "soi": {
        "name": "SOI Active Silicon Layer (Si)", "category": "substrate", "space_group": "Fd-3m (#227)",
        "cell": {"a": 5.43102, "b": 5.43102, "c": 5.43102, "alpha": 90.0, "beta": 90.0, "gamma": 90.0},
        "basis": [("Si", *p) for p in _DIAMOND_FRAC],
        "source": "CODATA 2018 / NIST SRM 640f (device Si layer)",
        "provenance": "published",
        "notes": "Single-crystal Si device layer; buried amorphous SiO2 box layer is not periodic.",
    },
}


def cell_params_to_vectors(a, b, c, alpha=90.0, beta=90.0, gamma=90.0):
    al = math.radians(alpha)
    be = math.radians(beta)
    ga = math.radians(gamma)
    va = [float(a), 0.0, 0.0]
    vb = [float(b * math.cos(ga)), float(b * math.sin(ga)), 0.0]
    cx = c * math.cos(be)
    sin_ga = max(1e-9, math.sin(ga))
    cy = c * (math.cos(al) - math.cos(be) * math.cos(ga)) / sin_ga
    cz = math.sqrt(max(1e-12, c * c - cx * cx - cy * cy))
    vc = [float(cx), float(cy), float(cz)]
    return [va, vb, vc]


def vectors_to_cell_params(vecs):
    a_v, b_v, c_v = [np.array(v, float) for v in vecs]
    a = float(np.linalg.norm(a_v))
    b = float(np.linalg.norm(b_v))
    c = float(np.linalg.norm(c_v))

    def _ang(u, v, nu, nv):
        if nu < 1e-9 or nv < 1e-9:
            return 90.0
        cos_t = max(-1.0, min(1.0, float(np.dot(u, v) / (nu * nv))))
        return round(math.degrees(math.acos(cos_t)), 3)

    return {
        "a": round(a, 5), "b": round(b, 5), "c": round(c, 5),
        "alpha": _ang(b_v, c_v, b, c), "beta": _ang(a_v, c_v, a, c), "gamma": _ang(a_v, b_v, a, b),
    }


def _sync_atom_coords(structure):
    mat = np.array(structure["lattice_vectors"], float)
    inv_mat = np.linalg.inv(mat)
    atoms = []
    for idx, at in enumerate(structure["atoms"]):
        pos = np.array([float(at["x"]), float(at["y"]), float(at["z"])], float)
        frac = pos @ inv_mat
        el = str(at["el"]).strip()
        atoms.append({
            "id": idx, "el": el,
            "x": round(float(pos[0]), 6), "y": round(float(pos[1]), 6), "z": round(float(pos[2]), 6),
            "fx": round(float(frac[0]), 6), "fy": round(float(frac[1]), 6), "fz": round(float(frac[2]), 6),
            "tag": str(at.get("tag", "bulk")),
        })
    structure["atoms"] = atoms
    structure["cell"] = vectors_to_cell_params(structure["lattice_vectors"])
    return structure


def build_crystal(material_id="si_hr", nx=1, ny=1, nz=1):
    if material_id not in CRYSTAL_DB:
        raise ValueError(f"Unknown crystal material: {material_id}")
    nx = max(1, min(4, int(nx)))
    ny = max(1, min(4, int(ny)))
    nz = max(1, min(4, int(nz)))
    entry = CRYSTAL_DB[material_id]
    c = entry["cell"]
    unit_vecs = np.array(cell_params_to_vectors(c["a"], c["b"], c["c"], c["alpha"], c["beta"], c["gamma"]), float)
    super_vecs = np.array([unit_vecs[0] * nx, unit_vecs[1] * ny, unit_vecs[2] * nz], float)
    atoms = []
    aid = 0
    for ix in range(nx):
        for iy in range(ny):
            for iz in range(nz):
                for el, fx, fy, fz in entry["basis"]:
                    sx = (fx + ix) / nx
                    sy = (fy + iy) / ny
                    sz = (fz + iz) / nz
                    cart = sx * super_vecs[0] + sy * super_vecs[1] + sz * super_vecs[2]
                    atoms.append({
                        "id": aid, "el": el,
                        "x": round(float(cart[0]), 6), "y": round(float(cart[1]), 6), "z": round(float(cart[2]), 6),
                        "fx": round(float(sx), 6), "fy": round(float(sy), 6), "fz": round(float(sz), 6),
                        "tag": "bulk",
                    })
                    aid += 1
    return {
        "name": entry["name"], "material_id": material_id, "space_group": entry["space_group"],
        "source": entry["source"], "provenance": entry["provenance"], "notes": entry["notes"],
        "supercell": [nx, ny, nz], "cell": vectors_to_cell_params(super_vecs),
        "lattice_vectors": [[round(float(v), 6) for v in row] for row in super_vecs],
        "pbc": [True, True, True], "atoms": atoms, "interface_info": None,
        "science_note": "Geometric and kinematic X-ray diffraction model only. Atomic edits do not predict T1 or Tc changes without a cited microscopic model (no DFT).",
    }


def edit_atoms(structure, op, atom_id=None, el="O", x=None, y=None, z=None, dx=0.0, dy=0.0, dz=0.0, height_a=2.0):
    st = {
        **structure,
        "lattice_vectors": [list(v) for v in structure["lattice_vectors"]],
        "pbc": list(structure.get("pbc", [True, True, True])),
        "atoms": [dict(a) for a in structure["atoms"]],
    }
    op_l = str(op).lower().strip()
    mat = np.array(st["lattice_vectors"], float)
    atoms = st["atoms"]

    if op_l in ("remove", "vacancy"):
        if atom_id is None or not (0 <= int(atom_id) < len(atoms)):
            raise ValueError(f"Invalid atom_id for {op_l}: {atom_id}")
        atoms.pop(int(atom_id))
    elif op_l == "substitute":
        if atom_id is None or not (0 <= int(atom_id) < len(atoms)):
            raise ValueError(f"Invalid atom_id for substitute: {atom_id}")
        atoms[int(atom_id)]["el"] = str(el).strip()
        atoms[int(atom_id)]["tag"] = "substitutional"
    elif op_l == "move":
        if atom_id is None or not (0 <= int(atom_id) < len(atoms)):
            raise ValueError(f"Invalid atom_id for move: {atom_id}")
        at = atoms[int(atom_id)]
        if x is not None and y is not None and z is not None:
            at["x"], at["y"], at["z"] = float(x), float(y), float(z)
        else:
            at["x"] = float(at["x"]) + float(dx)
            at["y"] = float(at["y"]) + float(dy)
            at["z"] = float(at["z"]) + float(dz)
        at["tag"] = "moved"
    elif op_l == "add":
        if x is None or y is None or z is None:
            center = 0.5 * (mat[0] + mat[1] + mat[2])
            px, py, pz = float(center[0]), float(center[1]), float(center[2])
        else:
            px, py, pz = float(x), float(y), float(z)
        atoms.append({"id": len(atoms), "el": str(el).strip(), "x": px, "y": py, "z": pz, "tag": "added"})
    elif op_l == "interstitial":
        if x is not None and y is not None and z is not None:
            px, py, pz = float(x), float(y), float(z)
        else:
            coords = np.array([[a["x"], a["y"], a["z"]] for a in atoms], float) if atoms else np.zeros((0, 3))
            pbc = st["pbc"]
            shifts = [
                ix * mat[0] + iy * mat[1] + iz * mat[2]
                for ix in ([-1, 0, 1] if pbc[0] else [0])
                for iy in ([-1, 0, 1] if pbc[1] else [0])
                for iz in ([-1, 0, 1] if pbc[2] else [0])
            ]
            best_d, best_pt = -1.0, 0.5 * (mat[0] + mat[1] + mat[2])
            grid = np.linspace(0.08, 0.92, 7)
            for fx in grid:
                for fy in grid:
                    for fz in grid:
                        pt = fx * mat[0] + fy * mat[1] + fz * mat[2]
                        if len(coords) == 0:
                            best_pt = pt
                            break
                        min_d = 1e9
                        for sh in shifts:
                            d = float(np.min(np.linalg.norm(coords + sh - pt, axis=1)))
                            if d < min_d:
                                min_d = d
                        if min_d > best_d:
                            best_d = min_d
                            best_pt = pt
            px, py, pz = float(best_pt[0]), float(best_pt[1]), float(best_pt[2])
        atoms.append({"id": len(atoms), "el": str(el).strip(), "x": px, "y": py, "z": pz, "tag": "interstitial"})
    elif op_l == "adatom":
        if not atoms:
            px, py, pz = float(0.5 * mat[0][0]), float(0.5 * mat[1][1]), float(height_a)
        else:
            top = max(atoms, key=lambda a: a["z"])
            px = float(x) if x is not None else float(top["x"])
            py = float(y) if y is not None else float(top["y"])
            pz = float(z) if z is not None else float(top["z"]) + float(height_a)
            if pz > float(np.linalg.norm(mat[2])) - 1.0:
                c_norm = np.linalg.norm(mat[2])
                if c_norm > 1e-6:
                    mat[2] = mat[2] * ((pz + 3.0) / c_norm)
                    st["lattice_vectors"] = [[round(float(v), 6) for v in row] for row in mat]
        atoms.append({"id": len(atoms), "el": str(el).strip(), "x": px, "y": py, "z": pz, "tag": "adatom"})
    else:
        raise ValueError(f"Unsupported edit operation: {op}")

    return _sync_atom_coords(st)


def cut_surface_slab(material_id="si_hr", h=1, k=0, l=0, layers=4, vacuum_a=10.0, repeat_xy=2):
    if material_id not in CRYSTAL_DB:
        raise ValueError(f"Unknown crystal material: {material_id}")
    h, k, l = int(h), int(k), int(l)
    if h == 0 and k == 0 and l == 0:
        raise ValueError("Miller index (h, k, l) cannot be (0, 0, 0)")
    g = math.gcd(math.gcd(abs(h), abs(k)), abs(l))
    h, k, l = h // g, k // g, l // g
    layers = max(1, min(8, int(layers)))
    repeat_xy = max(1, min(3, int(repeat_xy)))
    vacuum_a = max(0.0, min(30.0, float(vacuum_a)))

    entry = CRYSTAL_DB[material_id]
    c = entry["cell"]
    A = np.array(cell_params_to_vectors(c["a"], c["b"], c["c"], c["alpha"], c["beta"], c["gamma"]), float)
    B = np.linalg.inv(A).T
    n_vec = h * B[0] + k * B[1] + l * B[2]
    d_hkl = 1.0 / float(np.linalg.norm(n_vec))
    n_hat = n_vec * d_hkl

    in_plane = []
    for u in range(-3, 4):
        for v in range(-3, 4):
            for w in range(-3, 4):
                if (u, v, w) != (0, 0, 0) and (h * u + k * v + l * w == 0):
                    vec = u * A[0] + v * A[1] + w * A[2]
                    in_plane.append((float(np.linalg.norm(vec)), vec))
    in_plane.sort(key=lambda item: item[0])
    v1 = in_plane[0][1]
    v2 = None
    for _, cand in in_plane[1:]:
        cross = np.cross(v1, cand)
        if np.linalg.norm(cross) > 1e-4 * np.linalg.norm(v1) * np.linalg.norm(cand):
            v2 = cand if float(np.dot(cross, n_hat)) > 0 else -cand
            break
    if v2 is None:
        raise ValueError(f"Could not construct in-plane basis for ({h}{k}{l})")

    e1 = v1 / np.linalg.norm(v1)
    e3 = n_hat
    e2 = np.cross(e3, e1)
    R = np.vstack([e1, e2, e3])

    a1_s = (R @ v1) * repeat_xy
    a2_s = (R @ v2) * repeat_xy
    a1_s[2] = 0.0
    a2_s[2] = 0.0
    slab_thickness = layers * d_hkl
    c_len = slab_thickness + vacuum_a
    a3_s = np.array([0.0, 0.0, c_len], float)
    slab_mat = np.vstack([a1_s, a2_s, a3_s])
    inv_slab_xy = np.linalg.inv(np.vstack([a1_s[:2], a2_s[:2]]))

    atoms = []
    seen = []
    for ix in range(-3, 4):
        for iy in range(-3, 4):
            for iz in range(-3, 4):
                for el, fx, fy, fz in entry["basis"]:
                    cart = (fx + ix) * A[0] + (fy + iy) * A[1] + (fz + iz) * A[2]
                    r_cart = R @ cart
                    if -1e-4 <= r_cart[2] <= slab_thickness - 1e-4:
                        uv = r_cart[:2] @ inv_slab_xy
                        u_w = uv[0] % 1.0
                        v_w = uv[1] % 1.0
                        wrapped_xy = u_w * a1_s[:2] + v_w * a2_s[:2]
                        pt = np.array([wrapped_xy[0], wrapped_xy[1], r_cart[2] + 0.5 * vacuum_a], float)
                        dup = False
                        for s_pt in seen:
                            if np.linalg.norm(pt - s_pt) < 0.25:
                                dup = True
                                break
                        if not dup:
                            seen.append(pt)
                            atoms.append({
                                "id": len(atoms), "el": el,
                                "x": float(pt[0]), "y": float(pt[1]), "z": float(pt[2]),
                                "tag": "surface" if r_cart[2] > slab_thickness - 1.2 * d_hkl else "bulk",
                            })

    area_a2 = float(abs(a1_s[0] * a2_s[1] - a1_s[1] * a2_s[0]))
    st = {
        "name": f"{entry['name']} ({h}{k}{l}) slab", "material_id": material_id, "space_group": "P 1 (slab)",
        "source": entry["source"], "provenance": "computed",
        "notes": f"Miller ({h}{k}{l}) surface slab, {layers} layers, d_hkl={d_hkl:.4f} A, vacuum={vacuum_a:.1f} A.",
        "miller": [h, k, l], "d_hkl_a": round(d_hkl, 4), "surface_area_a2": round(area_a2, 3),
        "cell": vectors_to_cell_params(slab_mat),
        "lattice_vectors": [[round(float(v), 6) for v in row] for row in slab_mat],
        "pbc": [True, True, False], "atoms": atoms, "interface_info": None,
        "science_note": "Geometric surface cut only. Surface reconstruction, relaxation, and TLS loss are not computed (no DFT).",
    }
    return _sync_atom_coords(st)


def build_interface(metal_id="ta_alpha", sub_id="sapphire", hkl_m=(1, 1, 0), hkl_s=(0, 0, 1), metal_layers=3, sub_layers=3, gap_a=2.3, vacuum_a=10.0):
    slab_m = cut_surface_slab(metal_id, hkl_m[0], hkl_m[1], hkl_m[2], layers=metal_layers, vacuum_a=0.0, repeat_xy=1)
    slab_s = cut_surface_slab(sub_id, hkl_s[0], hkl_s[1], hkl_s[2], layers=sub_layers, vacuum_a=0.0, repeat_xy=1)

    am = float(np.linalg.norm(slab_m["lattice_vectors"][0]))
    bm = float(np.linalg.norm(slab_m["lattice_vectors"][1]))
    as_ = float(np.linalg.norm(slab_s["lattice_vectors"][0]))
    bs_ = float(np.linalg.norm(slab_s["lattice_vectors"][1]))

    best_a = min(
        ((abs(nm * am - ns * as_) / max(1e-6, ns * as_), nm, ns) for nm in range(1, 4) for ns in range(1, 4)),
        key=lambda t: (round(t[0], 4), t[1] + t[2]),
    )
    best_b = min(
        ((abs(nm * bm - ns * bs_) / max(1e-6, ns * bs_), nm, ns) for nm in range(1, 4) for ns in range(1, 4)),
        key=lambda t: (round(t[0], 4), t[1] + t[2]),
    )
    _, n_ma, n_sa = best_a
    _, n_mb, n_sb = best_b

    mismatch_a_pct = ((n_ma * am - n_sa * as_) / (n_sa * as_)) * 100.0
    mismatch_b_pct = ((n_mb * bm - n_sb * bs_) / (n_sb * bs_)) * 100.0
    strain_a_pct = ((n_sa * as_ - n_ma * am) / (n_ma * am)) * 100.0
    strain_b_pct = ((n_sb * bs_ - n_mb * bm) / (n_mb * bm)) * 100.0
    mean_abs_mismatch_pct = 0.5 * (abs(mismatch_a_pct) + abs(mismatch_b_pct))

    s_v1 = np.array(slab_s["lattice_vectors"][0], float) * n_sa
    s_v2 = np.array(slab_s["lattice_vectors"][1], float) * n_sb
    sub_atoms = []
    sub_z_max = 0.0
    for ix in range(n_sa):
        for iy in range(n_sb):
            shift = ix * np.array(slab_s["lattice_vectors"][0], float) + iy * np.array(slab_s["lattice_vectors"][1], float)
            for at in slab_s["atoms"]:
                px, py, pz = at["x"] + shift[0], at["y"] + shift[1], at["z"]
                sub_z_max = max(sub_z_max, pz)
                sub_atoms.append({"el": at["el"], "x": px, "y": py, "z": pz, "tag": "substrate"})

    m_v1_u = np.array(slab_m["lattice_vectors"][0], float)
    m_v2_u = np.array(slab_m["lattice_vectors"][1], float)
    inv_m_xy = np.linalg.inv(np.vstack([m_v1_u[:2], m_v2_u[:2]]))
    m_z_min = min((a["z"] for a in slab_m["atoms"]), default=0.0)
    met_atoms = []
    tot_z_max = sub_z_max
    for ix in range(n_ma):
        for iy in range(n_mb):
            for at in slab_m["atoms"]:
                uv = np.array([at["x"], at["y"]], float) @ inv_m_xy
                u_tot = (uv[0] + ix) / n_ma
                v_tot = (uv[1] + iy) / n_mb
                xy = u_tot * s_v1[:2] + v_tot * s_v2[:2]
                pz = sub_z_max + float(gap_a) + (at["z"] - m_z_min)
                tot_z_max = max(tot_z_max, pz)
                met_atoms.append({"el": at["el"], "x": float(xy[0]), "y": float(xy[1]), "z": float(pz), "tag": "metal"})

    c_len = tot_z_max + float(vacuum_a)
    iface_mat = np.vstack([s_v1, s_v2, np.array([0.0, 0.0, c_len], float)])
    combined = sub_atoms + met_atoms
    for i, a in enumerate(combined):
        a["id"] = i
        a["z"] += 0.5 * float(vacuum_a)

    st = {
        "name": f"{CRYSTAL_DB[metal_id]['name']} ({''.join(map(str, hkl_m))}) / {CRYSTAL_DB[sub_id]['name']} ({''.join(map(str, hkl_s))})",
        "material_id": f"{metal_id}_on_{sub_id}", "space_group": "P 1 (interface)",
        "source": f"{CRYSTAL_DB[metal_id]['source']}; {CRYSTAL_DB[sub_id]['source']}",
        "provenance": "computed",
        "notes": f"Coherent metal-on-substrate interface with {gap_a:.2f} A interfacial gap; metal strained to substrate.",
        "cell": vectors_to_cell_params(iface_mat),
        "lattice_vectors": [[round(float(v), 6) for v in row] for row in iface_mat],
        "pbc": [True, True, False], "atoms": combined,
        "interface_info": {
            "metal_id": metal_id, "sub_id": sub_id,
            "hkl_metal": list(hkl_m), "hkl_sub": list(hkl_s),
            "coincidence_a": f"{n_ma}x metal : {n_sa}x sub",
            "coincidence_b": f"{n_mb}x metal : {n_sb}x sub",
            "mismatch_a_pct": round(mismatch_a_pct, 2), "mismatch_b_pct": round(mismatch_b_pct, 2),
            "mean_abs_mismatch_pct": round(mean_abs_mismatch_pct, 2),
            "strain_a_pct": round(strain_a_pct, 2), "strain_b_pct": round(strain_b_pct, 2),
            "gap_a": round(float(gap_a), 2), "provenance": "computed",
        },
        "science_note": "Geometric coherent interface mismatch and biaxial strain only. Does not model interfacial reconstruction, oxide chemistry, or T1/Tc shifts (no DFT).",
    }
    return _sync_atom_coords(st)


def analyze_structure(structure):
    mat = np.array(structure["lattice_vectors"], float)
    vol_a3 = abs(float(np.linalg.det(mat)))
    atoms = structure["atoms"]
    n_atoms = len(atoms)
    pbc = structure.get("pbc", [True, True, True])

    total_mass_amu = sum(ELEMENTS_DATA.get(a["el"], {"mass": 28.0})["mass"] for a in atoms)
    density_g_cm3 = (total_mass_amu / max(1e-9, vol_a3)) * 1.6605390666 if n_atoms > 0 else 0.0
    comp = Counter(a["el"] for a in atoms)
    formula = "".join(f"{el}{cnt if cnt > 1 else ''}" for el, cnt in sorted(comp.items()))

    if n_atoms < 2:
        return {
            "n_atoms": n_atoms, "formula": formula, "composition": dict(comp),
            "volume_a3": round(vol_a3, 3), "density_g_cm3": round(density_g_cm3, 3),
            "nn_min_a": 0.0, "nn_mean_a": 0.0, "nn_max_a": 0.0,
            "coordination_mean": 0.0, "coordination_by_species": {},
            "bonds": [], "provenance": "computed",
        }

    coords = np.array([[a["x"], a["y"], a["z"]] for a in atoms], float)
    shifts = [
        ix * mat[0] + iy * mat[1] + iz * mat[2]
        for ix in ([-1, 0, 1] if pbc[0] else [0])
        for iy in ([-1, 0, 1] if pbc[1] else [0])
        for iz in ([-1, 0, 1] if pbc[2] else [0])
    ]

    pair_dists = [[] for _ in range(n_atoms)]
    for sh in shifts:
        is_zero = float(np.linalg.norm(sh)) < 1e-9
        diff = coords[None, :, :] + sh[None, None, :] - coords[:, None, :]
        dmat = np.linalg.norm(diff, axis=2)
        if is_zero:
            np.fill_diagonal(dmat, 1e9)
        ii, jj = np.where((dmat > 0.35) & (dmat < 4.2))
        for i, j in zip(ii.tolist(), jj.tolist()):
            pair_dists[i].append((j, float(dmat[i, j]), is_zero))

    cn_list, cn_by_sp, nn_dists, bonds_seen, bonds = [], {}, [], set(), []
    for i in range(n_atoms):
        if not pair_dists[i]:
            cn_list.append(0)
            continue
        d_min_i = min(d for _, d, _ in pair_dists[i])
        cutoff_i = min(d_min_i * 1.10, 3.6)
        shell = [(j, d, is_z) for j, d, is_z in pair_dists[i] if d <= cutoff_i]
        cn_i = len(shell)
        cn_list.append(cn_i)
        sp = atoms[i]["el"]
        cn_by_sp.setdefault(sp, []).append(cn_i)
        for j, d, is_z in shell:
            nn_dists.append(d)
            if is_z and i < j and (i, j) not in bonds_seen:
                bonds_seen.add((i, j))
                bonds.append({"a": i, "b": j, "d_a": round(d, 4)})

    cn_species_avg = {sp: round(float(np.mean(vals)), 2) for sp, vals in sorted(cn_by_sp.items())}
    return {
        "n_atoms": n_atoms, "formula": formula, "composition": dict(comp),
        "volume_a3": round(vol_a3, 3), "density_g_cm3": round(density_g_cm3, 3),
        "nn_min_a": round(float(min(nn_dists)), 4) if nn_dists else 0.0,
        "nn_mean_a": round(float(np.mean(nn_dists)), 4) if nn_dists else 0.0,
        "nn_max_a": round(float(max(nn_dists)), 4) if nn_dists else 0.0,
        "coordination_mean": round(float(np.mean(cn_list)), 2) if cn_list else 0.0,
        "coordination_by_species": cn_species_avg, "bonds": bonds[:1200], "provenance": "computed",
    }


def _atomic_form_factor_vec(el, s2_arr):
    """Vectorized Cromer-Mann X-ray atomic form factor f(s) for array of s^2 values."""
    info = ELEMENTS_DATA.get(el)
    if not info:
        return 14.0 * np.exp(-1.5 * s2_arr)
    a1, b1, a2, b2, a3, b3, a4, b4, c = info["cm"]
    return (
        a1 * np.exp(-b1 * s2_arr)
        + a2 * np.exp(-b2 * s2_arr)
        + a3 * np.exp(-b3 * s2_arr)
        + a4 * np.exp(-b4 * s2_arr)
        + c
    )


def simulate_powder_xrd(structure, wavelength_a=1.540598, two_theta_min=10.0, two_theta_max=90.0, fwhm_deg=0.45):
    """Vectorized kinematic powder XRD pattern (Cu K-alpha default) using Cromer-Mann form factors."""
    mat = np.array(structure["lattice_vectors"], float)
    atoms = structure["atoms"]
    if not atoms or abs(float(np.linalg.det(mat))) < 1e-6:
        return {"wavelength_a": wavelength_a, "radiation": "Cu K-alpha", "two_theta": [], "intensity": [], "peaks": [], "provenance": "computed"}

    B = np.linalg.inv(mat).T
    s_max = math.sin(math.radians(two_theta_max / 2.0)) / wavelength_a
    s_min = math.sin(math.radians(two_theta_min / 2.0)) / wavelength_a
    g_max = 2.0 * s_max
    g_min = 2.0 * s_min

    a_len = float(np.linalg.norm(mat[0]))
    b_len = float(np.linalg.norm(mat[1]))
    c_len = float(np.linalg.norm(mat[2]))
    h_max = min(10, max(1, int(math.ceil(g_max * a_len))))
    k_max = min(10, max(1, int(math.ceil(g_max * b_len))))
    l_max = min(10, max(1, int(math.ceil(g_max * c_len))))

    grid_hkl = np.mgrid[-h_max:h_max + 1, -k_max:k_max + 1, -l_max:l_max + 1].reshape(3, -1).T
    grid_hkl = grid_hkl[np.any(grid_hkl != 0, axis=1)]

    G_vecs = grid_hkl @ B
    g_norms = np.linalg.norm(G_vecs, axis=1)
    mask = (g_norms >= g_min) & (g_norms <= g_max)
    grid_hkl = grid_hkl[mask]
    g_norms = g_norms[mask]

    if len(grid_hkl) == 0:
        return {"wavelength_a": wavelength_a, "radiation": "Cu K-alpha", "two_theta": [], "intensity": [], "peaks": [], "provenance": "computed"}

    sin_th = 0.5 * wavelength_a * g_norms
    valid = (sin_th > 0.0) & (sin_th < 1.0)
    grid_hkl, g_norms, sin_th = grid_hkl[valid], g_norms[valid], sin_th[valid]

    th = np.arcsin(sin_th)
    two_th = np.degrees(2.0 * th)
    ang_mask = (two_th >= two_theta_min) & (two_th <= two_theta_max)
    grid_hkl, g_norms, sin_th, th, two_th = grid_hkl[ang_mask], g_norms[ang_mask], sin_th[ang_mask], th[ang_mask], two_th[ang_mask]

    s2 = (sin_th / wavelength_a) ** 2
    fracs = np.array([[a["fx"], a["fy"], a["fz"]] for a in atoms], float)
    species = [a["el"] for a in atoms]
    unique_sp = sorted(set(species))

    f_hkl = np.zeros(len(grid_hkl), dtype=np.complex128)
    for sp in unique_sp:
        sp_fracs = fracs[[s == sp for s in species]]
        ff = _atomic_form_factor_vec(sp, s2)
        f_hkl += ff * np.sum(np.exp(2j * math.pi * (grid_hkl @ sp_fracs.T)), axis=1)

    f2 = np.abs(f_hkl) ** 2
    keep = f2 >= 1e-3
    if not np.any(keep):
        return {"wavelength_a": wavelength_a, "radiation": "Cu K-alpha", "two_theta": [], "intensity": [], "peaks": [], "provenance": "computed"}

    two_th, th, sin_th, g_norms, f2, grid_hkl = two_th[keep], th[keep], sin_th[keep], g_norms[keep], f2[keep], grid_hkl[keep]
    cos_2th = np.cos(2.0 * th)
    lp = (1.0 + cos_2th * cos_2th) / np.maximum(1e-9, (sin_th * sin_th) * np.cos(th))
    intens = f2 * lp
    d_sp = 1.0 / g_norms

    order = np.argsort(two_th)
    merged = []
    for idx in order.tolist():
        tt, iv, dv = float(two_th[idx]), float(intens[idx]), float(d_sp[idx])
        hkl = (int(grid_hkl[idx, 0]), int(grid_hkl[idx, 1]), int(grid_hkl[idx, 2]))
        if merged and abs(tt - merged[-1]["two_theta"]) < 0.06:
            merged[-1]["raw_i"] += iv
            merged[-1]["mult"] += 1
            merged[-1]["hkls"].append(hkl)
        else:
            merged.append({"two_theta": tt, "raw_i": iv, "d_a": dv, "mult": 1, "hkls": [hkl]})

    max_i = max((m["raw_i"] for m in merged), default=1.0)
    peaks = []
    for m in merged:
        rel_i = 100.0 * m["raw_i"] / max(1e-12, max_i)
        if rel_i < 0.5:
            continue
        hkls_pos = [t for t in m["hkls"] if t[0] >= 0 and t[1] >= 0 and t[2] >= 0]
        rep = sorted(hkls_pos or m["hkls"], key=lambda t: (t[0] < t[1], t[1] < t[2], -t[0], -t[1], -t[2]))[0]
        peaks.append({
            "two_theta": round(m["two_theta"], 2), "intensity": round(rel_i, 2),
            "d_a": round(m["d_a"], 4), "hkl": list(rep),
            "label": f"({rep[0]}{rep[1]}{rep[2]})", "multiplicity": m["mult"],
        })

    grid = np.linspace(two_theta_min, two_theta_max, 401)
    sigma = max(0.08, fwhm_deg / 2.35482)
    profile = np.zeros_like(grid)
    for p in peaks:
        profile += p["intensity"] * np.exp(-0.5 * ((grid - p["two_theta"]) / sigma) ** 2)
    if float(np.max(profile)) > 0:
        profile = 100.0 * profile / float(np.max(profile))

    return {
        "wavelength_a": wavelength_a,
        "radiation": "Cu K-alpha (1.5406 A)" if abs(wavelength_a - 1.5406) < 0.01 else f"lambda={wavelength_a:.4f} A",
        "two_theta": np.round(grid, 2).tolist(), "intensity": np.round(profile, 2).tolist(),
        "peaks": peaks[:40], "provenance": "computed",
    }


def export_xyz(structure):
    vecs = structure["lattice_vectors"]
    flat = " ".join(f"{v:.6f}" for row in vecs for v in row)
    pbc_s = " ".join("T" if p else "F" for p in structure.get("pbc", [True, True, True]))
    lines = [
        str(len(structure["atoms"])),
        f'Lattice="{flat}" Properties=species:S:1:pos:R:3 pbc="{pbc_s}" name="{structure.get("name", "QAP Crystal")}"',
    ]
    for a in structure["atoms"]:
        lines.append(f"{a['el']:<4s} {a['x']:12.6f} {a['y']:12.6f} {a['z']:12.6f}")
    return "\n".join(lines) + "\n"


def import_xyz(text, name="Imported XYZ"):
    lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
    if len(lines) < 3:
        raise ValueError("XYZ file too short")
    n_expected = int(lines[0])
    header = lines[1]
    atoms = []
    for ln in lines[2:2 + n_expected]:
        parts = ln.split()
        if len(parts) < 4:
            continue
        atoms.append({"id": len(atoms), "el": parts[0], "x": float(parts[1]), "y": float(parts[2]), "z": float(parts[3]), "tag": "imported"})
    m_lat = re.search(r'Lattice="([^"]+)"', header)
    if m_lat:
        vals = [float(v) for v in m_lat.group(1).split()]
        vecs = [vals[0:3], vals[3:6], vals[6:9]] if len(vals) == 9 else cell_params_to_vectors(10.0, 10.0, 10.0)
    else:
        xs = [a["x"] for a in atoms] or [0.0]
        ys = [a["y"] for a in atoms] or [0.0]
        zs = [a["z"] for a in atoms] or [0.0]
        vecs = cell_params_to_vectors(max(5.0, max(xs) - min(xs) + 4.0), max(5.0, max(ys) - min(ys) + 4.0), max(5.0, max(zs) - min(zs) + 4.0))
    m_pbc = re.search(r'pbc="([^"]+)"', header)
    pbc = [t.upper() == "T" for t in m_pbc.group(1).split()[:3]] if m_pbc else [True, True, True]
    st = {
        "name": name, "material_id": "imported_xyz", "space_group": "P 1",
        "source": "User imported XYZ", "provenance": "imported", "notes": "Imported from XYZ.",
        "lattice_vectors": vecs, "pbc": pbc, "atoms": atoms, "interface_info": None,
        "science_note": "Imported atomic geometry. No DFT or T1/Tc prediction.",
    }
    return _sync_atom_coords(st)


def export_poscar(structure):
    vecs = structure["lattice_vectors"]
    species_order, by_sp = [], {}
    for a in structure["atoms"]:
        sp = a["el"]
        if sp not in by_sp:
            species_order.append(sp)
            by_sp[sp] = []
        by_sp[sp].append(a)
    lines = [structure.get("name", "QAP POSCAR"), "1.0"]
    for row in vecs:
        lines.append(f"  {row[0]:14.8f} {row[1]:14.8f} {row[2]:14.8f}")
    lines.append("  " + " ".join(species_order))
    lines.append("  " + " ".join(str(len(by_sp[sp])) for sp in species_order))
    lines.append("Cartesian")
    for sp in species_order:
        for a in by_sp[sp]:
            lines.append(f"  {a['x']:14.8f} {a['y']:14.8f} {a['z']:14.8f}")
    return "\n".join(lines) + "\n"


def import_poscar(text, name="Imported POSCAR"):
    lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
    if len(lines) < 8:
        raise ValueError("POSCAR file too short")
    title = lines[0] or name
    scale = float(lines[1])
    vecs = [[float(v) * scale for v in lines[i].split()[:3]] for i in (2, 3, 4)]
    mat = np.array(vecs, float)
    sp_tokens = lines[5].split()
    counts = [int(c) for c in lines[6].split()]
    if len(sp_tokens) != len(counts):
        raise ValueError("POSCAR species/count mismatch")
    idx = 7
    if lines[idx].lower().startswith("s"):
        idx += 1
    is_direct = lines[idx].lower().startswith("d")
    idx += 1
    atoms = []
    for sp, cnt in zip(sp_tokens, counts):
        for _ in range(cnt):
            vals = [float(v) for v in lines[idx].split()[:3]]
            idx += 1
            if is_direct:
                cart = vals[0] * mat[0] + vals[1] * mat[1] + vals[2] * mat[2]
                px, py, pz = float(cart[0]), float(cart[1]), float(cart[2])
            else:
                px, py, pz = vals[0] * scale, vals[1] * scale, vals[2] * scale
            atoms.append({"id": len(atoms), "el": sp, "x": px, "y": py, "z": pz, "tag": "imported"})
    st = {
        "name": title, "material_id": "imported_poscar", "space_group": "P 1",
        "source": "User imported POSCAR", "provenance": "imported", "notes": "Imported from VASP POSCAR.",
        "lattice_vectors": vecs, "pbc": [True, True, True], "atoms": atoms, "interface_info": None,
        "science_note": "Imported atomic geometry. No DFT or T1/Tc prediction.",
    }
    return _sync_atom_coords(st)


def export_cif(structure):
    c = structure["cell"]
    lines = [
        f"data_{re.sub(r'[^A-Za-z0-9_]', '_', structure.get('material_id', 'qap_crystal'))}",
        f"_cell_length_a    {c['a']:.6f}", f"_cell_length_b    {c['b']:.6f}", f"_cell_length_c    {c['c']:.6f}",
        f"_cell_angle_alpha {c['alpha']:.4f}", f"_cell_angle_beta  {c['beta']:.4f}", f"_cell_angle_gamma {c['gamma']:.4f}",
        "_symmetry_space_group_name_H-M 'P 1'", "_symmetry_Int_Tables_number 1",
        "loop_", "  _atom_site_label", "  _atom_site_type_symbol",
        "  _atom_site_fract_x", "  _atom_site_fract_y", "  _atom_site_fract_z",
    ]
    for i, a in enumerate(structure["atoms"]):
        lines.append(f"  {a['el']}{i + 1:<4d} {a['el']:<4s} {a['fx']:10.6f} {a['fy']:10.6f} {a['fz']:10.6f}")
    return "\n".join(lines) + "\n"


def import_cif(text, name="Imported CIF"):
    def _parse_num(s):
        return float(re.sub(r"\([^)]*\)", "", s))

    cell = {"a": 5.0, "b": 5.0, "c": 5.0, "alpha": 90.0, "beta": 90.0, "gamma": 90.0}
    tag_map = {
        "_cell_length_a": "a", "_cell_length_b": "b", "_cell_length_c": "c",
        "_cell_angle_alpha": "alpha", "_cell_angle_beta": "beta", "_cell_angle_gamma": "gamma",
    }
    lines = [ln.strip() for ln in text.splitlines()]
    for ln in lines:
        parts = ln.split()
        if len(parts) >= 2 and parts[0] in tag_map:
            cell[tag_map[parts[0]]] = _parse_num(parts[1])

    vecs = cell_params_to_vectors(cell["a"], cell["b"], cell["c"], cell["alpha"], cell["beta"], cell["gamma"])
    mat = np.array(vecs, float)
    atoms, i = [], 0
    while i < len(lines):
        if lines[i].lower() == "loop_":
            i += 1
            cols = []
            while i < len(lines) and lines[i].startswith("_"):
                cols.append(lines[i].split()[0])
                i += 1
            if "_atom_site_fract_x" in cols and "_atom_site_fract_y" in cols and "_atom_site_fract_z" in cols:
                ix, iy, iz = cols.index("_atom_site_fract_x"), cols.index("_atom_site_fract_y"), cols.index("_atom_site_fract_z")
                isp = cols.index("_atom_site_type_symbol") if "_atom_site_type_symbol" in cols else cols.index("_atom_site_label")
                while i < len(lines) and lines[i] and not lines[i].startswith("_") and not lines[i].lower().startswith("loop_") and not lines[i].startswith("#"):
                    parts = lines[i].split()
                    if len(parts) >= len(cols):
                        el = re.sub(r"[^A-Za-z]", "", parts[isp])
                        fx, fy, fz = _parse_num(parts[ix]), _parse_num(parts[iy]), _parse_num(parts[iz])
                        cart = fx * mat[0] + fy * mat[1] + fz * mat[2]
                        atoms.append({"id": len(atoms), "el": el, "x": float(cart[0]), "y": float(cart[1]), "z": float(cart[2]), "tag": "imported"})
                    i += 1
                break
        i += 1
    if not atoms:
        raise ValueError("No _atom_site coordinates found in CIF")
    st = {
        "name": name, "material_id": "imported_cif", "space_group": "P 1",
        "source": "User imported CIF", "provenance": "imported", "notes": "Imported from CIF.",
        "lattice_vectors": vecs, "pbc": [True, True, True], "atoms": atoms, "interface_info": None,
        "science_note": "Imported atomic geometry. No DFT or T1/Tc prediction.",
    }
    return _sync_atom_coords(st)


# ============================================================================
# 2. OPENQASM 3.0 PARSER & GATE MATRICES
# ============================================================================
S2 = 1.0 / math.sqrt(2.0)
FIXED = {
    "h": [[S2, S2], [S2, -S2]], "x": [[0, 1], [1, 0]], "y": [[0, -1j], [1j, 0]],
    "z": [[1, 0], [0, -1]], "s": [[1, 0], [0, 1j]],
    "t": [[1, 0], [0, np.exp(1j * math.pi / 4)]],
    "sx": [[0.5 + 0.5j, 0.5 - 0.5j], [0.5 - 0.5j, 0.5 + 0.5j]],
}


def matrix(name, angle=None):
    if name in FIXED:
        return np.array(FIXED[name], complex)
    if name not in ("rx", "ry", "rz") or angle is None:
        raise ValueError(f"unsupported gate: {name}")
    c, s = math.cos(angle / 2.0), math.sin(angle / 2.0)
    return np.array({
        "rx": [[c, -1j * s], [-1j * s, c]],
        "ry": [[c, -s], [s, c]],
        "rz": [[c - 1j * s, 0], [0, c + 1j * s]],
    }[name], complex)


OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}


def number(text):
    def ev(n):
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
            return n.value
        if isinstance(n, ast.Name) and n.id == "pi":
            return math.pi
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.USub):
            return -ev(n.operand)
        if isinstance(n, ast.BinOp) and type(n.op) in OPS:
            return OPS[type(n.op)](ev(n.left), ev(n.right))
        raise ValueError(f"bad angle: {text}")
    return ev(ast.parse(text, mode="eval").body)


def expand(name, qs, angle):
    g = lambda n, *q, a=None: (n, list(q), a)
    if name == "sdg":
        return [g("s", qs[0])] * 3
    if name == "tdg":
        return [g("rz", qs[0], a=-math.pi / 4)]
    if name == "cp":
        c, t = qs
        h = angle / 2
        return [g("rz", c, a=h), g("cx", c, t), g("rz", t, a=-h), g("cx", c, t), g("rz", t, a=h)]
    if name == "iswap":
        a, b = qs
        return [g("s", a), g("s", b), g("h", a), g("cx", a, b), g("cx", b, a), g("h", b)]
    if name == "rzz":
        a, b = qs
        return [g("cx", a, b), g("rz", b, a=angle), g("cx", a, b)]
    a, b, t = qs
    T, D, C = (lambda q: g("t", q)), (lambda q: g("rz", q, a=-math.pi / 4)), (lambda x, y: g("cx", x, y))
    return [g("h", t), C(b, t), D(t), C(a, t), T(t), C(b, t), D(t), C(a, t), T(b), T(t),
            g("h", t), C(a, b), T(a), D(b), C(a, b)]


def parse(src, limit=100):
    n, gates = 0, []
    cleaned = re.sub(r"/\*.*?\*/", "", src, flags=re.S)
    for line in re.sub(r"//.*", "", cleaned).split(";"):
        line = line.strip()
        if not line or line.startswith(("OPENQASM", "include", "barrier")):
            continue
        if m := re.fullmatch(r"(?:qubit\[(\d+)\]\s+q|qreg\s+q\[(\d+)\])", line):
            n = int(m[1] or m[2])
            if not 1 <= n <= limit:
                raise ValueError(f"use 1 to {limit} qubits")
            continue
        if re.fullmatch(r"(?:bit\[\d+\]\s+c|creg\s+c\[\d+\])", line):
            continue
        if re.fullmatch(r"(?:c\s*=\s*measure\s+q|measure\s+q\s*->\s*c)", line):
            for q_idx in range(n):
                gates.append(("measure", [q_idx], q_idx))
            continue
        if m := re.fullmatch(r"measure\s+q\[(\d+)\]\s*->\s*c\[(\d+)\]", line):
            q_idx = int(m[1])
            if q_idx >= n:
                raise ValueError(f"bad qubit index in: {line}")
            gates.append(("measure", [q_idx], int(m[2])))
            continue
        if m := re.fullmatch(r"(?:c\[(\d+)\]\s*=\s*)?(measure|reset)\s+q\[(\d+)\]", line):
            q_idx = int(m[3])
            if q_idx >= n:
                raise ValueError(f"bad qubit index in: {line}")
            gates.append((m[2], [q_idx], int(m[1]) if m[1] else None))
            continue
        cond = None
        if m := re.match(r"if\s*\(\s*c\[(\d+)\]\s*==\s*([01])\s*\)\s*(.+)", line):
            cond, line = (int(m[1]), int(m[2])), m[3].strip()
        m = re.fullmatch(r"(\w+)(?:\(([^)]+)\))?\s+(.+)", line)
        if not m:
            raise ValueError(f"cannot parse: {line}")
        name = m[1].lower()
        if name in ("id", "barrier"):
            continue
        angle = number(m[2]) if m[2] else None
        qs = [int(x) for x in re.findall(r"q\[(\d+)\]", m[3])]
        if not qs or any(q >= n for q in qs):
            raise ValueError(f"bad qubit index in: {line}")
        expected_arity = 3 if name == "ccx" else 2 if name in ("cx", "cz", "swap", "cp", "iswap", "rzz") else 1
        if len(qs) != expected_arity:
            raise ValueError(f"gate '{name}' requires {expected_arity} qubit(s), got {len(qs)} in: {line}")
        if len(set(qs)) != len(qs):
            raise ValueError(f"gate '{name}' cannot target the same qubit twice in: {line}")
        if name in ("rx", "ry", "rz", "cp", "rzz") and angle is None:
            raise ValueError(f"gate '{name}' requires an angle parameter in: {line}")
        if cond:
            gates.append(("if", (cond, name, qs, angle), None))
        elif name in ("sdg", "tdg", "cp", "ccx", "iswap", "rzz"):
            gates.extend(expand(name, qs, angle))
        else:
            gates.append((name, qs, angle))
    if not n:
        raise ValueError("missing qubit[N] q;")
    return n, gates


# ============================================================================
# 3. SIMULATORS: IDEAL, NOISY DENSITY, SABRE ROUTER, DYNAMIC, MPS, STABILIZER
# ============================================================================
def apply(psi, n, name, qs, angle=None):
    psi = psi.copy().reshape([2] * n)
    if name in ("cx", "cz", "swap"):
        a, b = qs
        psi = np.moveaxis(psi, [a, b], [0, 1])
        if name == "cx":
            psi[1] = psi[1, ::-1].copy()
        elif name == "cz":
            psi[1, 1] *= -1
        else:
            psi = psi.swapaxes(0, 1).copy()
        return np.moveaxis(psi, [0, 1], [a, b]).reshape(-1)
    u = matrix(name, angle)
    return np.moveaxis(np.tensordot(u, psi, ([1], [qs[0]])), 0, qs[0]).reshape(-1)


def _apply_2q_rho(rho, n, name, qs):
    a, b = qs
    t = np.moveaxis(rho.reshape([2] * (2 * n)), [a, b, n + a, n + b], [0, 1, 2, 3]).copy()
    if name == "cx":
        t[1] = t[1, ::-1].copy()
        t[:, :, 1] = t[:, :, 1, ::-1].copy()
    elif name == "cz":
        t[1, 1] *= -1
        t[:, :, 1, 1] *= -1
    else:
        t = t.swapaxes(0, 1).swapaxes(2, 3).copy()
    return np.moveaxis(t, [0, 1, 2, 3], [a, b, n + a, n + b]).reshape(1 << n, 1 << n)


def apply_zz(state_or_rho, n, a, b, theta, is_density=False):
    if abs(theta) < 1e-12:
        return state_or_rho
    idx = np.arange(1 << n)
    ba = (idx >> (n - 1 - a)) & 1
    bb = (idx >> (n - 1 - b)) & 1
    phase = np.exp(-1j * theta * (1 - 2 * ba) * (1 - 2 * bb))
    if not is_density:
        return state_or_rho * phase
    return (phase[:, None] * state_or_rho) * phase.conj()[None, :]


def _probs_to_p1(probs, n):
    t = probs.reshape([2] * n)
    return [round(float(np.sum(np.take(t, 1, axis=q))), 4) for q in range(n)]


def simulate(n, gates, shots=1024, seed=None, return_p1=False):
    psi = np.zeros(1 << n, complex)
    psi[0] = 1.0
    for name, qs, ang in gates:
        if name in ("measure", "reset", "if"):
            continue
        psi = apply(psi, n, name, qs, ang)
    probs = np.abs(psi) ** 2
    probs /= probs.sum()
    rng = np.random.default_rng(seed)
    counts = Counter(rng.choice(1 << n, size=shots, p=probs))
    res = {format(k, f"0{n}b"): {"p": float(probs[k]), "c": int(counts[k])} for k in range(1 << n) if probs[k] > 1e-6}
    return (res, _probs_to_p1(probs, n)) if return_p1 else res


def lattice(n):
    cols = max(2, math.ceil(math.sqrt(n / 2)))
    pos = [[i % cols, (i // cols) % cols, i // (cols * cols)] for i in range(n)]
    edges = []
    for i in range(n):
        for j in range(i + 1, n):
            if sum(abs(pos[i][k] - pos[j][k]) for k in range(3)) == 1:
                edges.append([i, j])
    return pos, edges


def route(n, gates, edges=None):
    if edges is None:
        _, edges = lattice(n)
    adj = [set() for _ in range(n)]
    for a, b in edges:
        if 0 <= a < n and 0 <= b < n and a != b:
            adj[a].add(b)
            adj[b].add(a)

    def dists(src):
        d = [99] * n
        d[src] = 0
        q = deque([src])
        while q:
            u = q.popleft()
            for v in adj[u]:
                if d[v] == 99:
                    d[v] = d[u] + 1
                    q.append(v)
        return d

    D = [dists(i) for i in range(n)]
    layout = list(range(n))
    inv = list(range(n))
    out, swaps, unroutable = [], 0, 0
    two_q = [(idx, qs) for idx, (nm, qs, _) in enumerate(gates) if nm in ("cx", "cz", "swap")]

    for idx, (nm, qs, ang) in enumerate(gates):
        if nm == "if":
            cond, gnm, gqs, gang = qs
            out.append((nm, (cond, gnm, [layout[q] for q in gqs], gang), ang))
            continue
        if nm not in ("cx", "cz", "swap"):
            out.append((nm, [layout[q] for q in qs], ang))
            continue
        u, v = layout[qs[0]], layout[qs[1]]
        if v not in adj[u] and D[u][v] >= 99:
            unroutable += 1
        guard = 0
        while v not in adj[u] and D[u][v] < 99 and guard < 24:
            guard += 1
            best, best_score = None, 1e9
            future = [fqs for fidx, fqs in two_q if fidx > idx][:4]
            for a in (u, v):
                for nb in adj[a]:
                    if nb == a:
                        continue
                    lu, lv = inv[a], inv[nb]
                    layout[lu], layout[lv] = nb, a
                    score = D[layout[qs[0]]][layout[qs[1]]] * 10.0
                    for fq0, fq1 in future:
                        score += 0.5 * D[layout[fq0]][layout[fq1]]
                    layout[lu], layout[lv] = a, nb
                    if score < best_score:
                        best, best_score = (a, nb), score
            if not best:
                break
            a, b = best
            out.append(("swap", [a, b], "route"))
            swaps += 1
            la, lb = inv[a], inv[b]
            layout[la], layout[lb] = b, a
            inv[a], inv[b] = lb, la
            u, v = layout[qs[0]], layout[qs[1]]
        out.append((nm, [layout[qs[0]], layout[qs[1]]], ang))
    return out, swaps, layout, unroutable


def permute_probs(probs, n, layout):
    out = np.zeros_like(probs)
    for phys in range(1 << n):
        log = 0
        for q in range(n):
            bit = (phys >> (n - 1 - layout[q])) & 1
            log |= bit << (n - 1 - q)
        out[log] += probs[phys]
    return out


def _kraus_depol(p):
    if p <= 0:
        return [np.eye(2, dtype=complex)]
    return [
        math.sqrt(max(0.0, 1.0 - p)) * np.eye(2, dtype=complex),
        math.sqrt(p / 3.0) * np.array([[0, 1], [1, 0]], complex),
        math.sqrt(p / 3.0) * np.array([[0, -1j], [1j, 0]], complex),
        math.sqrt(p / 3.0) * np.array([[1, 0], [0, -1]], complex),
    ]


def _kraus_t1_t2(dt_ns, t1_us, t2_us):
    t1_ns = max(100.0, t1_us * 1000.0)
    t2_ns = min(2.0 * t1_ns, max(100.0, t2_us * 1000.0))
    gamma = 1.0 - math.exp(-dt_ns / t1_ns)
    lam_phi = 1.0 - math.exp(-dt_ns * max(0.0, 1.0 / t2_ns - 1.0 / (2.0 * t1_ns)))
    k_amp = [
        np.array([[1, 0], [0, math.sqrt(max(0.0, 1.0 - gamma))]], complex),
        np.array([[0, math.sqrt(max(0.0, gamma))], [0, 0]], complex),
    ]
    k_phi = [
        math.sqrt(max(0.0, 1.0 - lam_phi / 2.0)) * np.eye(2, dtype=complex),
        math.sqrt(max(0.0, lam_phi / 2.0)) * np.array([[1, 0], [0, -1]], complex),
    ]
    return [b @ a for a in k_amp for b in k_phi]


def channel(rho, n, q, ops):
    rho_t = rho.reshape([2] * (2 * n))
    out = np.zeros_like(rho_t)
    for k in ops:
        tmp = np.tensordot(k, rho_t, ([1], [q]))
        tmp = np.moveaxis(tmp, 0, q)
        tmp = np.tensordot(k.conj(), tmp, ([1], [n + q]))
        tmp = np.moveaxis(tmp, 0, n + q)
        out += tmp
    return out.reshape(1 << n, 1 << n)


def apply_readout_error(p, n, readout_err):
    if readout_err <= 0:
        return p
    p01, p10 = readout_err * 0.4, readout_err * 1.6
    m = np.array([[1.0 - p01, p10], [p01, 1.0 - p10]])
    t = p.reshape([2] * n)
    for q in range(n):
        t = np.moveaxis(np.tensordot(m, t, ([1], [q])), 0, q)
    return np.clip(t.reshape(-1), 0, 1)


def _apply_noise_step(rho, n, qs, name, cfg, edges):
    dt = 240.0 if name in ("cx", "cz", "swap") else 35.0
    t1, t2 = cfg.get("t1", 120.0), cfg.get("t2", 95.0)
    k_idle = _kraus_t1_t2(dt, t1, t2)
    for q in range(n):
        rho = channel(rho, n, q, k_idle)
    if name in ("cx", "cz", "swap"):
        p2 = cfg.get("p2q", 0.008)
        for q in qs:
            rho = channel(rho, n, q, _kraus_depol(p2))
    else:
        p1 = cfg.get("p1q", 0.001)
        rho = channel(rho, n, qs[0], _kraus_depol(p1))
    zz_mhz = cfg.get("zz_mhz", 0.02)
    if zz_mhz > 0 and edges:
        theta = 2.0 * math.pi * zz_mhz * 1e-3 * dt * 0.25
        for a, b in edges:
            if 0 <= a < n and 0 <= b < n:
                rho = apply_zz(rho, n, a, b, theta, is_density=True)
    return rho, dt


def noisy_simulate(n, gates, shots=1024, noise_cfg=None, edges=None, seed=None, layout=None, return_p1=False):
    cfg = noise_cfg or {}
    rho = np.zeros((1 << n, 1 << n), complex)
    rho[0, 0] = 1.0
    total_ns = 0.0
    for nm, qs, ang in gates:
        if nm in ("measure", "reset", "if"):
            continue
        if nm in ("cx", "cz", "swap"):
            rho = _apply_2q_rho(rho, n, nm, qs)
        else:
            u = matrix(nm, ang)
            rho = channel(rho, n, qs[0], [u])
        steps_n = 3 if (nm == "swap" or ang == "route") else 1
        for _ in range(steps_n):
            rho, dt = _apply_noise_step(rho, n, qs, nm, cfg, edges)
            total_ns += dt
    probs = np.real(np.diag(rho))
    probs = np.clip(probs, 0, 1)
    probs /= max(1e-12, probs.sum())
    if layout:
        probs = permute_probs(probs, n, layout)
    probs = apply_readout_error(probs, n, cfg.get("readout", 0.0))
    rng = np.random.default_rng(seed)
    counts = Counter(rng.choice(1 << n, size=shots, p=probs / probs.sum()))
    purity = float(np.real(np.trace(rho @ rho)))
    res = {format(k, f"0{n}b"): {"p": float(probs[k]), "c": int(counts[k])} for k in range(1 << n) if probs[k] > 1e-6}
    if return_p1:
        return res, purity, total_ns, _probs_to_p1(probs / max(1e-12, probs.sum()), n)
    return res, purity, total_ns


def _vn_entropy(mat):
    ev = np.real(np.linalg.eigvalsh(mat))
    ev = ev[ev > 1e-12]
    return float(-np.sum(ev * np.log2(ev)))


def _reduced_rho(rho_tensor, n, keep_qubits):
    trace_out = [i for i in range(n) if i not in keep_qubits]
    cur = rho_tensor
    for offset, q in enumerate(sorted(trace_out)):
        ax = q - offset
        cur = np.trace(cur, axis1=ax, axis2=ax + (n - offset))
    dim = 1 << len(keep_qubits)
    return cur.reshape(dim, dim)


def format_ket(psi, n, max_terms=6):
    terms = []
    order = np.argsort(np.abs(psi) ** 2)[::-1]
    for idx in order[:max_terms]:
        amp = psi[idx]
        if abs(amp) < 0.02:
            continue
        bits = format(int(idx), f"0{n}b")
        re_v, im_v = float(np.real(amp)), float(np.imag(amp))
        if abs(im_v) < 0.02:
            coef = f"{re_v:+.2f}"
        elif abs(re_v) < 0.02:
            coef = f"{im_v:+.2f}i"
        else:
            coef = f"+({re_v:.2f}{im_v:+.2f}i)"
        terms.append(f"{coef}|{bits}>")
    if not terms:
        return "|0" + "0" * (n - 1) + ">"
    s = " ".join(terms)
    return s[1:] if s.startswith("+") else s


_PX = np.array([[0, 1], [1, 0]], dtype=complex)
_PY = np.array([[0, -1j], [1j, 0]], dtype=complex)
_PZ = np.array([[1, 0], [0, -1]], dtype=complex)
_SY_SY = np.kron(_PY, _PY)
_PAULI_3 = (_PX, _PY, _PZ)
_PAULI_PAIRS = [[np.kron(pa, pb) for pb in _PAULI_3] for pa in _PAULI_3]


def _concurrence_2q(rab):
    r_tilde = _SY_SY @ rab.conj() @ _SY_SY
    evals = np.linalg.eigvals(rab @ r_tilde)
    s = np.sort(np.sqrt(np.clip(np.real(evals), 0.0, None)))[::-1]
    return float(max(0.0, min(1.0, s[0] - s[1] - s[2] - s[3])))


def _chsh_2q(rab):
    t_mat = np.zeros((3, 3), dtype=float)
    for i in range(3):
        for j in range(3):
            t_mat[i, j] = float(np.real(np.trace(rab @ _PAULI_PAIRS[i][j])))
    m_vals = np.sort(np.clip(np.real(np.linalg.eigvalsh(t_mat.T @ t_mat)), 0.0, None))[::-1]
    return float(2.0 * math.sqrt(max(0.0, m_vals[0] + m_vals[1])))


def analyze_state(rho, psi_ideal, n, readout_err=0.0):
    rho_t = rho.reshape([2] * (2 * n))
    probs = np.clip(np.real(np.diag(rho)), 0, 1)
    probs /= max(1e-12, probs.sum())
    p_obs = apply_readout_error(probs, n, readout_err)
    p_ideal = np.abs(psi_ideal) ** 2
    phases = np.angle(psi_ideal)
    fid = float(np.real(np.vdot(psi_ideal, rho @ psi_ideal)))
    purity = float(np.real(np.trace(rho @ rho)))
    bloch, s1 = [], []
    for q in range(n):
        rq = _reduced_rho(rho_t, n, [q])
        bx = float(2.0 * np.real(rq[0, 1]))
        by = float(2.0 * np.imag(rq[1, 0]))
        bz = float(np.real(rq[0, 0] - rq[1, 1]))
        bloch.append([round(bx, 4), round(by, 4), round(bz, 4)])
        s1.append(_vn_entropy(rq))
    ent, max_ent, max_conc, max_chsh = [], 0.0, 0.0, 0.0
    if n <= 7:
        for a in range(n):
            for b in range(a + 1, n):
                rab = _reduced_rho(rho_t, n, [a, b])
                mi = max(0.0, (s1[a] + s1[b] - _vn_entropy(rab)) / 2.0)
                if mi > 0.06:
                    conc = _concurrence_2q(rab)
                    chsh = _chsh_2q(rab)
                    ent.append([a, b, round(min(1.0, mi), 3), round(conc, 3), round(chsh, 2)])
                    max_ent = max(max_ent, mi)
                    max_conc = max(max_conc, conc)
                    max_chsh = max(max_chsh, chsh)
    return {
        "p": [round(float(x), 5) for x in p_obs],
        "p_ideal": [round(float(x), 5) for x in p_ideal],
        "phases": [round(float(x), 3) for x in phases],
        "bloch": bloch,
        "fidelity": round(max(0.0, min(1.0, fid)), 4),
        "purity": round(max(0.0, min(1.0, purity)), 4),
        "entropy": round(sum(s1) / max(1, n), 3),
        "entanglement": ent,
        "max_entanglement": round(max_ent, 3),
        "max_concurrence": round(max_conc, 3),
        "max_chsh": round(max_chsh, 2),
        "ket": format_ket(psi_ideal, n),
    }


def _reduced_rho_2q_psi(psi_t, n, a, b):
    axes = [a, b] + [i for i in range(n) if i != a and i != b]
    mat = np.transpose(psi_t, axes).reshape(4, -1)
    return mat @ mat.conj().T


def analyze_statevector_fast(psi, n, time_ns=0.0, t1=120.0, t2=95.0, p2q=0.008, n_2q=0, ideal=True):
    probs = np.abs(psi) ** 2
    probs /= max(1e-12, probs.sum())
    bloch, s1 = [], []
    psi_t = psi.reshape([2] * n)
    for q in range(n):
        a0 = np.take(psi_t, 0, axis=q)
        a1 = np.take(psi_t, 1, axis=q)
        p0 = float(np.sum(np.abs(a0) ** 2))
        p1 = 1.0 - p0
        c01 = np.sum(a0 * np.conj(a1))
        bx, by, bz = float(2.0 * np.real(c01)), float(-2.0 * np.imag(c01)), p0 - p1
        bloch.append([round(bx, 4), round(by, 4), round(bz, 4)])
        r = min(1.0, math.sqrt(bx * bx + by * by + bz * bz))
        lp, lm = max(1e-12, (1.0 + r) * 0.5), max(1e-12, (1.0 - r) * 0.5)
        s1.append(float(-(lp * math.log2(lp) + lm * math.log2(lm))))
    ent, max_ent, max_conc, max_chsh = [], 0.0, 0.0, 0.0
    ent_qs = [i for i, sv in enumerate(s1) if sv > 0.06]
    for idx_i in range(len(ent_qs)):
        a = ent_qs[idx_i]
        for idx_j in range(idx_i + 1, len(ent_qs)):
            b = ent_qs[idx_j]
            rab = _reduced_rho_2q_psi(psi_t, n, a, b)
            mi = max(0.0, (s1[a] + s1[b] - _vn_entropy(rab)) / 2.0)
            if mi > 0.06:
                conc = _concurrence_2q(rab)
                chsh = _chsh_2q(rab)
                ent.append([a, b, round(min(1.0, mi), 3), round(conc, 3), round(chsh, 2)])
                max_ent = max(max_ent, mi)
                max_conc = max(max_conc, conc)
                max_chsh = max(max_chsh, chsh)
    if len(ent) > 16:
        ent.sort(key=lambda x: (-x[3], -x[2]))
        ent = ent[:16]
    top_idx = np.argsort(probs)[::-1][:16]
    top = [[format(int(i), f"0{n}b"), round(float(probs[i]), 5), round(float(np.angle(psi[i])), 3)] for i in top_idx if probs[i] > 1e-4]
    if ideal:
        fid_val, pur_val, is_est = 1.0, 1.0, False
    else:
        est_fid = math.exp(-time_ns / max(1000.0, t2 * 1000.0) * 0.4) * ((1.0 - p2q) ** n_2q)
        fid_val = round(max(0.0, min(1.0, est_fid)), 4)
        pur_val = round(max(0.0, min(1.0, est_fid ** 1.4)), 4)
        is_est = True
    return {
        "top": top, "bloch": bloch, "fidelity": fid_val, "purity": pur_val,
        "is_estimate": is_est, "entropy": round(sum(s1) / max(1, n), 3),
        "entanglement": ent, "max_entanglement": round(min(1.0, max_ent), 3),
        "max_concurrence": round(max_conc, 3), "max_chsh": round(max_chsh, 2),
        "time_ns": round(time_ns, 1),
    }


# ============================================================================
# 4. DYNAMIC, MPS (UP TO 64Q), STABILIZER (UP TO 100Q), PULSES & QEC
# ============================================================================
def dynamic_simulate(n, gates, shots=1024, seed=None, return_p1=False):
    rng = np.random.default_rng(seed)
    counts = Counter()
    p1_acc = np.zeros(n, dtype=float)
    n_shots = max(1, min(int(shots), 2048))
    for _ in range(n_shots):
        psi = np.zeros(1 << n, complex)
        psi[0] = 1.0
        cbits = {}
        for nm, qs, ang in gates:
            if nm == "if":
                (cidx, cval), gnm, gqs, gang = qs
                if cbits.get(cidx, 0) == cval:
                    psi = apply(psi, n, gnm, gqs, gang)
            elif nm in ("measure", "reset"):
                q = qs[0]
                t = psi.reshape([2] * n)
                p1 = float(np.sum(np.abs(np.take(t, 1, axis=q)) ** 2))
                res = 1 if rng.random() < p1 else 0
                if nm == "measure" and ang is not None:
                    cbits[ang] = res
                idx = [slice(None)] * n
                idx[q] = 1 - res
                t[tuple(idx)] = 0.0
                nrm = np.linalg.norm(t)
                if nrm > 1e-12:
                    t /= nrm
                psi = t.reshape(-1)
                if nm == "reset" and res == 1:
                    psi = apply(psi, n, "x", [q])
            else:
                psi = apply(psi, n, nm, qs, ang)
        probs = np.abs(psi) ** 2
        probs /= max(1e-12, probs.sum())
        out = int(rng.choice(1 << n, p=probs))
        bs = format(out, f"0{n}b")
        counts[bs] += 1
        for q_idx, ch in enumerate(bs):
            if ch == "1":
                p1_acc[q_idx] += 1.0
    tot = max(1, sum(counts.values()))
    res = {k: {"p": v / tot, "c": v} for k, v in counts.items()}
    return (res, [round(float(x / tot), 4) for x in p1_acc]) if return_p1 else res


def _mps_init(n):
    return [np.array([[[1.0 + 0j]], [[0.0 + 0j]]], complex).transpose(1, 0, 2) for _ in range(n)]


def _mps_1q(mps, q, u):
    mps[q] = np.einsum("ij,ljr->lir", u, mps[q])


def _mps_canonicalize(mps, q):
    for i in range(q):
        l, d, r = mps[i].shape
        Q, R = np.linalg.qr(mps[i].reshape(l * d, r))
        mps[i] = Q.reshape(l, d, -1)
        mps[i + 1] = np.einsum("ab,bdr->adr", R, mps[i + 1])
    for i in range(len(mps) - 1, q + 1, -1):
        l, d, r = mps[i].shape
        Q, R = np.linalg.qr(mps[i].reshape(l, d * r).conj().T)
        mps[i] = Q.conj().T.reshape(-1, d, r)
        mps[i - 1] = np.einsum("ldm,mk->ldk", mps[i - 1], R.conj().T)


def _mps_2q_adj(mps, q, u4, chi_max=64):
    _mps_canonicalize(mps, q)
    theta = np.einsum("lim,mjr->lijr", mps[q], mps[q + 1])
    dl, _, _, dr = theta.shape
    theta = np.einsum("abij,lijr->labr", u4.reshape(2, 2, 2, 2), theta).reshape(dl * 2, 2 * dr)
    U, S, Vh = np.linalg.svd(theta, full_matrices=False)
    k = min(chi_max, len(S))
    S = S[:k]
    nrm = np.linalg.norm(S)
    if nrm > 1e-12:
        S /= nrm
    mps[q] = (U[:, :k] * S[None, :]).reshape(dl, 2, k)
    mps[q + 1] = Vh[:k, :].reshape(k, 2, dr)


def _mps_apply_2q(mps, a, b, u4, chi_max=64):
    swap4 = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], complex)
    swapped = False
    if a > b:
        a, b = b, a
        swapped = True
    for i in range(a, b - 1):
        _mps_2q_adj(mps, i, swap4, chi_max)
    if swapped:
        u4 = swap4 @ u4 @ swap4
    _mps_2q_adj(mps, b - 1, u4, chi_max)
    for i in range(b - 2, a - 1, -1):
        _mps_2q_adj(mps, i, swap4, chi_max)


def _mps_bloch_and_sample(mps, n, shots=256, seed=None):
    R = [None] * (n + 1)
    R[n] = np.ones((1, 1), complex)
    for i in range(n - 1, -1, -1):
        A = mps[i]
        T = np.tensordot(A, R[i + 1], axes=([2], [0]))
        R[i] = np.tensordot(T, A.conj(), axes=([1, 2], [1, 2]))
    L = np.ones((1, 1), complex)
    bloch = []
    for i in range(n):
        A = mps[i]
        LA = np.tensordot(L, A, axes=([0], [0]))
        LAR = np.tensordot(LA, R[i + 1], axes=([2], [0]))
        rho1 = np.tensordot(LAR, A.conj(), axes=([0, 2], [0, 2]))
        tr = np.real(np.trace(rho1))
        if tr > 1e-12:
            rho1 /= tr
        bloch.append([
            round(float(2.0 * np.real(rho1[0, 1])), 4),
            round(float(2.0 * np.imag(rho1[1, 0])), 4),
            round(float(np.real(rho1[0, 0] - rho1[1, 1])), 4),
        ])
        L = np.tensordot(LA, A.conj(), axes=([0, 1], [0, 1]))
    rng = np.random.default_rng(seed)
    V = np.ones((shots, 1), complex)
    bits = np.empty((shots, n), dtype=np.uint8)
    for i in range(n):
        A = mps[i]
        R_next = R[i + 1]
        V0 = V @ A[:, 0, :]
        V1 = V @ A[:, 1, :]
        p0 = np.maximum(0.0, np.real(np.sum((V0 @ R_next) * V0.conj(), axis=1)))
        p1 = np.maximum(0.0, np.real(np.sum((V1 @ R_next) * V1.conj(), axis=1)))
        tot = np.maximum(1e-12, p0 + p1)
        b = (rng.random(shots) >= (p0 / tot)).astype(np.uint8)
        bits[:, i] = b
        V = np.where(b[:, None] == 0, V0, V1)
        vn = np.linalg.norm(V, axis=1, keepdims=True)
        V = np.where(vn > 1e-12, V / np.maximum(vn, 1e-12), V)
    ascii_bits = (bits + 48).tobytes()
    counts = Counter(ascii_bits[s * n:(s + 1) * n].decode("ascii") for s in range(shots))
    top = [[k, round(v / shots, 4), 0.0] for k, v in counts.most_common(12)]
    return bloch, top


def mps_simulate(n, gates, shots=512, seed=None, chi_max=64, return_p1=False):
    mps = _mps_init(n)
    cx4 = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], complex)
    cz4 = np.diag([1, 1, 1, -1]).astype(complex)
    sw4 = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], complex)
    for nm, qs, ang in gates:
        if nm in ("measure", "reset", "if"):
            continue
        if nm == "cx":
            _mps_apply_2q(mps, qs[0], qs[1], cx4, chi_max)
        elif nm == "cz":
            _mps_apply_2q(mps, qs[0], qs[1], cz4, chi_max)
        elif nm == "swap":
            _mps_apply_2q(mps, qs[0], qs[1], sw4, chi_max)
        else:
            _mps_1q(mps, qs[0], matrix(nm, ang))
    bloch, top = _mps_bloch_and_sample(mps, n, shots=shots, seed=seed)
    res = {k: {"p": p, "c": int(round(p * shots))} for k, p, _ in top}
    if return_p1:
        return res, [round(max(0.0, min(1.0, (1.0 - b[2]) * 0.5)), 4) for b in bloch]
    return res


def stab_simulate(n, gates, shots=512, seed=None, return_p1=False):
    tab = np.zeros((2 * n, 2 * n + 1), dtype=np.int8)
    for i in range(n):
        tab[i, i] = 1
        tab[n + i, n + i] = 1
    for nm, qs, _ in gates:
        if nm == "h":
            q = qs[0]
            tab[:, 2 * n] ^= tab[:, q] & tab[:, n + q]
            tab[:, [q, n + q]] = tab[:, [n + q, q]]
        elif nm == "s":
            q = qs[0]
            tab[:, 2 * n] ^= tab[:, q] & tab[:, n + q]
            tab[:, n + q] ^= tab[:, q]
        elif nm == "x":
            tab[:, 2 * n] ^= tab[:, n + qs[0]]
        elif nm == "z":
            tab[:, 2 * n] ^= tab[:, qs[0]]
        elif nm == "y":
            tab[:, 2 * n] ^= tab[:, qs[0]] ^ tab[:, n + qs[0]]
        elif nm == "cx":
            c, t = qs
            tab[:, 2 * n] ^= tab[:, c] & tab[:, n + t] & (tab[:, t] ^ tab[:, n + c] ^ 1)
            tab[:, t] ^= tab[:, c]
            tab[:, n + c] ^= tab[:, n + t]
        elif nm == "cz":
            c, t = qs
            tab[:, 2 * n] ^= tab[:, c] & tab[:, t] & (tab[:, n + c] ^ tab[:, n + t])
            tab[:, n + c] ^= tab[:, t]
            tab[:, n + t] ^= tab[:, c]
        elif nm == "sx":
            q = qs[0]
            tab[:, 2 * n] ^= tab[:, q] & tab[:, n + q]
            tab[:, [q, n + q]] = tab[:, [n + q, q]]
            tab[:, 2 * n] ^= tab[:, q] & tab[:, n + q]
            tab[:, n + q] ^= tab[:, q]
            tab[:, 2 * n] ^= tab[:, q] & tab[:, n + q]
            tab[:, [q, n + q]] = tab[:, [n + q, q]]
        elif nm == "swap":
            a, b = qs
            tab[:, [a, b]] = tab[:, [b, a]]
            tab[:, [n + a, n + b]] = tab[:, [n + b, n + a]]
        elif nm == "measure":
            continue
        else:
            raise ValueError(f"stabilizer only supports Clifford gates (got {nm})")

    rng = np.random.default_rng(seed)
    n_shots = max(1, min(int(shots), 4096))
    xz = tab[:, :2 * n].copy()
    ph = np.broadcast_to(tab[:, 2 * n : 2 * n + 1], (2 * n, n_shots)).copy()

    def g_sum_batch(rows_xz, piv_xz):
        x1 = piv_xz[:n].astype(np.int16)
        z1 = piv_xz[n:].astype(np.int16)
        x2 = rows_xz[:, :n].astype(np.int16)
        z2 = rows_xz[:, n:].astype(np.int16)
        g = (
            x1 * z1 * (z2 - x2)
            + x1 * (1 - z1) * z2 * (2 * x2 - 1)
            + (1 - x1) * z1 * x2 * (1 - 2 * z2)
        )
        return g.sum(axis=1)

    samples = np.zeros((n_shots, n), dtype=np.int8)
    for q in range(n):
        xs = np.flatnonzero(xz[n:, q])
        if xs.size:
            p = int(xs[0]) + n
            targets = np.flatnonzero(xz[:, q])
            targets = targets[targets != p]
            if targets.size:
                gs = g_sum_batch(xz[targets], xz[p])[:, None]
                ph[targets] = (((2 * ph[targets].astype(np.int16) + 2 * ph[p : p + 1].astype(np.int16) + gs) % 4) // 2).astype(np.int8)
                xz[targets] ^= xz[p]
            xz[p - n] = xz[p]
            ph[p - n] = ph[p]
            xz[p] = 0
            xz[p, n + q] = 1
            res_bits = rng.integers(0, 2, size=n_shots, dtype=np.int8)
            ph[p] = res_bits
            samples[:, q] = res_bits
        else:
            ds = np.flatnonzero(xz[:n, q])
            if ds.size == 0:
                samples[:, q] = 0
            else:
                acc_xz = xz[ds[0] + n].copy()
                acc_ph = ph[ds[0] + n].copy()
                for r in ds[1:]:
                    piv_xz = xz[r + n]
                    gs = int(g_sum_batch(acc_xz[None, :], piv_xz)[0])
                    acc_ph = (((2 * acc_ph.astype(np.int16) + 2 * ph[r + n].astype(np.int16) + gs) % 4) // 2).astype(np.int8)
                    acc_xz ^= piv_xz
                samples[:, q] = acc_ph

    p1 = [round(float(x), 4) for x in samples.mean(axis=0)]
    counts = Counter("".join(map(str, row)) for row in samples)
    res = {k: {"p": v / n_shots, "c": int(v)} for k, v in counts.most_common(16)}
    return (res, p1) if return_p1 else res


def _default_device_alpha_mhz():
    return float(_cached_material_stack(MaterialSpec())["alpha_mhz"])


def pulse_step(ox, oy, dt, alpha_mhz=None):
    a_mhz = _default_device_alpha_mhz() if alpha_mhz is None else float(alpha_mhz)
    alpha = (a_mhz / 1000.0) * 2.0 * math.pi
    h = np.array([
        [0, 0.5 * (ox - 1j * oy), 0],
        [0.5 * (ox + 1j * oy), 0, 0.5 * math.sqrt(2) * (ox - 1j * oy)],
        [0, 0.5 * math.sqrt(2) * (ox + 1j * oy), alpha],
    ], complex)
    ev, vec = np.linalg.eigh(h)
    return (vec * np.exp(-1j * ev * dt)) @ vec.conj().T


def score_pulse(wave, dt, alpha_mhz=None):
    a_mhz = _default_device_alpha_mhz() if alpha_mhz is None else float(alpha_mhz)
    u = np.eye(3, dtype=complex)
    for ox, oy in wave:
        u = pulse_step(ox, oy, dt, alpha_mhz=a_mhz) @ u
    m_sub = u[:2, :2]
    x_target = np.array([[0.0, 1.0], [1.0, 0.0]], complex)
    tr_mm = float(np.real(np.trace(m_sub.conj().T @ m_sub)))
    tr_xm = abs(np.trace(x_target.conj().T @ m_sub)) ** 2
    fid = max(0.0, min(1.0, float((tr_mm + tr_xm) / 6.0)))
    leak = float(abs(u[2, 0]) ** 2 + abs(u[2, 1]) ** 2) / 2.0
    return fid, leak


def drag(duration=20.0, beta=None, steps=80, alpha_mhz=None):
    a_mhz = _default_device_alpha_mhz() if alpha_mhz is None else float(alpha_mhz)
    alpha_rad = (a_mhz / 1000.0) * 2.0 * math.pi
    if beta is None:
        beta = -0.5 / alpha_rad if abs(alpha_rad) > 1e-6 else 0.31
    dt = duration / steps
    t = np.linspace(0, duration, steps)
    sig = duration / 4.5
    env = np.exp(-0.5 * ((t - duration / 2) / sig) ** 2)
    env -= env[0]
    env *= math.pi / (np.sum(env) * dt)
    deriv = np.gradient(env, dt)
    wave = [[float(env[i]), float(beta * deriv[i])] for i in range(steps)]
    fid, leak = score_pulse(wave, dt, alpha_mhz=a_mhz)
    return {
        "wave": wave, "fidelity": fid, "avg_gate_fidelity": fid, "leakage": leak,
        "alpha_mhz": round(a_mhz, 1), "beta_ns": round(float(beta), 4),
        "metric": "average_gate_fidelity",
    }


def grape(duration=20.0, steps=40, iters=60, alpha_mhz=None):
    a_mhz = _default_device_alpha_mhz() if alpha_mhz is None else float(alpha_mhz)
    dt = duration / steps
    wave = np.array(drag(duration, None, steps, alpha_mhz=a_mhz)["wave"], float)
    best_fid, best_leak = score_pulse(wave, dt, alpha_mhz=a_mhz)
    rng = np.random.default_rng(7)
    for _ in range(iters):
        cand = wave + rng.normal(0, 0.015, wave.shape)
        f, l = score_pulse(cand, dt, alpha_mhz=a_mhz)
        if f - 2.0 * l > best_fid - 2.0 * best_leak:
            wave, best_fid, best_leak = cand, f, l
    return {
        "wave": wave.tolist(), "fidelity": best_fid, "avg_gate_fidelity": best_fid,
        "leakage": best_leak, "alpha_mhz": round(a_mhz, 1),
        "metric": "average_gate_fidelity",
    }


def qec_sweep(distances=(1, 3, 5, 7)):
    ps = np.linspace(0.02, 0.45, 16)
    curves = {}
    for d in distances:
        t = (d - 1) // 2
        curves[str(d)] = [
            float(sum(math.comb(d, k) * (p ** k) * ((1 - p) ** (d - k)) for k in range(t + 1, d + 1)))
            for p in ps
        ]
    return {"p": ps.tolist(), "curves": curves}


_SURFACE_CACHE = {}


def surface_sweep(distances=(3, 5, 7), shots=1500):
    """Stim + PyMatching rotated surface code memory-Z Monte Carlo sweep with 1-sigma error bars."""
    key = (tuple(distances), int(shots))
    if key in _SURFACE_CACHE:
        return _SURFACE_CACHE[key]
    _load_qec_libs()
    if stim is None or pymatching is None:
        raise RuntimeError("stim and pymatching are required for surface code simulation.")
    ps = [0.002, 0.004, 0.006, 0.008, 0.010, 0.012, 0.015]
    curves, errors = {}, {}
    for d in distances:
        rates, errs = [], []
        for p in ps:
            circuit = stim.Circuit.generated(
                "surface_code:rotated_memory_z", rounds=d, distance=d,
                after_clifford_depolarization=p, after_reset_flip_probability=p,
                before_measure_flip_probability=p, before_round_data_depolarization=p,
            )
            dem = circuit.detector_error_model(decompose_errors=True)
            matcher = pymatching.Matching.from_detector_error_model(dem)
            sampler = circuit.compile_detector_sampler(seed=1009 + d * 131 + int(round(p * 100000)))
            det, obs = sampler.sample(shots=shots, separate_observables=True)
            pred = matcher.decode_batch(det)
            fails = int(np.sum(np.any(pred != obs, axis=1)))
            pl = fails / float(shots)
            se = math.sqrt(pl * (1.0 - pl) / float(shots)) if fails > 0 else 1.0 / float(shots + 1)
            rates.append(round(pl, 5))
            errs.append(round(se, 5))
        curves[f"d={d}"] = rates
        errors[f"d={d}"] = errs
    res = {
        "p": ps, "curves": curves, "errors": errors, "distances": list(distances),
        "shots": int(shots), "engine": "Stim + PyMatching (rotated_memory_z, circuit-level noise)",
    }
    _SURFACE_CACHE[key] = res
    return res


# ============================================================================
# 5. AIRBRUSH & GOOGIE 3D STUDIO FRONTEND (BENCH)
# ============================================================================
BENCH = r"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>QAP: Quantum Architectural Processor</title>
<link rel="icon" type="image/svg+xml" href="data:image/svg+xml,%3Csvg%20xmlns%3D%22http%3A%2F%2Fwww.w3.org%2F2000%2Fsvg%22%20viewBox%3D%22-48%20-48%20352%20352%22%3E%3Crect%20x%3D%22-48%22%20y%3D%22-48%22%20width%3D%22352%22%20height%3D%22352%22%20rx%3D%2248%22%20fill%3D%22%23141618%22%2F%3E%3Cpath%20fill%3D%22%23F4F4F1%22%20d%3D%22M60%2014h43v43h-43ZM106%2014h43v43h-43ZM152%2014h43v43h-43ZM14%2060h43v43h-43ZM198%2060h43v43h-43ZM14%20106h43v43h-43ZM198%20106h43v43h-43ZM14%20152h43v43h-43ZM152%20152h43v43h-43ZM60%20198h43v43h-43ZM106%20198h43v43h-43Z%22%2F%3E%3Cpath%20fill%3D%22%23E0591F%22%20d%3D%22M207%20193L232%20205V234L207%20246Z%22%2F%3E%3C%2Fsvg%3E">
<style>
*{box-sizing:border-box}
/* ================= AIRBRUSH & GOOGIE THEME TOKENS =================
   Five Space-Age Googie & metallic-lacquer airbrush themes (3 dark, 2 vibrant).
   Selector contract: every var consumed by inline JS is preserved. */
:root{
  --mono:"JetBrains Mono","Cascadia Code","Fira Code",ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;
  --display:"Futura","Century Gothic","Avant Garde","Trebuchet MS","Segoe UI",sans-serif;
  --serif:var(--display);
  /* NOIR CHROME (Default Dark) - Solid black, #A2AAAD brushed alloy + #E0591F QAP orange */
  --bg:#000000;--canvas:#070809;--panel:#0D0E10;--panel2:#16181B;--border:#636A6E;--ink-frame:#A2AAAD;
  --text:#F4F4F1;--muted:#A2AAAD;--accent:#E0591F;--accent-bg:#2E1206;--accent-fg:#000000;--accent-link:#FF8552;
  --wire:#52585C;--chip-cell:#E0591F;--good:#34D399;--warn:#FBBF24;--bad:#FB7185;--ent:#D0D6D9;--ent-fg:#000000;
  --kintsugi:#E0591F;--hanko:#FB7185;--via:#E0591F;
  --chart-bg:#050607;--chart-axis:#636A6E;--chart-text:#F4F4F1;--chart-sub:#A2AAAD;
  --code:#000000;--code-fg:#F4F4F1;
  --chrome:rgba(162,170,173,.28);
  --air1:rgba(224,89,31,.18);--air2:rgba(162,170,173,.14);--air3:rgba(162,170,173,.07);
  --shadow:0 10px 28px rgba(0,0,0,.78),0 2px 0 var(--ink-frame);
  --shadow-sm:0 4px 12px rgba(0,0,0,.62),0 1px 0 var(--ink-frame);
  --ent-grad:linear-gradient(90deg,#A2AAAD,#F4F4F1,#E0591F,#A2AAAD);
  --m1:#E0591F;--m2:#A2AAAD;--m3:#F4F4F1;--m4:#636A6E;
  --r-googie:18px 6px 18px 6px;--r-btn:14px 5px 14px 5px;
  color-scheme:dark;
}
/* ALLOY LIGHT (Default Light) - #A2AAAD brushed alloy, solid black ink + #E0591F QAP orange */
body[data-theme="chrome"]{
  --bg:#A2AAAD;--canvas:#A2AAAD;--panel:#F2F4F5;--panel2:#DCE0E2;--border:#4B5256;--ink-frame:#000000;
  --text:#000000;--muted:#262A2C;--accent:#E0591F;--accent-bg:#F7DDD1;--accent-fg:#000000;--accent-link:#993207;
  --wire:#4B5256;--chip-cell:#000000;--good:#116B43;--warn:#8A4F00;--bad:#B51F1F;--ent:#141618;--ent-fg:#F4F4F1;
  --kintsugi:#993207;--hanko:#B51F1F;--via:#993207;
  --chart-bg:#F7F8F9;--chart-axis:#4B5256;--chart-text:#000000;--chart-sub:#262A2C;
  --code:#000000;--code-fg:#F4F4F1;
  --chrome:rgba(255,255,255,.85);
  --air1:rgba(224,89,31,.16);--air2:rgba(255,255,255,.32);--air3:rgba(0,0,0,.06);
  --shadow:0 8px 22px rgba(0,0,0,.20),0 2px 0 #000000;
  --shadow-sm:0 3px 10px rgba(0,0,0,.16),0 1px 0 #000000;
  --ent-grad:linear-gradient(90deg,#000000,#4B5256,#E0591F,#000000);
  --m1:#E0591F;--m2:#000000;--m3:#A2AAAD;--m4:#4B5256;
  color-scheme:light;
}
/* STARLITE (Dark Vibrant) - Cosmic plum lacquer, hot flamingo coral + electric lime */
body[data-theme="starlite"]{
  --bg:#120A1E;--canvas:#170D28;--panel:#1B1030;--panel2:#251740;--border:#48306E;--ink-frame:#8A66BF;
  --text:#FAF2FF;--muted:#C8B3E6;--accent:#FF4D8D;--accent-bg:#40142A;--accent-fg:#120309;--accent-link:#FF94BA;
  --wire:#4A3173;--chip-cell:#8B4CE0;--good:#4ADE80;--warn:#FCD34D;--bad:#FF6B8B;--ent:#A8F03C;--ent-fg:#0D1A02;
  --kintsugi:#FCD34D;--hanko:#FF6B8B;--via:#F59E0B;
  --chart-bg:#140B24;--chart-axis:#6C4D9C;--chart-text:#FAF2FF;--chart-sub:#C8B3E6;
  --code:#0D0717;--code-fg:#EFE3FF;
  --chrome:rgba(255,230,255,.17);
  --air1:rgba(255,77,141,.18);--air2:rgba(168,240,60,.12);--air3:rgba(138,102,191,.16);
  --shadow:0 10px 28px rgba(7,2,16,.62),0 2px 0 var(--ink-frame);
  --shadow-sm:0 4px 12px rgba(7,2,16,.48),0 1px 0 var(--ink-frame);
  --ent-grad:linear-gradient(90deg,#70B81C,#A8F03C,#FF4D8D,#A8F03C);
  --m1:#FF4D8D;--m2:#A8F03C;--m3:#FCD34D;--m4:#8A66BF;
  color-scheme:dark;
}
/* CRYO SCOPE (Dark Vibrant) - Cryostat obsidian jade, phosphor mint + golden amber */
body[data-theme="oscillo"]{
  --bg:#05120F;--canvas:#071A16;--panel:#0A1F1B;--panel2:#102B26;--border:#24544A;--ink-frame:#499686;
  --text:#E6FFF7;--muted:#9AD6C5;--accent:#28F0B4;--accent-bg:#0B3328;--accent-fg:#031A12;--accent-link:#6BFFCF;
  --wire:#23574C;--chip-cell:#14B88A;--good:#34F5B8;--warn:#FFD15C;--bad:#FF7A90;--ent:#FFC83D;--ent-fg:#1C1300;
  --kintsugi:#FFD15C;--hanko:#FF7A90;--via:#F5B731;
  --chart-bg:#061713;--chart-axis:#397D6E;--chart-text:#E6FFF7;--chart-sub:#9AD6C5;
  --code:#030D0B;--code-fg:#CCFFEF;
  --chrome:rgba(180,255,235,.16);
  --air1:rgba(40,240,180,.16);--air2:rgba(255,200,61,.12);--air3:rgba(73,150,134,.14);
  --shadow:0 10px 26px rgba(1,10,8,.62),0 2px 0 var(--ink-frame);
  --shadow-sm:0 4px 12px rgba(1,10,8,.48),0 1px 0 var(--ink-frame);
  --ent-grad:linear-gradient(90deg,#D99A0F,#FFC83D,#28F0B4,#FFC83D);
  --m1:#28F0B4;--m2:#FFC83D;--m3:#499686;--m4:#34F5B8;
  color-scheme:dark;
}
/* GOOGIE AQUA (Vibrant Light) - Retro Space-Age lagoon turquoise, vermilion rocket + deep teal */
body[data-theme="miami"]{
  --bg:#E4FAF7;--canvas:#D4F3EE;--panel:#F7FFFE;--panel2:#D8F2EE;--border:#79B5AE;--ink-frame:#124249;
  --text:#0B2429;--muted:#29545C;--accent:#BE3306;--accent-bg:#FFE1D4;--accent-fg:#FFFFFF;--accent-link:#A82D05;
  --wire:#6DA8A1;--chip-cell:#006B75;--good:#116B43;--warn:#8A5200;--bad:#B82424;--ent:#006B75;--ent-fg:#FFFFFF;
  --kintsugi:#A36200;--hanko:#B82424;--via:#9E5E00;
  --chart-bg:#EFFDFB;--chart-axis:#4E8782;--chart-text:#0B2429;--chart-sub:#29545C;
  --code:#0B2026;--code-fg:#DCFAF6;
  --chrome:rgba(255,255,255,.78);
  --air1:rgba(255,106,43,.15);--air2:rgba(0,180,175,.18);--air3:rgba(18,66,73,.07);
  --shadow:0 8px 22px rgba(11,36,41,.14),0 2px 0 var(--ink-frame);
  --shadow-sm:0 3px 10px rgba(11,36,41,.12),0 1px 0 var(--ink-frame);
  --ent-grad:linear-gradient(90deg,#00555E,#008996,#1DB5B0,#BE3306,#008996);
  --m1:#BE3306;--m2:#006B75;--m3:#116B43;--m4:#8A5200;
  color-scheme:light;
}
/* SUNBURST (Vibrant Light) - Palm Springs apricot gold, atomic cherry + cobalt */
body[data-theme="sunburst"]{
  --bg:#FFF3DA;--canvas:#FAE7C0;--panel:#FFFDF7;--panel2:#F8E5BF;--border:#C9A46B;--ink-frame:#3A2212;
  --text:#21130A;--muted:#5E3F2B;--accent:#C4271B;--accent-bg:#FFDCD7;--accent-fg:#FFFFFF;--accent-link:#9E1C12;
  --wire:#B89259;--chip-cell:#144FB5;--good:#1B6B3A;--warn:#8A4F00;--bad:#B51F1F;--ent:#144FB5;--ent-fg:#FFFFFF;
  --kintsugi:#9A5B00;--hanko:#B51F1F;--via:#9A5B00;
  --chart-bg:#FFF9EB;--chart-axis:#8F6D40;--chart-text:#21130A;--chart-sub:#5E3F2B;
  --code:#1D120C;--code-fg:#FCEFD8;
  --chrome:rgba(255,255,255,.82);
  --air1:rgba(244,120,40,.18);--air2:rgba(20,79,181,.12);--air3:rgba(196,39,27,.10);
  --shadow:0 8px 22px rgba(58,34,18,.15),0 2px 0 var(--ink-frame);
  --shadow-sm:0 3px 10px rgba(58,34,18,.12),0 1px 0 var(--ink-frame);
  --ent-grad:linear-gradient(90deg,#0E3A8A,#144FB5,#3B82F6,#C4271B,#144FB5);
  --m1:#C4271B;--m2:#144FB5;--m3:#1B6B3A;--m4:#8A4F00;
  color-scheme:light;
}

/* ================= AIRBRUSH BASE & ATMOSPHERE ================= */
body{margin:0;height:100vh;overflow:hidden;font:12.5px/1.5 var(--mono);color:var(--text);background:var(--bg);
  background-image:
    radial-gradient(ellipse 68% 55% at 14% 10%,var(--air1),transparent 65%),
    radial-gradient(ellipse 60% 52% at 88% 86%,var(--air2),transparent 62%),
    radial-gradient(ellipse 42% 38% at 54% 48%,var(--air3),transparent 70%)}
::selection{background:var(--accent);color:var(--accent-fg)}
*{scrollbar-width:thin;scrollbar-color:var(--ink-frame) var(--panel2)}
::-webkit-scrollbar{width:10px;height:10px}
::-webkit-scrollbar-track{background:var(--panel2)}
::-webkit-scrollbar-thumb{background:var(--ink-frame);border-radius:999px;border:2px solid var(--panel2)}
::-webkit-scrollbar-thumb:hover{background:var(--accent)}
.skip-link{position:absolute;left:-9999px;top:8px;z-index:200;background:var(--accent);color:var(--accent-fg);padding:8px 14px;border-radius:var(--r-btn);font-weight:800;text-decoration:none;border:2px solid var(--ink-frame);box-shadow:var(--shadow-sm)}
.skip-link:focus{left:8px}

/* ================= GOOGIE CONSOLE HEADER ================= */
header{height:54px;display:flex;gap:10px;align-items:center;padding:5px 16px 0;
  background:linear-gradient(180deg,color-mix(in srgb,var(--panel2) 48%,var(--panel)),var(--panel));
  border-bottom:2px solid var(--ink-frame);box-shadow:inset 0 1px 0 var(--chrome),0 4px 16px rgba(0,0,0,.18);
  position:relative;z-index:40}
header::before{content:"";position:absolute;top:0;left:0;right:0;height:4px;
  background:linear-gradient(90deg,var(--m1) 0%,var(--m2) 34%,var(--m3) 68%,var(--m1) 100%)}
.brand{display:flex;align-items:center;gap:10px;white-space:nowrap;color:var(--text)}
.brand-logo{width:36px;height:36px;flex:0 0 36px;display:block;filter:drop-shadow(0 2px 5px color-mix(in srgb,var(--accent) 32%,transparent))}
.brand-text{display:flex;flex-direction:column;line-height:1.05}
.brand-wordmark{height:18px;width:auto;display:block;margin-bottom:2px}
.brand-sub{font-size:9px;font-weight:700;letter-spacing:1.8px;text-transform:uppercase;color:var(--muted)}
.tabs{display:flex;gap:4px;background:var(--panel2);padding:4px;border-radius:999px;border:1.5px solid var(--ink-frame);box-shadow:inset 0 1px 3px rgba(0,0,0,.22)}
.tabs button{border:1.5px solid transparent;background:transparent;padding:4px 12px;border-radius:999px;font-family:var(--display);font-weight:800;font-size:11px;letter-spacing:.9px;color:var(--muted);white-space:nowrap;text-transform:uppercase;box-shadow:none}
.tabs button.on{background:linear-gradient(135deg,var(--accent),color-mix(in srgb,var(--accent) 76%,var(--m3)));color:var(--accent-fg);border-color:var(--ink-frame);box-shadow:inset 0 1px 0 var(--chrome),0 2px 10px color-mix(in srgb,var(--accent) 40%,transparent)}
.tabs button:hover:not(.on){color:var(--text);transform:none;box-shadow:none;background:color-mix(in srgb,var(--accent) 10%,transparent)}
#msg{font-size:11.5px;color:var(--muted);margin-right:auto;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;padding:0 6px}
#msg::before{content:"* ";color:var(--accent);font-weight:800}

/* ================= AIRBRUSH LACQUER CONTROLS ================= */
button,select{font:700 11px var(--mono);text-transform:uppercase;letter-spacing:.6px;color:var(--text);
  background:linear-gradient(180deg,color-mix(in srgb,var(--panel2) 85%,var(--panel)),var(--panel2));
  border:1.5px solid var(--ink-frame);border-radius:var(--r-btn);padding:5px 11px;cursor:pointer;
  box-shadow:inset 0 1px 0 var(--chrome);
  transition:transform .12s cubic-bezier(.22,1,.36,1),box-shadow .12s ease,border-color .12s ease,background-color .12s ease}
button:hover:not(:disabled),select:hover{transform:translateY(-1px);border-color:var(--accent);box-shadow:inset 0 1px 0 var(--chrome),var(--shadow-sm)}
button:active:not(:disabled),select:active{transform:translateY(0);box-shadow:inset 0 2px 4px rgba(0,0,0,.22)}
button.primary{background:linear-gradient(135deg,var(--accent),color-mix(in srgb,var(--accent) 78%,var(--m3)));color:var(--accent-fg);font-weight:800;border-color:var(--ink-frame);box-shadow:inset 0 1px 0 var(--chrome),0 3px 12px color-mix(in srgb,var(--accent) 34%,transparent)}
button.primary:hover:not(:disabled){box-shadow:inset 0 1px 0 var(--chrome),0 5px 16px color-mix(in srgb,var(--accent) 48%,transparent)}
button.warn-btn{background:var(--bad);color:#fff;font-weight:800}
button:disabled,select:disabled{cursor:not-allowed;opacity:.45;transform:none;box-shadow:none}
button.on-pill{background:var(--accent-bg);border-color:var(--accent);color:var(--accent);font-weight:800}
:focus-visible{outline:3px solid var(--accent);outline-offset:2px}
.badge{display:inline-block;padding:2px 9px;border-radius:999px;font-size:10px;font-weight:800;letter-spacing:.6px;text-transform:uppercase;background:var(--accent-bg);color:var(--accent);border:1.5px solid color-mix(in srgb,var(--accent) 48%,var(--border))}

@keyframes coachPulse{0%{box-shadow:0 0 0 0 color-mix(in srgb,var(--accent) 60%,transparent)}70%{box-shadow:0 0 0 10px color-mix(in srgb,var(--accent) 0%,transparent)}100%{box-shadow:0 0 0 0 color-mix(in srgb,var(--accent) 0%,transparent)}}
.coach-target{animation:coachPulse 1.2s ease-out 2;box-shadow:0 0 0 2.5px var(--accent);border-color:var(--accent)!important;position:relative;z-index:25}

/* ===== MODE 1: 3D CHIP STUDIO ===== */
#benchMode{position:fixed;inset:54px 0 0 0;display:grid;grid-template-columns:244px 1fr 290px;grid-template-rows:1fr 138px}

#leftDock{grid-column:1;grid-row:1/3;background:linear-gradient(180deg,var(--panel),color-mix(in srgb,var(--panel2) 45%,var(--panel)));border-right:2px solid var(--ink-frame);display:flex;flex-direction:column;overflow:auto;padding:12px;gap:12px;z-index:20}
.secTitle{font-family:var(--display);font-size:10.5px;font-weight:800;text-transform:uppercase;letter-spacing:1.6px;color:var(--muted);margin:0 0 8px;display:flex;justify-content:space-between;align-items:center;border-bottom:1.5px solid var(--border);padding-bottom:5px}
.secTitle>span:first-child::before{content:"+";color:var(--accent);margin-right:6px;font-weight:900}

.partGrid{display:grid;grid-template-columns:1fr 1fr;gap:8px}
.partCard{display:flex;flex-direction:column;align-items:center;justify-content:center;gap:4px;padding:10px 6px;border-radius:var(--r-btn);background:linear-gradient(160deg,color-mix(in srgb,var(--panel2) 78%,var(--panel)),var(--panel2));border:1.5px solid var(--border);font-weight:800;font-size:11px;cursor:grab;text-align:center;text-transform:none;letter-spacing:0;box-shadow:inset 0 1px 0 var(--chrome)}
.partCard.on{border-color:var(--accent);background:var(--accent-bg);color:var(--accent);box-shadow:inset 0 1px 0 var(--chrome),0 4px 12px color-mix(in srgb,var(--accent) 26%,transparent)}
.partCard svg{width:26px;height:26px;display:block}
.partCard small{font-weight:500;font-size:10.5px;color:var(--muted);text-transform:none;letter-spacing:0}
.partCard.on small{color:var(--accent)}

.quickRow{display:grid;grid-template-columns:1fr 1fr;gap:7px;margin-top:8px}
.quickBtn{font-size:10.5px;font-weight:800;padding:6px 6px;border-radius:var(--r-btn);background:color-mix(in srgb,var(--ent) 14%,var(--panel2));color:var(--text)}
.toolTip{font-size:11px;color:var(--muted);padding:2px 2px 0;line-height:1.45}
.presetRow{display:grid;grid-template-columns:1fr 1fr;gap:6px}
.presetRow select{width:100%;padding:4px 6px;font-size:11px}

.layerStack{display:flex;flex-direction:column;gap:6px}
.layerRow{display:grid;grid-template-columns:14px 1fr auto auto auto;align-items:center;gap:7px;padding:7px 8px;border-radius:12px 4px 12px 4px;background:var(--panel2);border:1.5px solid var(--border);cursor:pointer;transition:.12s}
.layerRow:hover{border-color:var(--ink-frame)}
.layerRow.active{border-color:var(--accent);background:color-mix(in srgb,var(--accent) 12%,var(--panel2));box-shadow:inset 4px 0 0 var(--accent)}
.layerRow.hidden{opacity:.4}
.layerSwatch{width:14px;height:14px;border-radius:50%;border:1.5px solid var(--ink-frame)}
.layerName{font-weight:800;font-size:11px;line-height:1.15}
.layerName small{display:block;font-weight:500;font-size:10.5px;color:var(--muted)}
.layerCount{font:700 10.5px var(--mono);color:var(--muted);background:var(--panel);border:1.5px solid var(--border);padding:1px 6px;border-radius:999px}
.eyeBtn{border:0;background:transparent;padding:2px 5px;font-size:10.5px;font-weight:800;color:var(--muted);text-transform:uppercase;box-shadow:none}
button.eyeBtn:hover{transform:none;box-shadow:none;color:var(--accent);border:0}
.delLayerBtn{border:0;background:transparent;color:var(--muted);padding:1px 5px;font-size:14px;opacity:.7;box-shadow:none}
button.delLayerBtn:hover{transform:none;box-shadow:none;color:var(--bad);opacity:1;border:0}

.viaBox{background:var(--panel2);border:1.5px solid var(--ink-frame);border-radius:var(--r-googie);padding:10px;display:flex;flex-direction:column;gap:7px}
.viaBox label{display:flex;justify-content:space-between;align-items:center;font-size:11px;font-weight:700;gap:6px}
.viaBox select{padding:3px 6px;font-size:11px;max-width:140px}

/* Center 3D Workplane with Airbrush Radial Mist */
#canvasWrap{grid-column:2;grid-row:1;position:relative;overflow:hidden;background:var(--canvas);
  background-image:
    radial-gradient(ellipse 65% 58% at 50% 42%,var(--air2),transparent 66%),
    radial-gradient(ellipse 52% 44% at 18% 82%,var(--air1),transparent 64%),
    radial-gradient(color-mix(in srgb,var(--ink-frame) 20%,transparent) 1.2px,transparent 1.2px);
  background-size:100% 100%,100% 100%,24px 24px;
  outline:2px solid var(--ink-frame);outline-offset:-2px}
#view{position:absolute;inset:0;touch-action:none}
/* Single frosted glass HUD surface (antislop R-10 budget: 1) */
#entBanner{position:absolute;left:12px;right:12px;top:10px;z-index:18;background:color-mix(in srgb,var(--panel) 88%,transparent);backdrop-filter:blur(10px);border:2px solid var(--ent);border-radius:var(--r-googie);padding:8px 14px;display:flex;flex-direction:column;gap:6px;box-shadow:inset 0 1px 0 var(--chrome),0 6px 20px color-mix(in srgb,var(--ent) 22%,transparent)}
#entBanner.active{box-shadow:inset 0 1px 0 var(--chrome),0 8px 24px color-mix(in srgb,var(--ent) 38%,transparent)}
.entTopRow{display:flex;align-items:center;gap:8px;flex-wrap:wrap;font-size:11.5px;font-weight:800}
#entBanner .eDot{width:9px;height:9px;border-radius:50%;background:var(--ent);box-shadow:0 0 8px color-mix(in srgb,var(--ent) 65%,transparent);flex:0 0 9px}
.entBarTrack{height:11px;width:100%;border-radius:999px;background:color-mix(in srgb,var(--ent) 12%,var(--panel2));border:1.5px solid color-mix(in srgb,var(--ent) 38%,var(--border));overflow:hidden}
@keyframes entGlow{0%{background-position:0% 50%}100%{background-position:200% 50%}}
.entBarFill{height:100%;width:0%;border-radius:999px;background:var(--ent-grad);background-size:200% 100%;transition:width .3s ease}
.entBarFill.live{animation:entGlow 2.4s linear infinite}
.bellBadge{background:var(--ent);color:var(--ent-fg);border:1.5px solid var(--ink-frame);padding:1px 9px;border-radius:999px;font:800 10px var(--mono);text-transform:uppercase;letter-spacing:.6px}
.entPairChip{font:800 10.5px var(--mono);padding:1px 8px;border-radius:999px;background:color-mix(in srgb,var(--ent) 16%,var(--panel2));color:var(--ent);border:1.5px solid color-mix(in srgb,var(--ent) 45%,transparent)}
#topStrip{position:absolute;left:50%;transform:translateX(-50%);top:72px;display:flex;gap:7px;align-items:center;pointer-events:none;z-index:15;max-width:calc(100% - 24px)}
#topStrip>*{pointer-events:auto}
.pill{background:linear-gradient(180deg,color-mix(in srgb,var(--panel2) 45%,var(--panel)),var(--panel));border:1.5px solid var(--ink-frame);border-radius:999px;padding:5px 12px;display:flex;align-items:center;gap:7px;box-shadow:inset 0 1px 0 var(--chrome),var(--shadow-sm)}
.pillSep{width:1.5px;height:16px;background:var(--border);margin:0 2px;border-radius:2px}
#matBadge{font:800 11px var(--mono);color:var(--accent);cursor:pointer;text-transform:uppercase;letter-spacing:.3px}
.pDisk{width:18px;height:18px;flex:0 0 18px;vertical-align:middle}

#viewCube{position:absolute;right:12px;bottom:8px;z-index:15}
.cubeBox{background:var(--panel);border:1.5px solid var(--ink-frame);border-radius:999px;padding:3px 6px;box-shadow:inset 0 1px 0 var(--chrome),var(--shadow-sm);display:flex;align-items:center;gap:3px}
.cubeBox button{border:1.5px solid transparent;background:transparent;padding:3px 9px;font-size:11px;font-weight:800;border-radius:999px;color:var(--muted);text-transform:uppercase;box-shadow:none}
.cubeBox button:hover{color:var(--text);transform:none;box-shadow:none}
.cubeBox button.on{background:var(--accent);color:var(--accent-fg)}

#coachCard{position:absolute;left:12px;bottom:44px;width:324px;max-width:calc(100% - 24px);z-index:22;background:var(--panel);border:2px solid var(--ink-frame);border-radius:var(--r-googie);padding:13px 15px;box-shadow:inset 0 1px 0 var(--chrome),var(--shadow)}
#coachCard .cTop{display:flex;justify-content:space-between;align-items:center;gap:6px;margin-bottom:7px}
#coachCard .cTitle{font-family:var(--display);font-weight:800;font-size:12.5px;color:var(--accent);text-transform:uppercase;letter-spacing:1px}
#coachCard .cSteps{display:flex;gap:4px;margin-bottom:8px}
#coachCard .cSteps i{flex:1;height:6px;border-radius:999px;background:var(--border);display:block}
#coachCard .cSteps i.done{background:var(--good)}
#coachCard .cSteps i.cur{background:var(--accent)}
#coachCard .cBody{font-size:11.5px;line-height:1.5;margin-bottom:8px}
#coachCard .cWhy{font-size:11px;color:var(--muted);background:var(--panel2);border:1.5px dashed var(--border);border-radius:10px;padding:7px 9px;margin-bottom:8px}
#coachCard .cAct{display:flex;gap:7px;align-items:center;flex-wrap:wrap}

#floatInsp{position:absolute;right:12px;top:114px;width:220px;z-index:16;background:var(--panel);border:2px solid var(--ink-frame);border-radius:var(--r-googie);padding:11px;box-shadow:inset 0 1px 0 var(--chrome),var(--shadow);display:none}
#floatInsp h3{margin:0 0 7px;font-family:var(--display);font-size:11px;display:flex;justify-content:space-between;align-items:center;text-transform:uppercase;letter-spacing:1px}
#floatInsp .fRow{display:flex;justify-content:space-between;font-size:11px;padding:3px 0;border-bottom:1px dashed var(--border)}
#floatInsp .fRow b{font-family:var(--mono);font-variant-numeric:tabular-nums}

#legendStrip{position:absolute;left:12px;bottom:8px;display:flex;gap:10px;align-items:center;flex-wrap:wrap;background:var(--panel);border:1.5px solid var(--ink-frame);border-radius:999px;padding:5px 13px;font-size:10.5px;color:var(--muted);z-index:15;box-shadow:inset 0 1px 0 var(--chrome),var(--shadow-sm)}
.legItem{display:flex;align-items:center;gap:5px;font-weight:700}
.legDot{width:10px;height:10px;border-radius:50%;border:1.5px solid var(--ink-frame)}

/* Right Dock */
#rightDock{grid-column:3;grid-row:1/3;background:linear-gradient(180deg,var(--panel),color-mix(in srgb,var(--panel2) 45%,var(--panel)));border-left:2px solid var(--ink-frame);display:flex;flex-direction:column;overflow:auto;padding:12px;gap:12px;z-index:20}
.kpis{display:grid;grid-template-columns:repeat(4,1fr);gap:0;background:var(--panel2);border:1.5px solid var(--ink-frame);border-radius:var(--r-btn);overflow:hidden;box-shadow:inset 0 1px 0 var(--chrome)}
.kpi{padding:7px 4px;text-align:center;cursor:help;border-right:1.5px solid var(--border)}
.kpi:last-child{border-right:0}
.kpi:hover{background:var(--accent-bg)}
.kpi small{display:block;font-size:9px;font-weight:800;color:var(--muted);text-transform:uppercase;letter-spacing:.6px}
.kpi b{font-size:12.5px;font-family:var(--mono);font-variant-numeric:tabular-nums;font-weight:800}
.ketBox{font:700 11.5px var(--mono);background:var(--code);color:var(--code-fg);border:1.5px solid var(--ink-frame);border-left:5px solid var(--ent);border-radius:12px 4px 12px 4px;padding:7px 9px;margin-top:8px;word-break:break-word}
.row{display:grid;grid-template-columns:auto 1fr 42px;gap:6px;align-items:center;font:700 11px var(--mono);margin:3px 0}
.barwrap{background:var(--panel2);border:1.5px solid var(--border);height:10px;border-radius:999px;overflow:hidden;position:relative}
.barwrap i{display:block;height:100%;border-radius:999px}
.barwrap b{position:absolute;top:0;bottom:0;width:2px;background:var(--text);opacity:.7}
.entGrid{display:grid;gap:3px;margin-top:5px}
.entCell{aspect-ratio:1;border-radius:8px 3px 8px 3px;display:grid;place-items:center;font:800 10.5px var(--mono);color:#fff}
.gateGroupLabel{font-family:var(--display);font-size:10px;font-weight:800;color:var(--muted);margin:7px 0 4px;text-transform:uppercase;letter-spacing:1.4px}
.gateGroupLabel::before{content:"+";color:var(--accent);margin-right:5px}
.gateGrid{display:grid;grid-template-columns:repeat(4,1fr);gap:6px}
.gateGrid button{padding:8px 2px;font-size:11.5px;font-weight:800;border-radius:11px 4px 11px 4px;border:1.5px solid var(--border);border-left:5px solid var(--gc,var(--accent));background:var(--panel2);cursor:grab;text-transform:none;letter-spacing:0}
.gateGrid button:hover{transform:translateY(-1px);border-color:var(--ink-frame);box-shadow:var(--shadow-sm)}
.gateGrid button.on{border-color:var(--accent);background:var(--accent-bg);color:var(--accent)}
.gateGrid button.ent-gate{background:color-mix(in srgb,var(--ent) 14%,var(--panel2));border-color:color-mix(in srgb,var(--ent) 48%,var(--ink-frame))}
.ctrl{display:flex;flex-direction:column;gap:5px;font-size:11px}
.ctrl label{display:flex;justify-content:space-between;align-items:center;gap:6px;font-weight:700}
.ctrl label b{font-family:var(--mono);font-variant-numeric:tabular-nums;color:var(--accent)}
input[type=range]{accent-color:var(--accent);cursor:pointer}
.ctrl input[type=range]{width:100%}
pre{font-size:11px;white-space:pre-wrap;background:var(--code);color:var(--code-fg);padding:8px 10px;border-radius:12px 4px 12px 4px;border:1.5px solid var(--ink-frame);max-height:120px;overflow:auto;margin:5px 0 0;font-family:var(--mono)}

/* Bottom Circuit Timeline */
#wiresWrap{grid-column:2;grid-row:2;background:var(--panel);border-top:2px solid var(--ink-frame);display:flex;flex-direction:column;overflow:hidden;z-index:15}
#wiresHead{display:flex;justify-content:space-between;align-items:center;padding:6px 12px;border-bottom:1.5px solid var(--border);font-size:10.5px;color:var(--muted);background:var(--panel2);text-transform:uppercase;letter-spacing:.9px}
#wiresHead b{font-family:var(--display);font-weight:800}
#wiresHead b::before{content:"+";color:var(--accent);margin-right:5px}
#wires{flex:1;overflow:auto;padding:8px 12px}
.wire{display:flex;align-items:center;margin-bottom:3px}
.wire span{width:58px;flex:none;font:800 11.5px var(--mono);color:var(--muted);display:flex;align-items:center;gap:4px}
.wire span i{width:9px;height:9px;border-radius:50%;display:inline-block;border:1.5px solid var(--ink-frame)}
button.cell{width:40px;height:27px;flex:none;border:1.5px solid transparent;border-radius:10px 4px 10px 4px;padding:0;background:linear-gradient(var(--wire),var(--wire)) center/100% 2.5px no-repeat;font-size:11.5px;font-weight:800;text-transform:none;letter-spacing:0;box-shadow:none}
button.cell:hover{transform:none;box-shadow:none;border-color:transparent;background:linear-gradient(var(--accent),var(--accent)) center/100% 2.5px no-repeat}
button.cell.full{background:var(--chip-cell);color:#fff;border-color:var(--panel);box-shadow:0 2px 6px rgba(0,0,0,.28)}
button.cell.active{outline:3px solid var(--ent);outline-offset:1px}
button.cell.pending{outline:2.5px dashed var(--warn);outline-offset:1px;background:color-mix(in srgb,var(--warn) 25%,transparent)}
body[data-theme="oscillo"] button.cell.full{color:#031A12;border-color:#05120F}
body[data-theme="jetage"] button.cell.full{color:#000000;border-color:#000000}

/* ===== MODE 2, 3, 4: MATERIALS, READOUT & CODE LAB ===== */
#matMode,#vnaMode{position:fixed;inset:54px 0 0 0;display:none;grid-template-columns:340px 1fr 340px;gap:12px;padding:12px;overflow:auto;background:transparent}
#labMode{position:fixed;inset:54px 0 0 0;display:none;grid-template-columns:410px 1fr;background:transparent}
#labSide{padding:14px;overflow:auto;border-right:2px solid var(--ink-frame);background:var(--panel);display:flex;flex-direction:column;gap:9px}
#labSrc{width:100%;height:195px;background:var(--code);color:var(--code-fg);border:1.5px solid var(--ink-frame);border-radius:var(--r-googie);padding:10px;font:12px/1.5 var(--mono);resize:vertical}
#labMain{position:relative;overflow:hidden;background:var(--canvas);
  background-image:
    radial-gradient(ellipse 64% 54% at 52% 45%,var(--air2),transparent 65%),
    radial-gradient(color-mix(in srgb,var(--ink-frame) 18%,transparent) 1.2px,transparent 1.2px);
  background-size:100% 100%,24px 24px}
#labView{position:absolute;inset:0;touch-action:none}
#labOverlay{position:absolute;left:12px;right:12px;top:12px;z-index:10;display:flex;gap:6px;flex-wrap:wrap;align-items:center;justify-content:space-between;pointer-events:none}
#labOverlay>*{pointer-events:auto}
.lab-bs{max-width:128px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;cursor:pointer}

.card{background:linear-gradient(180deg,color-mix(in srgb,var(--panel2) 32%,var(--panel)),var(--panel));border:2px solid var(--ink-frame);border-radius:var(--r-googie);padding:14px;display:flex;flex-direction:column;gap:10px;overflow:auto;box-shadow:inset 0 1px 0 var(--chrome),var(--shadow)}
.card h2{margin:0;font-family:var(--display);font-weight:800;font-size:13.5px;letter-spacing:1px;text-transform:uppercase;display:flex;justify-content:space-between;align-items:center;gap:8px;border-bottom:1.5px solid var(--border);padding-bottom:8px}
.card h4{margin:6px 0 2px;font-family:var(--display);font-size:10px;font-weight:800;text-transform:uppercase;letter-spacing:1.4px;color:var(--muted)}
.card h4::before{content:"+";color:var(--accent);margin-right:5px}
.mgrid{display:grid;grid-template-columns:1fr 1fr;gap:6px}
.plainBox{font-size:11.5px;color:var(--text);background:var(--panel2);border:1.5px solid var(--border);border-left:5px solid var(--accent);border-radius:12px 4px 12px 4px;padding:8px 10px;line-height:1.5}
.warn{background:color-mix(in srgb,var(--warn) 14%,var(--panel));border:1.5px solid var(--warn);border-left:5px solid var(--warn);padding:7px 10px;border-radius:12px 4px 12px 4px;font-size:11.5px;font-weight:600}
.ok{background:color-mix(in srgb,var(--good) 14%,var(--panel));border:1.5px solid var(--good);border-left:5px solid var(--good);padding:7px 10px;border-radius:12px 4px 12px 4px;font-size:11.5px;font-weight:600}
svg.chart{width:100%;height:192px;background:var(--chart-bg);border:1.5px solid var(--ink-frame);border-radius:14px 5px 14px 5px}
svg.mask{width:100%;height:285px;background:#070E1A;border:1.5px solid var(--ink-frame);border-radius:14px 5px 14px 5px}
.cryoRow{display:grid;grid-template-columns:100px 58px 1fr 74px;gap:6px;align-items:center;font:700 11px var(--mono);font-variant-numeric:tabular-nums;padding:6px 0;border-bottom:1px dashed var(--border)}

#tip{position:fixed;z-index:120;max-width:295px;background:var(--panel);color:var(--text);border:2px solid var(--ink-frame);padding:10px 12px;border-radius:var(--r-googie);font-size:11.5px;line-height:1.5;pointer-events:none;display:none;box-shadow:inset 0 1px 0 var(--chrome),var(--shadow)}
#tip .tHead{font-family:var(--display);font-weight:800;font-size:11.5px;color:var(--accent);margin-bottom:3px;display:flex;justify-content:space-between;gap:8px;text-transform:uppercase;letter-spacing:.7px}
#tip .tTag{font-size:9.5px;font-weight:800;background:var(--accent-bg);color:var(--accent);padding:1px 7px;border-radius:999px;text-transform:uppercase;border:1.5px solid color-mix(in srgb,var(--accent) 45%,transparent)}
#tip .tWhy{margin-top:6px;padding-top:6px;border-top:1px dashed var(--border);font-size:11px;color:var(--muted)}

#guideModal,#entModal,#entWarnModal{position:fixed;inset:0;z-index:105;background:rgba(4,9,18,.72);display:none;place-items:center;padding:20px}
.modalBox{position:relative;width:min(1040px,95vw);max-height:88vh;background:var(--panel);border:2px solid var(--ink-frame);border-radius:22px 8px 22px 8px;padding:26px 20px 18px;overflow:auto;box-shadow:inset 0 1px 0 var(--chrome),0 20px 48px rgba(0,0,0,.55)}
.modalBox::before{content:"";position:absolute;top:0;left:0;right:0;height:5px;border-radius:20px 6px 0 0;background:linear-gradient(90deg,var(--m1) 0%,var(--m2) 38%,var(--m3) 72%,var(--m1) 100%)}
.gCards{display:grid;grid-template-columns:repeat(auto-fill,minmax(235px,1fr));gap:10px;margin-top:8px}
.gCard{border:1.5px solid var(--border);border-radius:14px 5px 14px 5px;padding:11px;background:var(--panel2);display:flex;flex-direction:column;gap:5px}
.gCard:hover{border-color:var(--accent)}
.gCard b{font-size:12px}
.gCard p{margin:0;font-size:11px;color:var(--muted);line-height:1.45}
.gSpecs{display:grid;grid-template-columns:1fr 1fr;gap:3px 8px;font:700 10.5px var(--mono);margin-top:4px;padding-top:6px;border-top:1.5px dashed var(--border)}
.gRow{display:flex;justify-content:space-between;gap:10px;align-items:center;padding:7px 8px;border-bottom:1px solid var(--border);border-radius:10px}
.gRow:hover{background:var(--panel2)}
.warnList{margin:8px 0;padding-left:18px;font-size:11.5px;line-height:1.55}
.warnList li{margin-bottom:4px}
.chkRow{display:flex;align-items:flex-start;gap:8px;font-size:11.5px;margin:7px 0;padding:7px 9px;background:var(--panel2);border:1.5px solid var(--border);border-radius:12px 4px 12px 4px;cursor:pointer}
.chkRow:hover{border-color:var(--accent)}

.est-tag{display:inline-block;font-size:10px;font-weight:800;color:var(--warn);margin-left:4px;text-transform:uppercase;letter-spacing:.5px}
/* Dark themes: tinted chips get high-contrast accent-link text */
body[data-theme="jetage"] button.on-pill,body[data-theme="jetage"] .badge,
body[data-theme="jetage"] .partCard.on,body[data-theme="jetage"] .partCard.on small,
body[data-theme="starlite"] button.on-pill,body[data-theme="starlite"] .badge,
body[data-theme="starlite"] .partCard.on,body[data-theme="starlite"] .partCard.on small,
body[data-theme="oscillo"] button.on-pill,body[data-theme="oscillo"] .badge,
body[data-theme="oscillo"] .partCard.on,body[data-theme="oscillo"] .partCard.on small,
body[data-theme="chrome"] button.on-pill,body[data-theme="chrome"] .badge,body[data-theme="chrome"] .partCard.on,body[data-theme="chrome"] .partCard.on small,body[data-theme="chrome"] #matBadge,body[data-theme="chrome"] .ctrl label b,body[data-theme="chrome"] #coachCard .cTitle,body[data-theme="chrome"] #tip .tHead,body[data-theme="chrome"] #tip .tTag,
body[data-theme="jetage"] #matBadge,body[data-theme="starlite"] #matBadge,body[data-theme="oscillo"] #matBadge{color:var(--accent-link)}
.exact-box{background:var(--panel2);border:1.5px solid var(--border);border-radius:12px 4px 12px 4px;padding:9px 10px;font-size:11.5px;line-height:1.5}
.exact-grid{display:grid;grid-template-columns:1.2fr 1fr 1fr .9fr;gap:4px 8px;font-family:var(--mono);font-size:11px;margin-top:5px}
.exact-grid .eh{font-weight:800;color:var(--muted);font-family:inherit;text-transform:uppercase;font-size:10px;letter-spacing:.8px}
@media(prefers-reduced-motion:reduce){
  *,*::before,*::after{animation-duration:.01ms!important;animation-iteration-count:1!important;transition-duration:.01ms!important;scroll-behavior:auto!important}
}
@media(max-width:1160px){#benchMode{grid-template-columns:224px 1fr 258px}#matMode,#vnaMode,#labMode{grid-template-columns:1fr}}
@media(max-width:768px){
  body{height:auto;min-height:100vh;overflow:auto}
  header{height:auto;flex-wrap:wrap;padding:6px 10px 6px;gap:6px}
  header button{min-height:44px}
  .tabs{order:3;width:100%;overflow-x:auto;justify-content:space-between}
  .tabs button{flex:1;min-height:44px;padding:8px;font-size:11px}
  #msg{order:4;width:100%;white-space:normal;padding:2px 0}
  #benchMode{position:static;display:flex;flex-direction:column;min-height:calc(100vh - 96px)}
  #canvasWrap{order:1;height:52vh;min-height:320px;width:100%}
  #wiresWrap{order:2;min-height:140px;max-height:220px}
  #rightDock{order:3;border-left:0;border-top:2px solid var(--ink-frame);overflow:visible}
  #leftDock{order:4;border-right:0;border-top:2px solid var(--ink-frame);overflow:visible}
  #matMode,#vnaMode,#labMode{position:static;min-height:calc(100vh - 96px);overflow:visible}
  #labMain{min-height:320px;height:48vh}
  #topStrip{top:auto;bottom:42px;left:8px;right:8px;transform:none;max-width:none;overflow-x:auto}
  #topStrip .pill{flex-wrap:wrap}
  #floatInsp{right:8px;left:8px;width:auto;top:auto;bottom:92px}
  select,input,textarea{font-size:16px!important}
}
</style></head><body data-theme="jetage" class="dark">
<a href="#mainWorkspace" class="skip-link">Skip to workspace</a>

<header role="banner">
  <div class="brand" title="QAP: Quantum Architectural Processor">
    <svg class="brand-logo" viewBox="-48 -48 352 352" aria-hidden="true">
      <rect x="-44" y="-44" width="344" height="344" rx="56" fill="var(--panel2)" stroke="var(--ink-frame)" stroke-width="14"/>
      <path fill="var(--text)" d="M60 14h43v43h-43ZM106 14h43v43h-43ZM152 14h43v43h-43ZM14 60h43v43h-43ZM198 60h43v43h-43ZM14 106h43v43h-43ZM198 106h43v43h-43ZM14 152h43v43h-43ZM152 152h43v43h-43ZM60 198h43v43h-43ZM106 198h43v43h-43Z"/>
      <path fill="var(--accent)" d="M207 193L232 205V234L207 246Z"/>
    </svg>
    <div class="brand-text">
      <svg class="brand-wordmark" viewBox="0 0 826 256" role="img" aria-label="QAP">
        <path fill="var(--text)" d="M60 14h43v43h-43ZM106 14h43v43h-43ZM152 14h43v43h-43ZM14 60h43v43h-43ZM198 60h43v43h-43ZM14 106h43v43h-43ZM198 106h43v43h-43ZM14 152h43v43h-43ZM152 152h43v43h-43ZM60 198h43v43h-43ZM106 198h43v43h-43ZM346 14h43v43h-43ZM392 14h43v43h-43ZM438 14h43v43h-43ZM300 60h43v43h-43ZM484 60h43v43h-43ZM300 106h43v43h-43ZM346 106h43v43h-43ZM392 106h43v43h-43ZM438 106h43v43h-43ZM484 106h43v43h-43ZM300 152h43v43h-43ZM484 152h43v43h-43ZM300 198h43v43h-43ZM484 198h43v43h-43ZM586 14h43v43h-43ZM632 14h43v43h-43ZM678 14h43v43h-43ZM724 14h43v43h-43ZM586 60h43v43h-43ZM770 60h43v43h-43ZM586 106h43v43h-43ZM632 106h43v43h-43ZM678 106h43v43h-43ZM724 106h43v43h-43ZM586 152h43v43h-43ZM586 198h43v43h-43Z"/>
        <path fill="var(--accent)" d="M207 193L232 205V234L207 246Z"/>
      </svg>
      <span class="brand-sub">Quantum Architectural Processor</span>
    </div>
  </div>
  <nav class="tabs" role="tablist" aria-label="Workspace modes">
    <button id="tabBench" type="button" role="tab" aria-selected="true" aria-controls="benchMode" class="on">3D Studio</button>
    <button id="tabMat" type="button" role="tab" aria-selected="false" aria-controls="matMode">Materials</button>
    <button id="tabVna" type="button" role="tab" aria-selected="false" aria-controls="vnaMode">Readout</button>
    <button id="tabLab" type="button" role="tab" aria-selected="false" aria-controls="labMode">Code Lab</button>
  </nav>
  <span id="msg" role="status" aria-live="polite"></span>
  <button id="coachToggle" type="button" aria-pressed="false" aria-label="Toggle interactive lessons">Lessons</button>
  <button id="learnBtn" type="button" aria-pressed="true" aria-label="Toggle hover help cards" class="on-pill">Help: ON</button>
  <button id="themeBtn" type="button" aria-label="Cycle color theme">Auto</button>
  <button id="undo" type="button" aria-label="Undo last action">Undo</button>
  <button id="clear" type="button" aria-label="Clear circuit gates">Clear</button>
</header>

<main id="mainWorkspace">
<!-- ==================== MODE 1: TINKERCAD 3D CHIP STUDIO ==================== -->
<section id="benchMode" role="tabpanel" aria-labelledby="tabBench">
  <aside id="leftDock">
    <div>
      <div class="secTitle"><span>Presets</span></div>
      <div class="presetRow">
        <select id="topo">
          <option value="">Chip...</option>
          <option value="pair">2Q Pair</option>
          <option value="sq4">4Q Square</option>
          <option value="via6">6Q 3D VIA</option>
          <option value="hex8">8Q Heavy-Hex</option>
          <option value="grid12">12Q Grid</option>
          <option value="stack16">16Q 4-Layer</option>
          <option value="hex20">20Q Dual-Tier</option>
          <option value="core24">24Q Core</option>
        </select>
        <select id="algo">
          <option value="">Circuit...</option>
          <option value="bell">Bell (2Q)</option>
          <option value="ghz4">GHZ-4</option>
          <option value="ghz10">GHZ-10</option>
          <option value="grover">Grover 2Q</option>
          <option value="qft3">QFT-3</option>
          <option value="superdense">Superdense</option>
        </select>
      </div>
    </div>

    <div>
      <div class="secTitle"><span>Tools</span><span style="font:12px monospace">1-4</span></div>
      <div class="partGrid">
        <button class="partCard on" data-t="select">
          <svg viewBox="0 0 36 36"><path d="M8 6l18 11-7 2 4 8-3 2-4-8-6 5z" fill="var(--accent)"/></svg>
          <span>Select / Wire</span><small>Connect &amp; move</small>
        </button>
        <button class="partCard" data-t="qubit" draggable="true">
          <svg viewBox="0 0 36 36"><rect x="4" y="14" width="28" height="8" rx="3" fill="var(--ent)"/><rect x="14" y="4" width="8" height="28" rx="3" fill="var(--ent)"/><circle cx="18" cy="18" r="5" fill="#fff" stroke="var(--ink-frame)" stroke-width="2.4"/></svg>
          <span>Transmon Qubit</span><small>Drag onto board</small>
        </button>
        <button class="partCard" data-t="via" draggable="true">
          <svg viewBox="0 0 36 36"><rect x="14" y="6" width="8" height="24" rx="2" fill="var(--via)"/><ellipse cx="18" cy="8" rx="9" ry="4" fill="var(--warn)" stroke="var(--ink-frame)" stroke-width="1.5"/><ellipse cx="18" cy="8" rx="3.5" ry="1.5" fill="var(--code)"/><ellipse cx="18" cy="28" rx="9" ry="4" fill="var(--via)"/></svg>
          <span>Plated VIA</span><small>3D layer post</small>
        </button>
        <button class="partCard" data-t="erase">
          <svg viewBox="0 0 36 36"><path d="M11 26l14-14 6 6-10 10H11z" fill="var(--bad)"/><path d="M7 22l4 4 6-6-4-4z" fill="var(--warn)"/><line x1="6" y1="29" x2="30" y2="29" stroke="var(--muted)" stroke-width="2.5" stroke-linecap="round"/></svg>
          <span>Erase</span><small>Delete part/gate</small>
        </button>
      </div>
      <div class="quickRow">
        <button id="quickBell" class="quickBtn">Entangle q0 &amp; q1</button>
        <button id="quick3D" class="quickBtn">+ 3D Flip-Chip Q</button>
      </div>
      <div class="toolTip" id="toolTip" style="margin-top:7px">
        <b>Select / Wire (1):</b> Click two qubits to connect or disconnect a coupler. Drag a qubit to move it.
      </div>
    </div>

    <details id="viaDetails">
      <summary class="secTitle" style="cursor:pointer"><span>3D VIA / Interconnect</span><span id="viaCountBadge" class="badge">0 VIAs</span></summary>
      <div class="viaBox" style="margin-top:5px">
        <label>From Layer <select id="viaFrom"></select></label>
        <label>To Layer <select id="viaTo"></select></label>
        <label>Via Tech
          <select id="viaTech">
            <option value="indium_bump">Indium Bump (12 pH)</option>
            <option value="tsv">TiN/Nb TSV (28 pH)</option>
            <option value="airbridge">Al Airbridge (7.5 pH)</option>
          </select>
        </label>
      </div>
    </details>

    <details open>
      <summary class="secTitle" style="cursor:pointer">
        <span>Metal Layer Stack (<b id="layerTotal">4</b>)</span>
        <button id="addLayerBtn" style="padding:2px 7px;font-size:12px;font-weight:700" onclick="event.stopPropagation()">+ Layer</button>
      </summary>
      <div class="layerStack" id="layerStack" style="margin-top:5px"></div>
      <div class="ctrl" style="margin-top:8px">
        <label>Layer Z-Spacing <b id="vGap">1.35x</b></label>
        <input id="layerGap" type="range" min="0.55" max="2.6" step="0.05" value="1.35">
      </div>
    </details>
  </aside>

  <!-- CENTER 3D WORKPLANE -->
  <div id="canvasWrap">
    <div id="view"></div>

    <div id="topStrip">
      <div class="pill">
        <button id="play" class="primary" style="padding:4px 10px">Play</button>
        <input id="step" type="range" min="0" value="0" style="width:76px">
        <span id="at" style="font:12px monospace;font-weight:700;min-width:26px">0/0</span>
        <span class="pillSep"></span>
        <button id="shoot" style="padding:4px 8px">Sample</button>
        <button id="save" style="padding:4px 8px">Save</button>
        <button id="load" style="padding:4px 8px">Open</button>
        <input id="file" type="file" accept=".json" hidden>
        <span class="pillSep"></span>
        <span id="matBadge" title="Open Materials Foundry">a-Ta / Sapphire &middot; T1=92us</span>
      </div>
    </div>

    <div id="entBanner" title="Live Quantum Entanglement Meter">
      <div class="entTopRow">
        <span class="eDot"></span>
        <span style="color:var(--ent)">Quantum Entanglement</span>
        <b id="entPct" style="font-family:monospace;color:var(--ent)">0%</b>
        <span id="entText" style="font-weight:500;color:var(--muted)">0% (no 2Q entangling gate active yet): click ENT + 2 qubits, or place H then CNOT</span>
        <span id="entPairs" style="display:flex;gap:4px;flex-wrap:wrap"></span>
        <span id="entMetrics" style="margin-left:auto;font:12px monospace;color:var(--muted)">C=0.00 &middot; CHSH S=0.00</span>
        <span id="entBellTag" class="bellBadge" style="display:none">Bell Nonlocal</span>
        <button id="entWhyBtn" style="padding:2px 8px;font-size:12px">Why?</button>
      </div>
      <div class="entBarTrack"><div id="entBarFill" class="entBarFill"></div></div>
    </div>

    <div id="viewCube">
      <div class="cubeBox">
        <button id="cam3d" type="button" class="on" aria-label="3D perspective view">3D</button>
        <button id="cam2d" type="button" aria-label="Top orthographic view">Top</button>
        <button id="camSide" type="button" aria-label="Side cross-section view">Side</button>
        <button id="zoomIn" type="button" aria-label="Zoom in">+</button>
        <button id="zoomOut" type="button" aria-label="Zoom out">&minus;</button>
      </div>
    </div>

    <div id="coachCard">
      <div class="cTop">
        <span class="cTitle" id="cTitle">Lesson 1: Entangle Two Qubits</span>
        <select id="missionPick" style="padding:2px 5px;font-size:12px">
          <option value="0">1. Entangle Qubits</option>
          <option value="1">2. Build 3D VIA</option>
          <option value="2">3. Tune Materials</option>
          <option value="3">4. 3-Qubit GHZ</option>
        </select>
        <button id="cClose" type="button" aria-label="Close lessons" style="padding:2px 8px;font-size:12px">&times;</button>
      </div>
      <div class="cSteps" id="cSteps"></div>
      <div class="cBody" id="cBody"></div>
      <div class="cWhy" id="cWhy"></div>
      <div class="cAct">
        <button id="cDo" class="primary" style="padding:4px 10px">Do Step For Me</button>
        <button id="cNext" style="padding:4px 10px">Next &rarr;</button>
        <button id="cReset" style="padding:4px 8px;margin-left:auto">Restart</button>
      </div>
    </div>

    <div id="floatInsp">
      <h3><span id="fiTitle">Qubit q0</span><button id="fiClose" type="button" aria-label="Close inspector" style="padding:2px 8px;font-size:12px">&times;</button></h3>
      <div id="fiBody"></div>
    </div>

    <div id="legendStrip"></div>
  </div>

  <!-- BOTTOM CIRCUIT TIMELINE -->
  <div id="wiresWrap">
    <div id="wiresHead">
      <b>Circuit Timeline</b>
      <span>Pick <b>ENT</b> + 2 qubits, or click any gate slot.</span>
    </div>
    <div id="wires"></div>
  </div>

  <!-- RIGHT DOCK -->
  <aside id="rightDock">
    <div>
      <div class="secTitle">
        <span>Live Simulation</span>
        <span style="display:flex;gap:4px"><span id="engBadge" class="badge">Density</span><span id="swapsBadge" class="badge">0 SWAPs</span></span>
      </div>
      <div class="kpis">
        <div class="kpi"><small>Fidelity</small><b id="kFid">100%</b></div>
        <div class="kpi"><small>Purity</small><b id="kPur">1.00</b></div>
        <div class="kpi"><small>Quantum Vol (est.)</small><b id="kQv">2^4</b></div>
        <div class="kpi"><small>Duration</small><b id="kTime">0 ns</b></div>
      </div>
      <div id="ketBox" class="ketBox">|psi&gt; = 1.00|0000&gt;</div>
      <div id="out" style="margin-top:6px;max-height:120px;overflow:auto"></div>
      <details style="margin-top:5px">
        <summary style="cursor:pointer;font-weight:700;font-size:12px;color:var(--muted)">Pairwise Entanglement Matrix</summary>
        <div id="entMap" style="margin-top:4px;font-size:12px;color:var(--muted)">No entangled pairs yet.</div>
      </details>
      <details style="margin-top:4px">
        <summary style="cursor:pointer;font-weight:700;font-size:12px;color:var(--muted)">Export Code (OpenQASM / Qiskit)</summary>
        <div style="display:flex;gap:4px;margin-top:4px">
          <button id="codeQasm" class="on-pill" style="padding:2px 7px;font-size:12px">OpenQASM 3</button>
          <button id="codeQiskit" style="padding:2px 7px;font-size:12px">Qiskit Python</button>
          <button id="sendToLab" style="padding:2px 7px;font-size:12px">Open in Lab</button>
          <button id="copyCode" style="padding:2px 7px;font-size:12px;margin-left:auto">Copy</button>
        </div>
        <pre id="code"></pre>
      </details>
    </div>

    <div>
      <div class="secTitle"><span>Quantum Gate Blocks</span><span style="font:12px monospace">Angle: <b id="av">90</b>&deg;</span></div>
      <div id="gateTools"></div>
      <div class="ctrl" style="margin-top:6px">
        <input id="ang" type="range" min="-180" max="180" step="5" value="90">
      </div>
    </div>

    <details>
      <summary class="secTitle" style="cursor:pointer"><span>Hardware Noise (Synced)</span></summary>
      <div class="ctrl" style="margin-top:5px">
        <label><span><input type="checkbox" id="noise" checked> Material Noise</span></label>
        <label><span><input type="checkbox" id="routedSim" checked> Route on Chip</span></label>
        <label>T1 relaxation <b id="vT1">92 us</b></label>
        <input id="t1" type="range" min="2" max="400" step="2" value="92">
        <label>T2 dephasing <b id="vT2">105 us</b></label>
        <input id="t2" type="range" min="2" max="400" step="2" value="105">
        <label>2Q Gate error <b id="vP2">0.8%</b></label>
        <input id="p2q" type="range" min="0" max="0.12" step="0.002" value="0.008">
        <label>Readout error <b id="vRo">1.0%</b></label>
        <input id="ro" type="range" min="0" max="0.15" step="0.002" value="0.010">
        <label>ZZ crosstalk (est.) <b id="vZz">20 kHz</b></label>
        <input id="zz" type="range" min="0" max="200" step="5" value="20">
      </div>
    </details>
  </aside>
</section>

<!-- ==================== MODE 2: MATERIALS & FAB FOUNDRY ==================== -->
<section id="matMode">
  <div class="card">
    <h2>Material Stack &amp; Fab Process <button id="guideBtn" style="padding:3px 9px;font-size:12px">Material Guide</button></h2>
    <label>Substrate Wafer
      <select id="mSub" style="width:100%;margin-top:3px">
        <option value="sapphire">C-Plane Sapphire (Al2O3, er=9.4)</option>
        <option value="si_hr">High-Res Silicon &lt;100&gt; (er=11.7)</option>
        <option value="si_fz">Float-Zone Silicon (FZ-Si, er=11.7)</option>
        <option value="sic">4H Silicon Carbide (SiC, er=9.7)</option>
        <option value="diamond">Single-Crystal Diamond (er=5.7)</option>
        <option value="soi">Silicon-on-Insulator (SOI)</option>
        <option value="mgo">Magnesium Oxide (MgO, er=9.8)</option>
        <option value="quartz">Fused Quartz (SiO2, er=3.8)</option>
      </select>
    </label>
    <label>Superconductor Thin Film
      <select id="mMet" style="width:100%;margin-top:3px">
        <option value="ta_alpha">Alpha-Tantalum (a-Ta, Tc=4.4 K)</option>
        <option value="nb">Niobium (Nb, Tc=9.2 K)</option>
        <option value="al">Aluminum (Al, Tc=1.2 K)</option>
        <option value="tin">Titanium Nitride (TiN, Tc=4.5 K)</option>
        <option value="nbtin">NbTiN (Tc=14.0 K)</option>
        <option value="nbn">Niobium Nitride (NbN, Tc=15.5 K)</option>
        <option value="gral">Granular Aluminum (grAl, high Lk)</option>
        <option value="more">Molybdenum Rhenium (MoRe, Tc=9.8 K)</option>
      </select>
    </label>
    <label>Surface Passivation Recipe
      <select id="mPas" style="width:100%;margin-top:3px">
        <option value="uhv_anneal">UHV Thermal Anneal + Ar Mill (0.72x TLS)</option>
        <option value="hf_boe">HF / BOE Oxide Strip (0.85x TLS)</option>
        <option value="standard">Standard Solvent + O2 Asher (1.0x)</option>
        <option value="ald_al2o3">Al2O3 ALD Cap (1.15x)</option>
        <option value="uncleaned">Uncleaned Native Oxide (1.65x)</option>
      </select>
    </label>
    <div id="mNotes" class="plainBox"></div>

    <h4>Cryo Temperature Quick-Tests</h4>
    <div style="display:flex;gap:5px">
      <button id="cryo15" style="flex:1">15 mK (Cold)</button>
      <button id="cryo60" style="flex:1">60 mK (Warm)</button>
      <button id="cryo160" style="flex:1">160 mK (Fail)</button>
    </div>

    <h4>Josephson Junction &amp; Geometry</h4>
    <div class="ctrl">
      <label>O2 Pressure <b id="mvP">1.2 Torr</b></label><input id="mOxP" type="range" min="0.1" max="15" step="0.1" value="1.2">
      <label>Oxidation Time <b id="mvT">26 min</b></label><input id="mOxT" type="range" min="1" max="60" step="1" value="26">
      <label>Junction Area <b id="mvA">0.060 um2</b></label><input id="mArea" type="range" min="0.01" max="0.20" step="0.005" value="0.06">
      <label>Shunt Pad Width <b id="mvPW">120 um</b></label><input id="mPW" type="range" min="40" max="300" step="5" value="120">
      <label>Pad Gap (TLS) <b id="mvPG">24 um</b></label><input id="mPG" type="range" min="6" max="80" step="2" value="24">
      <label>CPW Trace W <b id="mvCW">12 um</b></label><input id="mCW" type="range" min="4" max="30" step="1" value="12">
      <label>CPW Gap S <b id="mvCS">5 um</b></label><input id="mCS" type="range" min="2" max="24" step="1" value="5">
      <label>Resonator Len <b id="mvRL">4.2 mm</b></label><input id="mRL" type="range" min="2.5" max="7.5" step="0.1" value="4.2">
      <label>Coupling g/2pi <b id="mvG">75 MHz</b></label><input id="mG" type="range" min="20" max="180" step="5" value="75">
      <label>Cryostat Temp <b id="mvTemp">15 mK</b></label><input id="mTemp" type="range" min="10" max="260" step="5" value="15">
      <label style="margin-top:4px"><span><input type="checkbox" id="mPurcell"> Bandpass Purcell Filter (18x)</span></label>
    </div>
    <div style="display:flex;gap:6px;margin-top:4px">
      <button id="autoTune" style="flex:1">Auto-Tune Freqs</button>
      <button id="applyMat" class="primary" style="flex:1.4">Sync to 3D Chip &rarr;</button>
    </div>
  </div>

  <div class="card">
    <h2>Live Multi-Layer Photomask &amp; VIA Map
      <span style="display:flex;gap:5px">
        <select id="maskLayer"><option value="all">All Layers</option></select>
        <button id="dlSvg">SVG</button>
        <button id="dlSpec">JSON</button>
      </span>
    </h2>
    <svg id="maskSvg" class="mask" viewBox="0 0 540 285"></svg>
    <div style="display:flex;gap:6px;align-items:center;flex-wrap:wrap">
      <b style="font-size:12px">Physics Sweeps:</b>
      <button id="swTemp">T1 vs Temp</button>
      <button id="swOx">f01 vs AlOx</button>
      <button id="swCpw">Z0 vs CPW Gap</button>
      <button id="swGap">T1 vs Pad Gap</button>
      <button id="swRo">F_ro vs g</button>
    </div>
    <svg id="sweepSvg" class="chart" viewBox="0 0 460 192"></svg>
    <div id="sweepNote" style="font-size:12px;color:var(--muted)">Pick a sweep above to see how fabrication choices affect coherence and impedance.</div>
  </div>

  <div class="card">
    <h2>Chip Physics, BCS &amp; Loss Budget</h2>
    <div class="mgrid" id="matKpis"></div>
    <h4>Transmon Spectrum: Approx vs Exact Charge-Basis</h4>
    <div id="exactSpecBox" class="exact-box">Loading charge-basis comparison...</div>
    <h4>Interface Participation (MA / MS / SA) &amp; Dephasing</h4>
    <div id="ifaceBox" class="exact-box">Loading interface model...</div>
    <h4>Detailed T1 Loss Breakdown</h4>
    <div id="lossBudget"></div>
    <h4>Quantum &amp; 3D-IC DRC</h4>
    <div id="drcBox"></div>
  </div>
</section>

<!-- ==================== MODE 3: VNA & CRYO LAB ==================== -->
<section id="vnaMode">
  <div class="card">
    <h2>Multiplexed VNA |S21(f)| (|0&gt; vs |1&gt;)</h2>
    <svg id="vnaSvg" class="chart" style="height:205px" viewBox="0 0 460 215"></svg>
    <h4>Dispersive Doublet Zoom (q0: 2*chi vs kappa)</h4>
    <svg id="zoomSvg" class="chart" style="height:170px" viewBox="0 0 460 180"></svg>
    <div id="vnaNote" class="plainBox">Solid orange = |0&gt; resonator dips; dashed alloy = |1&gt; shifted by 2*chi. Wider 2*chi/kappa increases single-shot readout contrast.</div>
  </div>
  <div class="card">
    <h2>Single-Shot IQ &amp; Time-Domain</h2>
    <h4>IQ Readout Constellation (|0&gt; vs |1&gt;)</h4>
    <svg id="iqSvg" class="chart" style="height:185px" viewBox="0 0 460 190"></svg>
    <div id="roErrBox" class="exact-box"></div>
    <h4>T1 Relaxation &amp; Ramsey T2* / Hahn Echo T2E</h4>
    <svg id="t1Svg" class="chart" style="height:132px" viewBox="0 0 460 145"></svg>
    <svg id="ramSvg" class="chart" style="height:132px" viewBox="0 0 460 145"></svg>
  </div>
  <div class="card">
    <h2>Readout &amp; Cryo Diagnostics</h2>
    <div class="mgrid" id="benchKpis"></div>
    <h4>Dilution Refrigerator Heat Load</h4>
    <div id="cryoBox"></div>
  </div>
</section>

<!-- ==================== MODE 4: INTEGRATED CODE LAB (UP TO 100Q) ==================== -->
<section id="labMode">
  <div id="labSide">
    <div style="display:flex;justify-content:space-between;align-items:center;gap:6px">
      <h2 style="margin:0;font-size:15px">OpenQASM 3.0 Code Lab</h2>
      <button id="labFrom3d" style="font-size:12px">Import from 3D Chip</button>
    </div>
    <textarea id="labSrc">OPENQASM 3.0;
qubit[6] q;
h q[0];
cx q[0], q[5];
ry(pi/3) q[2];
cz q[2], q[5];</textarea>
    <div style="display:grid;grid-template-columns:1fr 1fr;gap:6px">
      <select id="labEng">
        <option value="ideal">ideal (&lt;=16q)</option>
        <option value="noisy">noisy T1/T2 (&lt;=8q)</option>
        <option value="mps">mps (&lt;=64q)</option>
        <option value="stabilizer">stabilizer (&lt;=100q)</option>
        <option value="dynamic">dynamic mid-meas (&lt;=10q)</option>
      </select>
      <select id="labDemo">
        <option value="">Load Example...</option>
        <option>Bell</option>
        <option>GHZ</option>
        <option>Toffoli</option>
        <option>QFT</option>
        <option>Teleport</option>
        <option>GHZ-20 (MPS)</option>
        <option>Clifford-50 (Stab)</option>
        <option>Clifford-100 (Stab)</option>
      </select>
    </div>
    <div style="display:flex;gap:6px;align-items:center;flex-wrap:wrap">
      <button id="labGo" class="primary">Run Circuit</button>
      <select id="labShots" style="width:92px">
        <option value="256">256 shots</option>
        <option value="1024" selected>1024 shots</option>
        <option value="4096">4096 shots</option>
      </select>
      <button id="labDrag">DRAG Pulse</button>
      <button id="labGrape">Stochastic Pulse</button>
      <button id="labQec">Repetition QEC</button>
      <button id="labSurface" type="button">Surface QEC</button>
    </div>
    <svg id="labPlot" class="chart" viewBox="0 0 320 155" style="height:155px;display:none"></svg>
    <div id="labInfo" class="plainBox" role="status">Click Run Circuit or choose an example (up to 100 qubits with Stabilizer).</div>
    <div id="labOut" style="overflow:auto;max-height:240px"></div>
  </div>
  <div id="labMain">
    <div id="labOverlay">
      <div class="pill" style="font-size:12px;font-weight:700">
        <span>3D Lattice Viewer</span>
        <span class="pillSep"></span>
        <span style="display:inline-flex;align-items:center;gap:4px;font-weight:600;color:var(--muted)"><i style="width:8px;height:8px;border-radius:50%;background:var(--ent);display:inline-block;border:1.5px solid var(--ink-frame)"></i>|0&gt; &rarr; <i style="width:8px;height:8px;border-radius:50%;background:var(--warn);display:inline-block;border:1.5px solid var(--ink-frame)"></i>|1&gt;</span>
        <span id="labHover" style="font:12px monospace;color:var(--accent);margin-left:4px"></span>
      </div>
      <div class="pill" style="gap:4px">
        <button id="labCamReset" style="padding:2px 7px;font-size:12px">Reset</button>
        <button id="labZoomIn" style="padding:2px 7px;font-size:12px">+</button>
        <button id="labZoomOut" style="padding:2px 7px;font-size:12px">&minus;</button>
      </div>
    </div>
    <div id="labView"></div>
  </div>
</section>

<!-- Rich Tooltip + Material Guide + Entanglement Explainer + ENT Change Warning Modal -->
</main>
<div id="tip" role="tooltip"></div>
<div id="guideModal" role="dialog" aria-modal="true" aria-label="Material Science Guide"><div class="modalBox" id="guideBox"></div></div>
<div id="entModal" role="dialog" aria-modal="true" aria-label="Quantum Entanglement Guide"><div class="modalBox" style="width:min(620px,94vw)">
  <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px">
    <h2 style="margin:0;font-size:16px">How Quantum Entanglement Works (2-Step Recipe)</h2>
    <button id="entModalClose" class="primary">Got it</button>
  </div>
  <p style="font-size:12.5px;line-height:1.5;margin:6px 0">When two qubits are <b>entangled</b>, measuring the first qubit immediately determines the outcome of the second. You can build this manually with <b>H</b> + <b>CNOT</b>, or use the one-click <b>ENT</b> button.</p>
  <div class="gCard" style="margin:10px 0">
    <b>Step 1: Put qA in Superposition with H (Hadamard)</b>
    <p>Starting from <code>|00&gt;</code>, placing <b>H</b> on qA creates a 50/50 mix: <code>0.71|00&gt; + 0.71|10&gt;</code>.</p>
  </div>
  <div class="gCard" style="margin:10px 0">
    <b>Step 2: Link qA and qB with CNOT (CX)</b>
    <p><b>CNOT</b> flips qB only when qA is 1, turning <code>|10&gt;</code> into <code>|11&gt;</code>. Result: <code>0.71|00&gt; + 0.71|11&gt;</code> (a Bell state)!</p>
  </div>
</div></div>

<!-- Entangle Impact & Change Warning Modal -->
<div id="entWarnModal" role="dialog" aria-modal="true" aria-label="Entanglement Change Preview"><div class="modalBox" style="width:min(560px,94vw)">
  <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px">
    <h2 style="margin:0;font-size:16px;color:var(--warn)">Review Entanglement Changes</h2>
    <button id="ewCancelX" style="padding:2px 8px">&times;</button>
  </div>
  <div id="ewSummary" class="warn" style="margin-bottom:8px"></div>
  <div style="font-weight:700;font-size:12px;margin-top:6px">Exact changes that will be made to your chip &amp; circuit:</div>
  <ul id="ewList" class="warnList"></ul>
  <div id="ewOpts"></div>
  <div class="plainBox" style="margin-top:8px;font-size:12px">
    <b>Safe to try:</b> All changes are grouped into a single history step - press <b>Undo (Ctrl+Z)</b> anytime to revert everything.
  </div>
  <div style="display:flex;justify-content:flex-end;gap:8px;margin-top:12px">
    <button id="ewCancel">Cancel</button>
    <button id="ewConfirm" class="warn-btn">Confirm &amp; Entangle</button>
  </div>
</div></div>

<!--__QAP_BOOT__-->
<script>
// Non-blocking Three.js loader (uses local disk-cached /vendor/three.min.js first, CDN fallback)
let _threeCbs=[], _threeLoading=false;
function onThreeReady(cb){
  if(typeof THREE!=="undefined"){cb();return;}
  _threeCbs.push(cb);
  if(_threeLoading)return;
  _threeLoading=true;
  const finish=()=>{const list=_threeCbs;_threeCbs=[];list.forEach(fn=>{try{fn();}catch(e){}});};
  const addScript=(src,fallback)=>{
    const s=document.createElement("script");
    s.src=src; s.async=true;
    s.onload=()=>{if(typeof THREE!=="undefined")finish(); else if(fallback)addScript(fallback,null);};
    s.onerror=()=>{if(fallback)addScript(fallback,null);};
    document.head.appendChild(s);
  };
  addScript("/vendor/three.min.js","https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js");
}
const $=id=>document.getElementById(id), COLS=16, TWO=["cx","cz","swap","iswap","rzz","ent"];
const LAYER_PALETTE=[
  {color:"#4C78A8",hex:0x4C78A8,role:"Transmons & JJ"},
  {color:"#D98C4A",hex:0xD98C4A,role:"Inter-qubit routing"},
  {color:"#5AA469",hex:0x5AA469,role:"CPW resonators"},
  {color:"#9678B8",hex:0x9678B8,role:"Flip-chip control"},
  {color:"#C05B6E",hex:0xC05B6E,role:"3D interposer"},
  {color:"#45A0A0",hex:0x45A0A0,role:"Shield / ground"},
  {color:"#7A6BC4",hex:0x7A6BC4,role:"Flux bias bus"},
  {color:"#8A9A3B",hex:0x8A9A3B,role:"XY drive routing"},
];
function makeLayer(id){
  const p=LAYER_PALETTE[id%LAYER_PALETTE.length];
  const names=["Qubit Metal","Coupler Bus","Readout Bus","Flip-Chip"];
  return {id,code:`M${id+1}`,name:names[id]||`Metal ${id+1}`,role:p.role,color:p.color,hex:p.hex};
}
function defaultLayers(count=4){return Array.from({length:count},(_,i)=>makeLayer(i))}

let S={
  q:[[1,1,0],[3,1,0],[1,2,0],[3,2,1]],
  e:[[0,1],[0,2],[1,3],[2,3]],
  vias:[{x:3,y:2,from:0,to:1,type:"indium_bump"}],
  g:[{n:"h",q:[0],c:0},{n:"cx",q:[0,1],c:1},{n:"cx",q:[1,3],c:2}],
  layers:defaultLayers(4),
  freqs:[]
};
let activeLayer=0, layerVis=[true,true,true,true], layerGap=1.35, learnMode=true, codeFmt="qasm";
let tool="select", pend=null, pick=null, hist=[], seq=0, T=[], k=0, timer=null, matState=null;
let hasSavedLayout=false, maskDirty=true, vnaDirty=true, _chipRaf=0, _drawRaf=0, _matCtrl=null, _matTimer=0;
function scheduleChip(){if(_chipRaf)return; _chipRaf=requestAnimationFrame(()=>{_chipRaf=0; chip();});}
function scheduleDraw(){if(_drawRaf)return; _drawRaf=requestAnimationFrame(()=>{_drawRaf=0; draw();});}

try{
  const saved=JSON.parse(localStorage.qa_v10||localStorage.qa_v9||"null");
  if(saved&&Array.isArray(saved.q)&&saved.q.length>=1&&saved.q.length<=24){
    hasSavedLayout=true;
    S=saved;
    if(!Array.isArray(S.vias))S.vias=[];
    if(!Array.isArray(S.freqs))S.freqs=[];
    if(!Array.isArray(S.e))S.e=[];
    if(!Array.isArray(S.g))S.g=[];
    S.g=S.g.filter(g=>g&&g.q&&g.q.every(i=>i>=0&&i<S.q.length)&&g.c>=0&&g.c<COLS);
    const maxL=Math.max(3,...S.q.map(q=>q[2]),...S.vias.map(v=>Math.max(v.from,v.to)));
    if(!S.layers||S.layers.length<=maxL) S.layers=defaultLayers(maxL+1);
    S.layers.forEach(L=>{const p=LAYER_PALETTE[L.id%LAYER_PALETTE.length];L.color=p.color;L.hex=p.hex;L.role=p.role;});
    layerVis=S.layers.map(()=>true);
  }
}catch(e){}
const getL=id=>S.layers[id]||makeLayer(id);
const save=()=>hist.push(JSON.stringify(S));
const say=t=>$("msg").textContent=t;

// ---- Airbrush & Googie Theme Engine (3 Dark + 2 Vibrant + Auto) ----
const sysDark=window.matchMedia("(prefers-color-scheme: dark)");
const THEME_ORDER=["jetage","chrome","starlite","oscillo","miami","sunburst","auto"];
const THEME_META={
  jetage:{label:"Noir Chrome",dark:true},
  chrome:{label:"Alloy Light",dark:false},
  starlite:{label:"Starlite",dark:true},
  oscillo:{label:"Cryo Scope",dark:true},
  miami:{label:"Googie Aqua",dark:false},
  sunburst:{label:"Sunburst",dark:false}
};
let themeMode=localStorage.qa_theme_v16||"jetage";
if(themeMode==="light")themeMode="chrome";else if(themeMode==="dark")themeMode="jetage";
if(!THEME_ORDER.includes(themeMode))themeMode="jetage";
function resolveTheme(){return themeMode==="auto"?(sysDark.matches?"jetage":"chrome"):themeMode}
function applyTheme(){
  const t=resolveTheme(),meta=THEME_META[t]||THEME_META.jetage;
  document.body.dataset.theme=t;
  document.body.classList.toggle("dark",meta.dark);
  $("themeBtn").textContent=themeMode==="auto"?`Auto:${meta.label}`:meta.label;
  if(typeof hemi!=="undefined") hemi.intensity=meta.dark?.85:1.05;
  applySubstrateVisuals();
}
$("themeBtn").onclick=()=>{
  themeMode=THEME_ORDER[(THEME_ORDER.indexOf(themeMode)+1)%THEME_ORDER.length];
  try{localStorage.qa_theme_v16=themeMode}catch(e){}
  applyTheme();
};

// ---- Client-Side LRU Response Cache & Prefetcher (Faster Retrieval) ----
const _apiCache=new Map(), _API_MAX=64;
function _cacheGet(k){
  if(!_apiCache.has(k))return null;
  const v=_apiCache.get(k);
  _apiCache.delete(k); _apiCache.set(k,v);
  return v;
}
function _cachePut(k,v){
  if(_apiCache.has(k))_apiCache.delete(k);
  else if(_apiCache.size>=_API_MAX)_apiCache.delete(_apiCache.keys().next().value);
  _apiCache.set(k,v);
}
async function fastPost(url,bodyObj,signal=null){
  const body=JSON.stringify(bodyObj), key="POST:"+url+":"+body;
  const hit=_cacheGet(key);
  if(hit)return hit;
  const opts={method:"POST",headers:{"Content-Type":"application/json"},body};
  if(signal)opts.signal=signal;
  const r=await fetch(url,opts);
  const d=await r.json();
  if(!r.ok)throw Error(typeof d.detail==="string"?d.detail:"Request failed");
  _cachePut(key,d);
  return d;
}
async function fastGet(url){
  const key="GET:"+url, hit=_cacheGet(key);
  if(hit)return hit;
  const r=await fetch(url);
  const d=await r.json();
  if(!r.ok)throw Error(typeof d.detail==="string"?d.detail:"Request failed");
  _cachePut(key,d);
  return d;
}
let _traceCtrl=null;
if(sysDark.addEventListener) sysDark.addEventListener("change",()=>{if(themeMode==="auto")applyTheme()});

// ---- Tab Switching (4 Integrated Tabs) ----
let activeTab="bench", labInited=false;
function setTab(which){
  activeTab=which;
  const isPhone=window.matchMedia("(max-width:768px)").matches;
  $("benchMode").style.display=which==="bench"?(isPhone?"flex":"grid"):"none";
  $("matMode").style.display=which==="mat"?"grid":"none";
  $("vnaMode").style.display=which==="vna"?"grid":"none";
  $("labMode").style.display=which==="lab"?"grid":"none";
  ["Bench","Mat","Vna","Lab"].forEach(t=>{const on=which===t.toLowerCase(); $("tab"+t).classList.toggle("on",on); $("tab"+t).setAttribute("aria-selected",String(on));});
  if(which==="bench"){size();scheduleChip();}
  else if(which==="lab"){
    onThreeReady(()=>{initLab3D(); labSize(); if(window._lastLabData) buildLabChip(window._lastLabData);});
    if(!labInited){labInited=true; runLabCircuit();}
  }else{
    if(matState){
      if(which==="mat" && maskDirty){maskDirty=false; drawMask(matState);}
      if(which==="vna" && vnaDirty){vnaDirty=false; drawVnaAndCryo(matState);}
    }else updateMaterials(false);
  }
  checkCoach();
}
$("tabBench").onclick=()=>setTab("bench");
$("tabMat").onclick=()=>setTab("mat");
$("tabVna").onclick=()=>setTab("vna");
$("tabLab").onclick=()=>setTab("lab");
$("matBadge").onclick=()=>setTab("mat");
function import3dToLab(){
  $("labSrc").value=qasm();
  const nq=S.q.length;
  if(nq>16) $("labEng").value="mps";
  else if(nq<=7 && $("noise").checked) $("labEng").value="noisy";
  else $("labEng").value="ideal";
}
$("sendToLab").onclick=()=>{import3dToLab(); setTab("lab"); runLabCircuit();};
$("labFrom3d").onclick=()=>{import3dToLab(); runLabCircuit(); say("Imported circuit from 3D Chip Studio.");};
$("learnBtn").onclick=()=>{
  learnMode=!learnMode;
  $("learnBtn").textContent=`Help: ${learnMode?"ON":"OFF"}`;
  $("learnBtn").classList.toggle("on-pill",learnMode);
  if(!learnMode)$("tip").style.display="none";
};
$("entWhyBtn").onclick=()=>$("entModal").style.display="grid";
$("entModalClose").onclick=()=>$("entModal").style.display="none";
$("entModal").onclick=e=>{if(e.target===$("entModal"))$("entModal").style.display="none"};

// ---- Tool Selection ----
const TIPS={
  select:"<b>Select / Wire (1):</b> Click two qubits to connect or disconnect a coupler (auto-adds a vertical VIA across layers). Drag a qubit to move it.",
  qubit:"<b>Transmon Qubit (2):</b> Click or drag onto any grid pad to drop a qubit on the <b>Active Layer</b>.",
  via:"<b>Plated VIA (3):</b> Pick <b>From</b> &amp; <b>To</b> layers below, then click or drag onto the board to drill a vertical interconnect.",
  erase:"<b>Erase (4):</b> Click any qubit, VIA, or circuit gate to remove it.",
  ent:"<b>ENT (Entangle):</b> Click a first qubit, then a second qubit (or click a wire slot). You'll see a full warning of every change before anything is applied."
};
function setTool(t){
  tool=t; pend=null;
  if(HAS_3D&&ghost){ghost.visible=false; viaGhost.visible=false;}
  document.querySelectorAll(".partCard, #gateTools button").forEach(b=>b.classList.toggle("on",b.dataset.t===tool));
  $("toolTip").innerHTML=TIPS[t]||`<b>Gate ${t.toUpperCase()}:</b> Click a qubit on the 3D board or a wire slot in the Circuit Timeline below.`;
  if(t==="via"&&$("viaDetails"))$("viaDetails").open=true;
  if(typeof chip==="function") chip();
  checkCoach();
}
document.querySelectorAll(".partCard").forEach(b=>{
  b.onclick=()=>setTool(b.dataset.t);
  if(b.draggable) b.ondragstart=e=>{$("tip").style.display="none";e.dataTransfer.setData("text",b.dataset.t);setTool(b.dataset.t)};
});

// ---- Entangle Change & Impact Warning Modal (used by ENT gate button & Quick Bell) ----
let pendingEnt=null;
function openEntangleWarning(a,b,colHint=null){
  if(a===b||!S.q[a]||!S.q[b])return say("Pick two different qubits to entangle.");
  const qa=S.q[a], qb=S.q[b];
  const connected=S.e.some(e=>e.includes(a)&&e.includes(b));
  const crossLayer=qa[2]!==qb[2];
  const existingGates=S.g.filter(g=>g.q.includes(a)||g.q.includes(b));
  const last=w=>Math.max(-1,...S.g.filter(g=>g.q.includes(w)).map(g=>g.c));
  const c0=colHint!==null?colHint:Math.max(last(a),last(b))+1;
  const c1=c0+1;
  if(c1>=COLS && existingGates.length===0)return say("Not enough free timeline columns (need 2 consecutive slots).");

  pendingEnt={a,b,connected,crossLayer,c0,c1,existingCount:existingGates.length};
  const lo=Math.min(qa[2],qb[2]), hi=Math.max(qa[2],qb[2]);
  const hasVia=S.vias.some(v=>v.x===qb[0]&&v.y===qb[1]&&v.from===lo&&v.to===hi);

  $("ewSummary").innerHTML=`You are about to entangle <b>q${a} (${getL(qa[2]).code})</b> and <b>q${b} (${getL(qb[2]).code})</b> into a Bell pair. Review every change below before confirming.`;

  const items=[];
  items.push(`<b>Add Gate 1:</b> <code>H q[${a}]</code> (Hadamard): puts q${a} into 50/50 superposition (+35 ns).`);
  items.push(`<b>Add Gate 2:</b> <code>CNOT q[${a}], q[${b}]</code>: links q${b} to q${a} so measuring one determines the other (+240 ns).`);
  if(!connected){
    items.push(`<b>Physical Wiring Warning:</b> q${a} and q${b} are <u>not directly connected</u>. Without a direct coupler, chip routing must insert SWAP gates (+720 ns and extra error per SWAP).`);
    if(crossLayer && !hasVia){
      items.push(`<b>3D Layer Warning:</b> q${a} is on ${getL(qa[2]).code} and q${b} is on ${getL(qb[2]).code}. Connecting them directly will also drill a <b>Plated VIA</b> (${$("viaTech").value}) at (${qb[0]}, ${qb[1]}).`);
    }
  }else{
    items.push(`<b>Physical Wiring:</b> Already directly coupled (no new wire or VIA needed).`);
  }
  if(existingGates.length>0){
    items.push(`<b>Existing Circuit Warning:</b> q${a} and/or q${b} already have <b>${existingGates.length} gate(s)</b>. Appending H + CNOT after existing gates will modify their current state rather than starting from |00&gt; unless you clear them below.`);
  }
  if(c1>=COLS){
    items.push(`<b>Timeline Full Warning:</b> Columns ${c0}–${c1} exceed the 16-column limit unless existing gates on q${a}/q${b} are cleared.`);
  }
  $("ewList").innerHTML=items.map(x=>`<li>${x}</li>`).join("");

  let optsHtml="";
  if(!connected){
    optsHtml+=`<label class="chkRow"><input type="checkbox" id="ewAddWire" checked><span><b>Add direct coupler${crossLayer&&!hasVia?" + Plated VIA":""}</b> between q${a} and q${b} (recommended to avoid SWAP noise).</span></label>`;
  }
  if(existingGates.length>0){
    optsHtml+=`<label class="chkRow"><input type="checkbox" id="ewClearPair" ${c1>=COLS?"checked":""}><span><b>Clear existing ${existingGates.length} gate(s) on q${a} &amp; q${b}</b> first so they form a clean textbook Bell pair (0.71|00&gt; + 0.71|11&gt;).</span></label>`;
  }
  $("ewOpts").innerHTML=optsHtml;
  $("entWarnModal").style.display="grid";
}

function closeEntWarn(){$("entWarnModal").style.display="none"; pendingEnt=null;}
$("ewCancel").onclick=closeEntWarn;
$("ewCancelX").onclick=closeEntWarn;
$("entWarnModal").onclick=e=>{if(e.target===$("entWarnModal"))closeEntWarn()};
$("ewConfirm").onclick=()=>{
  if(!pendingEnt)return;
  const {a,b,connected,crossLayer}=pendingEnt;
  const addWire=$("ewAddWire")?$("ewAddWire").checked:false;
  const clearPair=$("ewClearPair")?$("ewClearPair").checked:false;
  save();
  if(clearPair){
    S.g=S.g.filter(g=>!g.q.includes(a)&&!g.q.includes(b));
  }
  if(!connected && addWire){
    S.e.push([a,b]);
    if(crossLayer){
      const qa=S.q[a], qb=S.q[b];
      const lo=Math.min(qa[2],qb[2]), hi=Math.max(qa[2],qb[2]);
      if(!S.vias.some(v=>v.x===qb[0]&&v.y===qb[1]&&v.from===lo&&v.to===hi)){
        S.vias.push({x:qb[0],y:qb[1],from:lo,to:hi,type:$("viaTech").value});
      }
    }
  }
  const last=w=>Math.max(-1,...S.g.filter(g=>g.q.includes(w)).map(g=>g.c));
  const c0=clearPair?0:Math.max(last(a),last(b))+1;
  if(c0+1>=COLS){closeEntWarn();return say("Timeline full: clear some gates first.");}
  S.g.push({n:"h",q:[a],c:c0});
  S.g.push({n:"cx",q:[a,b],c:c0+1});
  closeEntWarn();
  setTool("select");
  change();
  say(`Entangled q${a} and q${b} with H + CNOT! Press Ctrl+Z to undo.`);
};

$("quickBell").onclick=()=>{
  if(S.q.length<2)return say("Add at least 2 qubits first.");
  openEntangleWarning(0,1);
};
$("quick3D").onclick=()=>{
  if(S.q.length>=24)return say("24 qubits max on 3D Studio.");
  save();
  let placed=false;
  for(let x=0;x<W&&!placed;x++)for(let y=0;y<D&&!placed;y++){
    const pt=[x,y,1];
    if(!S.q.some(q=>same(q,pt))){
      const n=S.q.length; S.q.push(pt);
      S.vias.push({x,y,from:0,to:1,type:$("viaTech").value});
      const near=S.q.findIndex((q,idx)=>idx<n&&q[2]===0);
      if(near>=0)S.e.push([near,n]);
      placed=true;
    }
  }
  if(placed){activeLayer=1;change();say("Added a 3D Flip-Chip qubit on M2 with a plated vertical VIA!");}
};

// Grouped Quantum Gate Blocks (with ENT right alongside X, Y, H, CNOT!)
const GATE_GROUPS=[
  {title:"Superposition & Flips", items:[["h","H","var(--bad)"],["x","X","var(--bad)"],["y","Y","var(--bad)"],["z","Z","var(--bad)"]]},
  {title:"Phase & Rotations", items:[["sx","vX","var(--good)"],["s","S","var(--good)"],["t","T","var(--good)"],["rx","RX","var(--m1)"],["ry","RY","var(--m1)"],["rz","RZ","var(--m1)"]]},
  {title:"2-Qubit & Entangle", items:[["ent","ENT","var(--ent)"],["cx","CNOT","var(--warn)"],["cz","CZ","var(--warn)"],["swap","SWAP","var(--warn)"],["iswap","iSWP","var(--warn)"],["rzz","RZZ","var(--warn)"]]}
];
const gtWrap=$("gateTools");
GATE_GROUPS.forEach(grpDef=>{
  const h=document.createElement("div"); h.className="gateGroupLabel"; h.textContent=grpDef.title;
  const g=document.createElement("div"); g.className="gateGrid";
  grpDef.items.forEach(([id,lbl,col])=>{
    const b=document.createElement("button");
    b.textContent=lbl; b.dataset.t=id; b.draggable=true; b.style.setProperty("--gc",col);
    if(id==="ent") b.classList.add("ent-gate");
    b.onclick=()=>setTool(id);
    b.ondragstart=e=>{$("tip").style.display="none";e.dataTransfer.setData("text",id);setTool(id)};
    g.appendChild(b);
  });
  gtWrap.append(h,g);
});
$("ang").oninput=()=>$("av").textContent=$("ang").value;

// ---- Dynamic Layer Stack ----
function syncLayerDropdowns(){
  const vf=$("viaFrom"), vt=$("viaTo"), ml=$("maskLayer");
  const prevF=vf.value!==""?+vf.value:activeLayer;
  const prevT=vt.value!==""?+vt.value:Math.min(S.layers.length-1,activeLayer+1);
  const prevM=ml.value||"all";
  const opts=S.layers.map(L=>`<option value="${L.id}">${L.code} · ${L.name}</option>`).join("");
  vf.innerHTML=opts; vt.innerHTML=opts;
  vf.value=Math.min(S.layers.length-1,Math.max(0,prevF));
  let toVal=Math.min(S.layers.length-1,Math.max(0,prevT));
  if(toVal===+vf.value && S.layers.length>1) toVal=vf.value>0?+vf.value-1:+vf.value+1;
  vt.value=toVal;
  ml.innerHTML=`<option value="all">All Layers (${S.layers.length})</option>`+opts;
  ml.value=S.layers.some(L=>String(L.id)===prevM)?prevM:"all";
}

function renderLayerStack(){
  while(layerVis.length<S.layers.length)layerVis.push(true);
  if(activeLayer>=S.layers.length)activeLayer=S.layers.length-1;
  $("layerTotal").textContent=S.layers.length;
  const box=$("layerStack"); box.innerHTML="";
  [...S.layers].reverse().forEach(L=>{
    const qCnt=S.q.filter(q=>q[2]===L.id).length;
    const vCnt=S.vias.filter(v=>L.id>=Math.min(v.from,v.to)&&L.id<=Math.max(v.from,v.to)).length;
    const row=document.createElement("div");
    row.className="layerRow"+(activeLayer===L.id?" active":"")+(!layerVis[L.id]?" hidden":"");
    row.dataset.layer=L.id;
    row.innerHTML=`
      <span class="layerSwatch" style="background:${L.color}"></span>
      <div class="layerName">${L.code} · ${L.name}<small>${L.role}</small></div>
      <span class="layerCount">${qCnt}Q·${vCnt}V</span>
      <button class="eyeBtn">${layerVis[L.id]?"Hide":"Show"}</button>
      ${L.id>0?`<button class="delLayerBtn">&times;</button>`:`<span></span>`}
    `;
    row.onclick=e=>{
      if(e.target.classList.contains("eyeBtn")){e.stopPropagation();layerVis[L.id]=!layerVis[L.id];renderLayerStack();chip();return}
      if(e.target.classList.contains("delLayerBtn")){e.stopPropagation();removeLayer(L.id);return}
      activeLayer=L.id;
      if(!layerVis[L.id]) layerVis[L.id]=true;
      $("viaFrom").value=L.id;
      $("viaTo").value=L.id<S.layers.length-1?L.id+1:Math.max(0,L.id-1);
      renderLayerStack(); chip(); checkCoach();
      say(`Building on ${L.code} (${L.name})`);
    };
    box.appendChild(row);
  });
  syncLayerDropdowns();
  $("viaCountBadge").textContent=`${S.vias.length} VIA${S.vias.length===1?"":"s"}`;
  const leg=S.layers.slice(0,5).map(L=>`<span class="legItem"><span class="legDot" style="background:${L.color}"></span>${L.code} ${L.name}</span>`).join("");
  $("legendStrip").innerHTML=`${leg}<span class="legItem"><span class="legDot" style="background:var(--ent)"></span>ENT-linked pair</span><span class="legItem"><span class="legDot" style="background:var(--via)"></span>VIA</span>`;
}

function addLayer(){
  save();
  const id=S.layers.length;
  S.layers.push(makeLayer(id)); layerVis.push(true); activeLayer=id;
  renderLayerStack();
  $("viaFrom").value=Math.max(0,id-1); $("viaTo").value=id;
  chip(); say(`Added layer M${id+1}.`);
}
function removeLayer(id){
  if(id===0||S.layers.length<=1)return;
  save();
  const keepIdx=[];
  S.q.forEach((q,i)=>{if(q[2]!==id)keepIdx.push(i)});
  if(keepIdx.length<1)return say("Keep at least 1 qubit on the chip.");
  const idxMap=new Map(keepIdx.map((oldI,newI)=>[oldI,newI]));
  S.q=keepIdx.map(oldI=>{const q=[...S.q[oldI]]; if(q[2]>id)q[2]--; return q});
  S.e=S.e.filter(([a,b])=>idxMap.has(a)&&idxMap.has(b)).map(([a,b])=>[idxMap.get(a),idxMap.get(b)]);
  S.g=S.g.filter(g=>g.q.every(i=>idxMap.has(i))).map(g=>({...g,q:g.q.map(i=>idxMap.get(i))}));
  if(Array.isArray(S.freqs)&&S.freqs.length) S.freqs=keepIdx.map(oldI=>S.freqs[oldI]||0);
  S.vias=S.vias.filter(v=>v.from!==id&&v.to!==id).map(v=>({...v,from:v.from>id?v.from-1:v.from,to:v.to>id?v.to-1:v.to}));
  S.layers.splice(id,1);
  S.layers.forEach((L,i)=>{L.id=i;L.code=`M${i+1}`});
  layerVis.splice(id,1);
  if(activeLayer>=S.layers.length)activeLayer=S.layers.length-1;
  say(`Removed layer M${id+1}.`); change();
}
$("addLayerBtn").onclick=addLayer;
$("layerGap").oninput=()=>{layerGap=+$("layerGap").value;$("vGap").textContent=layerGap.toFixed(2)+"x";chip()};

// ---- Circuit Timeline ----
const at=(w,c)=>S.g.findIndex(g=>g.c===c&&g.q.includes(w));
const ordered=()=>[...S.g].sort((a,b)=>a.c-b.c);
function placeGate(w,c){
  const i=at(w,c);
  if(tool==="select"){
    if(i>=0){
      const targetGate=S.g[i], stepIdx=ordered().indexOf(targetGate)+1;
      if(stepIdx>=1 && stepIdx<T.length){stop();k=stepIdx;show();say(`Inspecting step ${k}: ${targetGate.n.toUpperCase()} on ${targetGate.q.map(q=>"q"+q).join(", ")}.`);}
    }
    return;
  }
  if(["qubit","via"].includes(tool))return;
  if(tool==="erase"){if(i>=0){save();S.g.splice(i,1);change(false)}return}
  if(tool==="ent"){
    if(!pend){pend={w,c};wires();return say(`Entangle: q${w} selected: now click the second qubit wire.`)}
    const a=pend.w; pend=null; wires();
    if(w===a)return say("Cancelled: pick a different second qubit.");
    return openEntangleWarning(a,w);
  }
  if(i>=0)return say("Slot occupied: erase it first.");
  let qs=[w];
  if(TWO.includes(tool)){
    if(!pend){pend={w,c};wires();return say("Now click the target wire in the same column.")}
    if(c!==pend.c||w===pend.w){pend=null;wires();return say("Cancelled: pick another wire in the same column.")}
    qs=[pend.w,w]; pend=null;
  }
  save(); S.g.push({n:tool,q:qs,c,a:tool[0]==="r"?+$("ang").value:undefined}); change(false);
}
function phaseDiskSvg(b){
  const bx=b?b[0]:0, by=b?b[1]:0, bz=b?b[2]:1;
  const p1=Math.max(0,Math.min(1,(1-bz)/2));
  const rLen=Math.sqrt(bx*bx+by*by+bz*bz);
  const entRing=rLen<0.88;
  const rad=(Math.sqrt(p1)*6.8).toFixed(1);
  const ang=Math.atan2(by,bx);
  const hx=(9+Math.cos(ang)*6.5).toFixed(1), hy=(9-Math.sin(ang)*6.5).toFixed(1);
  const stroke=entRing?"var(--ent)":"var(--border)";
  return `<svg class="pDisk" viewBox="0 0 18 18" title="P(|1>)=${(p1*100).toFixed(0)}%, |r|=${rLen.toFixed(2)}${entRing?" (Entangled)":""}">`
    +`<circle cx="9" cy="9" r="7.5" fill="var(--panel)" stroke="${stroke}" stroke-width="${entRing?1.8:1.1}"/>`
    +`<circle cx="9" cy="9" r="${rad}" fill="${entRing?"color-mix(in srgb,var(--ent) 45%,#ffffff)":"var(--ent)"}" opacity=".85"/>`
    +(Math.hypot(bx,by)>0.08?`<line x1="9" y1="9" x2="${hx}" y2="${hy}" stroke="var(--text)" stroke-width="1.3" stroke-linecap="round"/>`:"")
    +`</svg>`;
}
function wires(){
  const activeGate=k>0?ordered()[k-1]:null;
  const now=T[k];
  $("wires").innerHTML="";
  S.q.forEach((p,w)=>{
    const L=getL(p[2]);
    const b=now&&now.bloch?now.bloch[w]:null;
    const row=document.createElement("div"); row.className="wire";
    row.innerHTML=`<span><i style="background:${L.color}"></i>${phaseDiskSvg(b)}q${w}</span>`;
    for(let c=0;c<COLS;c++){
      const btn=document.createElement("button"); btn.className="cell";
      const g=S.g[at(w,c)];
      if(pend&&pend.w===w&&pend.c===c) btn.classList.add("pending");
      if(g){
        btn.classList.add("full");
        if(activeGate&&g===activeGate)btn.classList.add("active");
        btn.textContent=g.n==="cx"?(g.q[0]===w?"*":"+"):g.n==="cz"?"*":g.n==="swap"?"X":g.n==="iswap"?"iX":g.n==="sx"?"vX":g.n.toUpperCase();
        btn.dataset.gate=g.n;
      }
      btn.onclick=()=>placeGate(w,c); btn.ondragover=e=>e.preventDefault(); btn.ondrop=e=>{e.preventDefault();placeGate(w,c)};
      row.appendChild(btn);
    }
    $("wires").appendChild(row);
  });
}

// ============================================================================
// THREE.JS TINKERCAD 3D WORKPLANE
// ============================================================================
const view=$("view");
let HAS_3D=false, scene, cam, grp, layerPlanes, beams, arrows, ray, gl, hemi, sun, ground, gridFine, gridMajor, ghost, viaGhost, _GEO=null;
const W=6, D=4, U=1.75;

// Instant 2D isometric chip preview so frame 0 is never blank while Three.js streams in
const previewCanvas=document.createElement("canvas");
previewCanvas.style.cssText="width:100%;height:100%;display:block";
view.appendChild(previewCanvas);
function drawPreview2D(){
  if(HAS_3D || !previewCanvas.isConnected) return;
  const w=Math.max(100,view.clientWidth), h=Math.max(100,view.clientHeight);
  const dpr=Math.min(window.devicePixelRatio||1,2);
  if(previewCanvas.width!==Math.round(w*dpr)||previewCanvas.height!==Math.round(h*dpr)){
    previewCanvas.width=Math.round(w*dpr); previewCanvas.height=Math.round(h*dpr);
  }
  const ctx=previewCanvas.getContext("2d"); if(!ctx)return;
  ctx.setTransform(dpr,0,0,dpr,0,0);
  ctx.clearRect(0,0,w,h);
  const cs=getComputedStyle(document.body);
  const accent=(cs.getPropertyValue("--accent")||"#E04326").trim();
  const ent=(cs.getPropertyValue("--ent")||"#2F52C2").trim();
  const border=(cs.getPropertyValue("--border")||"#D8CDB2").trim();
  const text=(cs.getPropertyValue("--text")||"#1A1610").trim();
  const muted=(cs.getPropertyValue("--muted")||"#6E6553").trim();
  const cx=w*0.5, cy=h*0.54, sc=Math.min(w/(W+3.2), h/(D+3.4))*0.92;
  const iso=(x,y,l)=>{
    const gx=x-(W-1)/2, gy=y-(D-1)/2;
    return [cx+(gx-gy*0.52)*sc, cy+(gx*0.26+gy*0.62)*sc - l*sc*0.68];
  };
  ctx.strokeStyle=border; ctx.lineWidth=1; ctx.globalAlpha=0.55;
  for(let gx=0;gx<=W;gx++){const [x1,y1]=iso(gx-0.5,-0.5,0),[x2,y2]=iso(gx-0.5,D-0.5,0);ctx.beginPath();ctx.moveTo(x1,y1);ctx.lineTo(x2,y2);ctx.stroke();}
  for(let gy=0;gy<=D;gy++){const [x1,y1]=iso(-0.5,gy-0.5,0),[x2,y2]=iso(W-0.5,gy-0.5,0);ctx.beginPath();ctx.moveTo(x1,y1);ctx.lineTo(x2,y2);ctx.stroke();}
  ctx.globalAlpha=1;
  (S.e||[]).forEach(([a,b])=>{
    const qa=S.q[a], qb=S.q[b]; if(!qa||!qb)return;
    const [x1,y1]=iso(qa[0],qa[1],qa[2]), [x2,y2]=iso(qb[0],qb[1],qb[2]);
    ctx.strokeStyle=ent; ctx.lineWidth=2.5; ctx.beginPath(); ctx.moveTo(x1,y1); ctx.lineTo(x2,y2); ctx.stroke();
  });
  (S.vias||[]).forEach(v=>{
    const [x1,y1]=iso(v.x,v.y,v.from), [x2,y2]=iso(v.x,v.y,v.to);
    ctx.strokeStyle="#C98A1E"; ctx.lineWidth=3; ctx.beginPath(); ctx.moveTo(x1,y1); ctx.lineTo(x2,y2); ctx.stroke();
  });
  (S.q||[]).forEach((q,i)=>{
    const [px,py]=iso(q[0],q[1],q[2]), L=getL(q[2]);
    ctx.fillStyle=L.color||accent; ctx.beginPath(); ctx.arc(px,py,Math.max(10,sc*0.24),0,Math.PI*2); ctx.fill();
    ctx.strokeStyle=text; ctx.lineWidth=1.5; ctx.stroke();
    ctx.fillStyle="#fff"; ctx.font="700 11px monospace"; ctx.textAlign="center"; ctx.textBaseline="middle";
    ctx.fillText("q"+i,px,py);
  });
  ctx.fillStyle=muted; ctx.font="600 11px monospace"; ctx.textAlign="right"; ctx.textBaseline="bottom";
  ctx.fillText("Fast 2D preview (loading 3D WebGL...)",w-12,h-10);
}

function makeGrid(step,color,y,opacity=.45){
  const pts=[], x=(W*U+1.6)/2, z=(D*U+1.6)/2;
  for(let i=-x;i<=x+.01;i+=step) pts.push(new THREE.Vector3(i,y,-z),new THREE.Vector3(i,y,z));
  for(let i=-z;i<=z+.01;i+=step) pts.push(new THREE.Vector3(-x,y,i),new THREE.Vector3(x,y,i));
  return new THREE.LineSegments(new THREE.BufferGeometry().setFromPoints(pts),new THREE.LineBasicMaterial({color,transparent:true,opacity}));
}

function initMain3D(){
  if(HAS_3D || typeof THREE==="undefined") return;
  try{
    scene=new THREE.Scene(); cam=new THREE.PerspectiveCamera(34,1,.1,350);
    grp=new THREE.Group(); layerPlanes=new THREE.Group(); beams=new THREE.Group(); arrows=new THREE.Group(); ray=new THREE.Raycaster();
    gl=new THREE.WebGLRenderer({antialias:true,alpha:true,powerPreference:"high-performance"});
    gl.setPixelRatio(Math.min(window.devicePixelRatio||1,2));
    if(previewCanvas.isConnected) previewCanvas.remove();
    view.appendChild(gl.domElement);
    scene.add(layerPlanes,grp,beams,arrows);
    hemi=new THREE.HemisphereLight(0xffffff,0x64748b,document.body.classList.contains("dark")?.85:1.05); scene.add(hemi);
    sun=new THREE.DirectionalLight(0xffffff,.8); sun.position.set(8,18,10); scene.add(sun);
    ground=new THREE.Mesh(new THREE.BoxGeometry(W*U+1.8,.24,D*U+1.8),new THREE.MeshLambertMaterial({color:0xc8e3f8}));
    ground.position.y=-.16; scene.add(ground);
    gridFine=makeGrid(U/4,0x94b8d0,-.02,.42); scene.add(gridFine);
    gridMajor=makeGrid(U,0x5a8db4,0,.55); scene.add(gridMajor);
    ghost=new THREE.Mesh(new THREE.CylinderGeometry(.46,.46,.14,24),new THREE.MeshBasicMaterial({color:document.body.dataset.theme==="oscillo"?0x28F0B4:0xFF6A2B,transparent:true,opacity:.45}));
    ghost.visible=false; scene.add(ghost);
    viaGhost=new THREE.Mesh(new THREE.CylinderGeometry(.08,.08,1,16),new THREE.MeshBasicMaterial({color:document.body.dataset.theme==="oscillo"?0xFFC83D:0x1ED8C8,transparent:true,opacity:.7}));
    viaGhost.visible=false; scene.add(viaGhost);
    _GEO={
      qBase:new THREE.CylinderGeometry(.45,.49,.13,6),
      qArm1:new THREE.BoxGeometry(.82,.075,.18),
      qArm2:new THREE.BoxGeometry(.18,.075,.82),
      qBall:new THREE.SphereGeometry(.26,18,12),
      qRing:new THREE.TorusGeometry(.26,.014,8,20),
      dot:new THREE.SphereGeometry(.095,12,8),
      entRing:new THREE.TorusGeometry(.16,.024,8,20),
    };
    HAS_3D=true;
    size();
    applySubstrateVisuals();
  }catch(e){
    drawPreview2D();
  }
}

let probs=[], th=.52, ph=.88, rad=21.5, down=null, lastCamMode="3d";
const layerY=l=>l*layerGap+.12;
const pos=(x,y,l)=>new THREE.Vector3((x-(W-1)/2)*U, layerY(l), (y-(D-1)/2)*U);
const posQ=p=>pos(p[0],p[1],p[2]);
const same=(a,b)=>a[0]===b[0]&&a[1]===b[1]&&a[2]===b[2];
const mat=(c,o={})=>new THREE.MeshPhongMaterial({color:c,shininess:65,...o});

function maxActiveLayer(){
  return Math.max(activeLayer, ...S.q.map(q=>q[2]), ...S.vias.map(v=>Math.max(v.from,v.to)), 1);
}
function draw(){
  if(!HAS_3D)return;
  const cy=(maxActiveLayer()*layerGap)/2;
  cam.position.set(rad*Math.sin(ph)*Math.sin(th), cy+rad*Math.cos(ph), rad*Math.sin(ph)*Math.cos(th));
  cam.lookAt(0,cy,0);
  gl.render(scene,cam);
}
function setCamPreset(mode){
  lastCamMode=mode;
  ["2d","3d","Side"].forEach(m=>$("cam"+m).classList.toggle("on",m.toLowerCase()===mode));
  const stackH=maxActiveLayer()*layerGap;
  if(mode==="2d"){th=0.001;ph=0.025;rad=Math.max(23,18+stackH*1.4);}
  else if(mode==="3d"){th=0.52;ph=0.88;rad=Math.max(21,16+stackH*1.6);}
  else{th=0.0;ph=1.48;rad=Math.max(20,15+stackH*1.9);}
  draw(); checkCoach();
}
$("cam2d").onclick=()=>setCamPreset("2d");
$("cam3d").onclick=()=>setCamPreset("3d");
$("camSide").onclick=()=>setCamPreset("side");
const zoom=f=>{rad=Math.min(90,Math.max(7,rad*f));draw()};
$("zoomIn").onclick=()=>zoom(.85);
$("zoomOut").onclick=()=>zoom(1.18);

function viaOffsetAt(x,y,lo,hi){
  const hasQ=S.q.some(q=>q[0]===x&&q[1]===y&&q[2]>=lo&&q[2]<=hi);
  return hasQ ? [0.46, 0.46] : [0, 0];
}

function tintHex(h){if(document.body.dataset.theme!=="oscillo")return h;const c=new THREE.Color(h);const o={h:0,s:0,l:0};c.getHSL(o);c.setHSL(.45,Math.min(.78,o.s*.75),o.l);return c.getHex();}
function addPlatedVia(x,y,lFrom,lTo,viaIndex=-1,isAuto=false){
  const lo=Math.min(lFrom,lTo), hi=Math.max(lFrom,lTo);
  if(lo===hi)return;
  const [ox,oz]=viaOffsetAt(x,y,lo,hi);
  const baseLo=pos(x,y,lo), baseHi=pos(x,y,hi);
  const vx=baseLo.x+ox, vz=baseLo.z+oz;
  const h=baseHi.y-baseLo.y;
  const viaCol=document.body.dataset.theme==="oscillo"?0x28F0B4:isAuto?0xF59E0B:0xFBBF24, padCol=document.body.dataset.theme==="oscillo"?0x14B88A:0xD97706;

  const barrel=new THREE.Mesh(new THREE.CylinderGeometry(.065,.065,h,16),new THREE.MeshPhongMaterial({color:viaCol,shininess:100,emissive:0x2E1F08,emissiveIntensity:.3}));
  barrel.position.set(vx,(baseLo.y+baseHi.y)/2,vz);
  if(viaIndex>=0) barrel.userData.via=viaIndex;
  grp.add(barrel);

  [lo,hi].forEach(lv=>{
    if(!layerVis[lv])return;
    const py=layerY(lv)+.025;
    const pad=new THREE.Mesh(new THREE.CylinderGeometry(.16,.16,.04,18),new THREE.MeshPhongMaterial({color:padCol,shininess:110}));
    pad.position.set(vx,py,vz);
    const hole=new THREE.Mesh(new THREE.CylinderGeometry(.055,.055,.052,14),new THREE.MeshBasicMaterial({color:0x0f172a}));
    hole.position.set(vx,py+.004,vz);
    if(viaIndex>=0){pad.userData.via=viaIndex;hole.userData.via=viaIndex;}
    grp.add(pad,hole);
    if(ox!==0 && S.q.some(q=>q[0]===x&&q[1]===y&&q[2]===lv)){
      addFlatTrace(new THREE.Vector3(baseLo.x,py,baseLo.z),new THREE.Vector3(vx,py,vz),tintHex(getL(lv).hex));
    }
  });

  for(let lv=lo+1;lv<hi;lv++){
    if(!layerVis[lv])continue;
    const anti=new THREE.Mesh(new THREE.RingGeometry(.09,.17,18),new THREE.MeshBasicMaterial({color:0x0f172a,side:THREE.DoubleSide,transparent:true,opacity:.8}));
    anti.rotation.x=-Math.PI/2; anti.position.set(vx,layerY(lv)+.01,vz);
    grp.add(anti);
  }
}

function getCollisionForEdge(a,b){
  if(!matState||!matState.collision_edges)return null;
  return matState.collision_edges.find(c=>(c.a===a&&c.b===b)||(c.a===b&&c.b===a))||null;
}

function addFlatTrace(p1,p2,colorHex,edgeIdx=-1,isColliding=false){
  const d=p2.clone().sub(p1), len=d.length();
  if(len<1e-4)return;
  const w=isColliding?.19:.13, h=isColliding?.075:.045;
  const matOpt=isColliding?{color:document.body.dataset.theme==="oscillo"?0xFF7A90:0xFB7185,emissive:document.body.dataset.theme==="oscillo"?0x591A26:0x7f1d1d,emissiveIntensity:.45,shininess:95}:{color:colorHex,shininess:85};
  const trace=new THREE.Mesh(new THREE.BoxGeometry(w,h,len),new THREE.MeshPhongMaterial(matOpt));
  trace.position.copy(p1).add(p2).multiplyScalar(.5);
  trace.lookAt(p2);
  if(edgeIdx>=0){trace.userData.edge=edgeIdx; trace.userData.colliding=isColliding;}
  grp.add(trace);
}

function addManhattanRoute(aPt,bPt,layerId,edgeIdx=-1,isColliding=false){
  const y=layerY(layerId)+.02;
  const u=new THREE.Vector3(aPt.x,y,aPt.z), v=new THREE.Vector3(bPt.x,y,bPt.z);
  const col=isColliding?(document.body.dataset.theme==="oscillo"?0xFF7A90:0xFB7185):tintHex(getL(layerId).hex);
  if(Math.abs(u.x-v.x)<0.05 || Math.abs(u.z-v.z)<0.05){
    addFlatTrace(u,v,col,edgeIdx,isColliding);
  }else{
    const mid=new THREE.Vector3(v.x,y,u.z);
    addFlatTrace(u,mid,col,edgeIdx,isColliding); addFlatTrace(mid,v,col,edgeIdx,isColliding);
    const corner=new THREE.Mesh(new THREE.CylinderGeometry(isColliding?.10:.075,isColliding?.10:.075,.06,12),new THREE.MeshPhongMaterial({color:col}));
    corner.position.copy(mid);
    if(edgeIdx>=0){corner.userData.edge=edgeIdx; corner.userData.colliding=isColliding;}
    grp.add(corner);
  }
}

function disposeGroup(g){
  g.children.forEach(o=>{if(o.geometry&&!o.userData.sharedGeo)o.geometry.dispose();if(o.material)o.material.dispose()});
  g.clear();
}

function chip(){
  if(!HAS_3D){drawPreview2D();return;}
  disposeGroup(grp); disposeGroup(layerPlanes); disposeGroup(beams); disposeGroup(arrows);
  const isDark=document.body.classList.contains("dark");
  const entC=new THREE.Color((getComputedStyle(document.body).getPropertyValue("--ent")||"#4F6BB5").trim());
  const isTerm=document.body.dataset.theme==="oscillo";
  const lHex=L=>{const c=new THREE.Color(L.hex);if(isDark)c.lerp(new THREE.Color(0xffffff),.22);if(isTerm){const h={h:0,s:0,l:0};c.getHSL(h);c.setHSL(.39,Math.min(.75,h.s*.7),h.l);}return c.getHex();};
  const now=T[k], activeGate=k>0?ordered()[k-1]:null;
  const activeQs=new Set(activeGate?activeGate.q:[]);

  const usedLayers=new Set([activeLayer,...S.q.map(q=>q[2])]);
  S.vias.forEach(v=>{usedLayers.add(v.from);usedLayers.add(v.to)});
  S.layers.forEach(L=>{
    if(!layerVis[L.id] || (!usedLayers.has(L.id) && L.id>0) || L.id===0) return;
    const y=layerY(L.id)-.05, isAct=L.id===activeLayer;
    const planeGeo=new THREE.PlaneGeometry(W*U+1.2,D*U+1.2);
    const plane=new THREE.Mesh(planeGeo,new THREE.MeshBasicMaterial({color:lHex(L),transparent:true,opacity:isAct?.10:.035,side:THREE.DoubleSide,depthWrite:false}));
    plane.rotation.x=-Math.PI/2; plane.position.y=y;
    const border=new THREE.LineSegments(new THREE.EdgesGeometry(planeGeo),new THREE.LineBasicMaterial({color:lHex(L),transparent:true,opacity:isAct?.85:.3}));
    border.rotation.x=-Math.PI/2; border.position.y=y;
    layerPlanes.add(plane,border);
    if(isAct) layerPlanes.add(makeGrid(U,lHex(L),y+.005,.38));
  });

  S.q.forEach((p,i)=>{
    if(!layerVis[p[2]])return;
    const L=getL(p[2]);
    const isSel=i===pick||(pend&&pend.w===i), isAct=activeQs.has(i);
    const padCol=isSel?(document.body.dataset.theme==="oscillo"?0xFFC83D:0xFF6A2B):isAct?(document.body.dataset.theme==="oscillo"?0x28F0B4:0x1ED8C8):lHex(L);
    const pt=posQ(p);

    const base=new THREE.Mesh(_GEO.qBase,mat(padCol)); base.userData.sharedGeo=true;
    const arm1=new THREE.Mesh(_GEO.qArm1,mat(padCol)); arm1.userData.sharedGeo=true;
    const arm2=new THREE.Mesh(_GEO.qArm2,mat(padCol)); arm2.userData.sharedGeo=true;
    const p1=probs[i]||0;
    const coreCol=new THREE.Color(isTerm?0x0C2E18:isDark?0x1e3a4c:0xe2eff8).lerp(new THREE.Color(isTerm?0x3EE96E:0xC2543B),p1);
    const ball=new THREE.Mesh(_GEO.qBall,new THREE.MeshPhongMaterial({color:coreCol,transparent:true,opacity:.55,shininess:80})); ball.userData.sharedGeo=true;
    const ring=new THREE.Mesh(_GEO.qRing,new THREE.MeshBasicMaterial({color:lHex(L),transparent:true,opacity:.65})); ring.userData.sharedGeo=true;
    base.position.copy(pt);
    arm1.position.set(pt.x,pt.y+.055,pt.z); arm2.position.set(pt.x,pt.y+.055,pt.z);
    ball.position.set(pt.x,pt.y+.40,pt.z); ring.position.copy(ball.position); ring.rotation.x=Math.PI/2;
    base.userData.i=arm1.userData.i=arm2.userData.i=ball.userData.i=i;
    grp.add(base,arm1,arm2,ball,ring);
  });

  const renderedViaKeys=new Set();
  S.vias.forEach((v,idx)=>{
    if(!layerVis[v.from] && !layerVis[v.to])return;
    addPlatedVia(v.x,v.y,v.from,v.to,idx,false);
    renderedViaKeys.add(`${v.x},${v.y},${Math.min(v.from,v.to)},${Math.max(v.from,v.to)}`);
  });

  S.e.forEach(([a,b],eIdx)=>{
    const qa=S.q[a], qb=S.q[b];
    if(!qa||!qb||(!layerVis[qa[2]]&&!layerVis[qb[2]]))return;
    const pa=posQ(qa), pb=posQ(qb);
    const isCol=!!getCollisionForEdge(a,b);
    if(qa[2]===qb[2]){
      addManhattanRoute(pa,pb,qa[2],eIdx,isCol);
    }else if(qa[0]===qb[0] && qa[1]===qb[1]){
      const lo=Math.min(qa[2],qb[2]), hi=Math.max(qa[2],qb[2]);
      const key=`${qa[0]},${qa[1]},${lo},${hi}`;
      if(!renderedViaKeys.has(key)){addPlatedVia(qa[0],qa[1],lo,hi,-1,true); renderedViaKeys.add(key);}
      if(isCol) addFlatTrace(pa,pb,0xdc2626,eIdx,true);
    }else{
      const lo=Math.min(qa[2],qb[2]), hi=Math.max(qa[2],qb[2]);
      const [ox,oz]=viaOffsetAt(qb[0],qb[1],lo,hi);
      addManhattanRoute(pa,new THREE.Vector3(pb.x+ox, layerY(qa[2]), pb.z+oz),qa[2],eIdx,isCol);
      const key=`${qb[0]},${qb[1]},${lo},${hi}`;
      if(!renderedViaKeys.has(key)){addPlatedVia(qb[0],qb[1],lo,hi,-1,true); renderedViaKeys.add(key);}
    }
  });

  if(now && now.bloch){
    S.q.forEach((q,i)=>{
      if(!layerVis[q[2]])return;
      const b=now.bloch[i]; if(!b)return;
      const v=new THREE.Vector3(b[0],b[2],b[1]), len=v.length();
      const o=posQ(q); o.y+=.40;
      if(len>.05) arrows.add(new THREE.ArrowHelper(v.normalize(),o,.20+len*.42,isDark?0xffffff:0x0f172a,.17,.10));
      else{
        const dot=new THREE.Mesh(_GEO.dot,new THREE.MeshBasicMaterial({color:entC.clone().lerp(new THREE.Color(0xffffff),.4)}));
        dot.userData.sharedGeo=true; dot.position.copy(o); arrows.add(dot);
      }
    });
    (now.entanglement||[]).forEach(item=>{
      const [a,b,strength]=item;
      if(!S.q[a]||!S.q[b]||!layerVis[S.q[a][2]]||!layerVis[S.q[b][2]])return;
      const u=posQ(S.q[a]).add(new THREE.Vector3(0,.40,0)), v=posQ(S.q[b]).add(new THREE.Vector3(0,.40,0));
      const d=v.clone().sub(u), len=d.length(); if(len<1e-4)return;
      const mid=u.clone().add(v).multiplyScalar(.5), qrot=new THREE.Quaternion().setFromUnitVectors(new THREE.Vector3(0,1,0),d.clone().normalize());
      const core=new THREE.Mesh(new THREE.CylinderGeometry(.038+.036*strength,.038+.036*strength,len,14),new THREE.MeshBasicMaterial({color:entC,transparent:true,opacity:.72+.28*strength}));
      core.position.copy(mid); core.quaternion.copy(qrot); beams.add(core);
      const halo=new THREE.Mesh(new THREE.CylinderGeometry(.085+.055*strength,.085+.055*strength,len,14),new THREE.MeshBasicMaterial({color:entC.clone().lerp(new THREE.Color(0xffffff),.45),transparent:true,opacity:.18+.28*strength}));
      halo.position.copy(mid); halo.quaternion.copy(qrot); beams.add(halo);
      [u,v].forEach(pt=>{
        const ring=new THREE.Mesh(_GEO.entRing,new THREE.MeshBasicMaterial({color:entC,transparent:true,opacity:.85}));
        ring.userData.sharedGeo=true; ring.position.copy(pt); ring.rotation.x=Math.PI/2; beams.add(ring);
      });
    });
  }
  draw();
}

function inspectElement(kind,idx){
  const box=$("floatInsp");
  if(kind==="q" && S.q[idx]){
    const p=S.q[idx], L=getL(p[2]);
    const f=matState&&matState.qubit_freqs&&matState.qubit_freqs[idx]?matState.qubit_freqs[idx]+" GHz":"--";
    const deg=S.e.filter(e=>e.includes(idx)).length;
    const p1=((probs[idx]||0)*100).toFixed(1);
    const b=(T[k]&&T[k].bloch&&T[k].bloch[idx])||[0,0,1];
    $("fiTitle").innerHTML=`Qubit q${idx} <span class="badge" style="background:${L.color}22;color:${L.color}">${L.code}</span>`;
    $("fiBody").innerHTML=`
      <div class="fRow"><span>Position</span><b>(${p[0]}, ${p[1]})</b></div>
      <div class="fRow"><span>Frequency f01</span><b>${f}</b></div>
      <div class="fRow"><span>Couplers</span><b>${deg}</b></div>
      <div class="fRow"><span>P(|1&gt;)</span><b>${p1}%</b></div>
      <div class="fRow"><span>Bloch (x,y,z)</span><b>${b.map(v=>v.toFixed(2)).join(",")}</b></div>
      <div style="margin-top:7px;display:flex;gap:5px">
        <button id="fiLayerUp" style="flex:1;padding:3px">Layer +</button>
        <button id="fiDel" style="flex:1;padding:3px;color:var(--bad)">Delete</button>
      </div>`;
    box.style.display="block";
    $("fiLayerUp").onclick=()=>{
      save();
      const nextL=(S.q[idx][2]+1)%S.layers.length;
      if(!S.q.some((q,j)=>j!==idx&&q[0]===p[0]&&q[1]===p[1]&&q[2]===nextL)){S.q[idx][2]=nextL;change();inspectElement("q",idx);}
      else say(`Spot (${p[0]},${p[1]}) on M${nextL+1} is occupied.`);
    };
    $("fiDel").onclick=()=>{const prev=tool;tool="erase";act({i:idx,via:-1,cell:null});tool=prev;box.style.display="none";};
  }else if(kind==="via" && S.vias[idx]){
    const v=S.vias[idx], lPh=v.type==="tsv"?28:v.type==="airbridge"?7.5:12;
    $("fiTitle").innerHTML=`Plated VIA #${idx}`;
    $("fiBody").innerHTML=`
      <div class="fRow"><span>Type</span><b>${v.type}</b></div>
      <div class="fRow"><span>Grid</span><b>(${v.x}, ${v.y})</b></div>
      <div class="fRow"><span>Span</span><b>${getL(v.from).code} &harr; ${getL(v.to).code}</b></div>
      <div class="fRow"><span>Inductance</span><b>${lPh} pH</b></div>
      <button id="fiDelV" style="width:100%;margin-top:7px;padding:3px;color:var(--bad)">Delete VIA</button>`;
    box.style.display="block";
    $("fiDelV").onclick=()=>{save();S.vias.splice(idx,1);box.style.display="none";change()};
  }else if(kind==="edge" && S.e[idx]){
    const [a,b]=S.e[idx];
    const col=getCollisionForEdge(a,b);
    const fa=matState&&matState.qubit_freqs&&matState.qubit_freqs[a]?matState.qubit_freqs[a]:null;
    const fb=matState&&matState.qubit_freqs&&matState.qubit_freqs[b]?matState.qubit_freqs[b]:null;
    const dfMhz=fa&&fb?Math.abs(fa-fb)*1000:null;
    $("fiTitle").innerHTML=col
      ? `Colliding Coupler q${a}-q${b} <span class="badge" style="background:color-mix(in srgb,var(--bad) 18%,var(--panel));color:var(--bad)">Collision</span>`
      : `Coupler q${a}-q${b}`;
    $("fiBody").innerHTML=`
      <div class="fRow"><span>q${a} f01</span><b>${fa?fa+" GHz":"--"}</b></div>
      <div class="fRow"><span>q${b} f01</span><b>${fb?fb+" GHz":"--"}</b></div>
      <div class="fRow"><span>Detuning |df|</span><b>${dfMhz!==null?dfMhz.toFixed(0)+" MHz":"--"}</b></div>
      ${col?`<div class="warn" style="margin-top:6px">${col.reason}</div>
      <div style="margin-top:7px;display:flex;flex-direction:column;gap:5px">
        <button id="fiFixEdge" type="button" class="primary" style="width:100%;padding:5px">Fix: Set q${b} to ${col.suggested_freq_b} GHz</button>
        <button id="fiAutoAll" type="button" style="width:100%;padding:5px">Auto-Tune All Qubits</button>
      </div>`:`<div style="margin-top:6px;font-size:12px;color:var(--muted)">No frequency collision on this coupler.</div>`}`;
    box.style.display="block";
    if(col){
      $("fiFixEdge").onclick=()=>{
        save();
        if(!S.freqs||S.freqs.length<S.q.length) S.freqs=[...(matState.qubit_freqs||[])];
        S.freqs[b]=col.suggested_freq_b;
        updateMaterials(true).then(()=>{
          say(`Detuned q${b} to ${col.suggested_freq_b} GHz. Collisions remaining: ${matState.collisions.length}.`);
          inspectElement("edge",idx);
        });
      };
      $("fiAutoAll").onclick=()=>{$("autoTune").click(); box.style.display="none";};
    }
  }
}
$("fiClose").onclick=()=>$("floatInsp").style.display="none";

function pickAt(e){
  const r=view.getBoundingClientRect();
  ray.setFromCamera({x:(e.clientX-r.left)/r.width*2-1,y:1-(e.clientY-r.top)/r.height*2},cam);
  scene.updateMatrixWorld();
  const hits=ray.intersectObjects(grp.children);
  const qHit=hits.find(h=>h.object.userData.i!==undefined);
  const vHit=hits.find(h=>h.object.userData.via!==undefined);
  const eHit=hits.find(h=>h.object.userData.edge!==undefined);
  const g=new THREE.Vector3();
  const on=ray.ray.intersectPlane(new THREE.Plane(new THREE.Vector3(0,1,0),-layerY(activeLayer)),g);
  const x=Math.round(g.x/U+(W-1)/2), y=Math.round(g.z/U+(D-1)/2);
  return {i:qHit?qHit.object.userData.i:-1, via:vHit?vHit.object.userData.via:-1, edge:eHit?eHit.object.userData.edge:-1, cell:on&&x>=0&&x<W&&y>=0&&y<D?[x,y,activeLayer]:null};
}
function getViaSpan(){
  const f=+$("viaFrom").value, t=+$("viaTo").value;
  if(f===t) return [Math.min(f,S.layers.length-2), Math.min(f+1,S.layers.length-1)];
  return [Math.min(f,t), Math.max(f,t)];
}

function act({i,via,edge=-1,cell}){
  if(tool==="qubit"){
    const p=cell;
    if(!p)return say("Drop inside the workplane grid to place a qubit.");
    if(S.q.some(q=>same(q,p)))return say(`Grid (${p[0]},${p[1]}) on ${getL(p[2]).code} already has a qubit.`);
    if(S.q.length>=24)return say("24 qubits max on 3D Studio (use Code Lab for up to 100Q).");
    save();
    const n=S.q.length;
    const dists=S.q.map(q=>Math.abs(q[0]-p[0])+Math.abs(q[1]-p[1])+Math.abs(q[2]-p[2])*1.2);
    if(dists.length){
      const mn=Math.min(...dists);
      dists.forEach((d,idx)=>{if(d<=1.25 || (d===mn && dists.indexOf(mn)===idx))S.e.push([idx,n])});
    }
    S.q.push(p); inspectElement("q",n); return change();
  }
  if(tool==="via"){
    const xy=i>=0?[S.q[i][0],S.q[i][1]]:cell?[cell[0],cell[1]]:null;
    if(!xy)return say("Drop onto a grid pad or qubit to place a VIA.");
    const [from,to]=getViaSpan();
    if(from===to)return say("Pick two different layers in From / To.");
    const type=$("viaTech").value;
    if(S.vias.some(v=>v.x===xy[0]&&v.y===xy[1]&&v.from===from&&v.to===to))return say("A VIA already spans those layers here.");
    save(); S.vias.push({x:xy[0],y:xy[1],from,to,type});
    const qA=S.q.findIndex(q=>q[0]===xy[0]&&q[1]===xy[1]&&q[2]===from);
    const qB=S.q.findIndex(q=>q[0]===xy[0]&&q[1]===xy[1]&&q[2]===to);
    if(qA>=0 && qB>=0 && !S.e.some(e=>e.includes(qA)&&e.includes(qB))) S.e.push([qA,qB]);
    inspectElement("via",S.vias.length-1); return change();
  }
  if(tool==="erase"){
    if(via>=0){save();S.vias.splice(via,1);$("floatInsp").style.display="none";say("Removed VIA.");return change()}
    if(i>=0){
      if(S.q.length<2)return say("Keep at least 1 qubit on the chip.");
      save(); const mv=idx=>idx>i?idx-1:idx;
      S.q.splice(i,1); S.e=S.e.filter(e=>!e.includes(i)).map(e=>e.map(mv));
      S.g=S.g.filter(g=>!g.q.includes(i)).map(g=>({...g,q:g.q.map(mv)}));
      if(S.freqs)S.freqs.splice(i,1);
      pick=pend=null; $("floatInsp").style.display="none"; return change();
    }
    return;
  }
  if(tool==="select"){
    if(via>=0 && i<0){inspectElement("via",via);return}
    if(edge>=0 && i<0){inspectElement("edge",edge);return}
    if(i<0){pick=pend=null;$("floatInsp").style.display="none";return chip()}
    inspectElement("q",i);
    if(pick===null||pick===i){pick=pick===i?null:i;return chip()}
    save();
    const idx=S.e.findIndex(e=>e.includes(i)&&e.includes(pick));
    if(idx<0){
      S.e.push([pick,i]);
      const qa=S.q[pick], qb=S.q[i];
      if(qa[2]!==qb[2]){
        const lo=Math.min(qa[2],qb[2]), hi=Math.max(qa[2],qb[2]);
        if(!S.vias.some(v=>v.x===qb[0]&&v.y===qb[1]&&v.from===lo&&v.to===hi)) S.vias.push({x:qb[0],y:qb[1],from:lo,to:hi,type:$("viaTech").value});
        say(`Routed q${pick} (${getL(qa[2]).code}) to q${i} (${getL(qb[2]).code}) via plated VIA.`);
      }else say(`Connected q${pick} and q${i} on ${getL(qa[2]).code}.`);
    }else{S.e.splice(idx,1); say(`Disconnected q${pick} and q${i}.`);}
    pick=null; return change();
  }
  if(i<0)return;
  if(tool==="ent"){
    if(!pend){pend={w:i};say(`Entangle: q${i} selected: now click the second qubit.`);return chip()}
    const a=pend.w; pend=null; chip();
    if(a===i)return say("Cancelled: click two different qubits.");
    return openEntangleWarning(a,i);
  }
  const last=w=>Math.max(-1,...S.g.filter(g=>g.q.includes(w)).map(g=>g.c));
  let qs=[i];
  if(TWO.includes(tool)){
    if(!pend){pend={w:i};say(`Control q${i} selected: click target qubit.`);return chip()}
    if(pend.w===i){pend=null;return chip()}
    qs=[pend.w,i]; pend=null;
  }
  const c=Math.max(...qs.map(last))+1;
  if(c>=COLS)return say("That wire is full.");
  save(); S.g.push({n:tool,q:qs,c,a:tool[0]==="r"?+$("ang").value:undefined}); change();
}

view.oncontextmenu=e=>e.preventDefault();
view.ondragover=e=>e.preventDefault();
view.ondrop=e=>{e.preventDefault();act(pickAt(e));if(["qubit","via"].includes(tool))setTool("select")};
view.onpointerdown=e=>{down={x:e.clientX,y:e.clientY,px:e.clientX,py:e.clientY,hit:pickAt(e),moved:false,orbit:e.button===2}};
addEventListener("pointermove",e=>{
  if(!HAS_3D)return;
  if(!down){
    if(activeTab!=="bench")return;
    const r=view.getBoundingClientRect();
    const inside=e.clientX>=r.left&&e.clientX<=r.right&&e.clientY>=r.top&&e.clientY<=r.bottom;
    if(!inside){if(ghost.visible||viaGhost.visible){ghost.visible=viaGhost.visible=false;draw()}return}
    if(tool==="qubit"){
      const h=pickAt(e), ok=h.cell&&!S.q.some(q=>same(q,h.cell));
      ghost.visible=!!ok; viaGhost.visible=false;
      if(ok){ghost.position.copy(posQ(h.cell)); ghost.material.color.setHex(getL(activeLayer).hex);}
      draw();
    }else if(tool==="via"){
      const h=pickAt(e), xy=h.i>=0?[S.q[h.i][0],S.q[h.i][1]]:h.cell?[h.cell[0],h.cell[1]]:null;
      const [lo,hi]=getViaSpan(); ghost.visible=false;
      if(xy&&lo!==hi){
        const [ox,oz]=viaOffsetAt(xy[0],xy[1],lo,hi), pLo=pos(xy[0],xy[1],lo), pHi=pos(xy[0],xy[1],hi);
        viaGhost.scale.set(1,Math.max(.1,pHi.y-pLo.y),1);
        viaGhost.position.set(pLo.x+ox,(pLo.y+pHi.y)/2,pLo.z+oz); viaGhost.visible=true;
      }else viaGhost.visible=false;
      draw();
    }else if(ghost.visible||viaGhost.visible){ghost.visible=viaGhost.visible=false;draw()}
    return;
  }
  if(Math.hypot(e.clientX-down.x,e.clientY-down.y)>5)down.moved=true;
  const carry=down.moved&&!down.orbit&&tool==="select"&&down.hit.i>=0;
  if(carry){
    const h=pickAt(e), origL=S.q[down.hit.i][2];
    const p=h.cell?[h.cell[0],h.cell[1],origL]:null;
    const ok=p&&!S.q.some((q,idx)=>idx!==down.hit.i&&same(q,p));
    down.to=ok?p:null; ghost.visible=!!ok; if(ok)ghost.position.copy(posQ(p)); draw();
  }else if(down.moved){
    ["2d","3d","Side"].forEach(m=>$("cam"+m).classList.remove("on"));
    th-=(e.clientX-down.px)/185;
    ph=Math.min(1.54,Math.max(.025,ph-(e.clientY-down.py)/185));
    draw();
  }
  down.px=e.clientX; down.py=e.clientY;
});
addEventListener("pointerup",()=>{
  if(!down)return; const d=down; down=null; if(HAS_3D&&ghost)ghost.visible=false;
  if(!d.moved&&!d.orbit)act(d.hit);
  else if(d.to){save();S.q[d.hit.i]=d.to;change()}
  else draw();
});
view.onwheel=e=>{e.preventDefault();zoom(e.deltaY>0?1.1:.9)};

addEventListener("keydown",e=>{
  if(e.key==="Escape"){$("guideModal").style.display="none";$("entModal").style.display="none";closeEntWarn();$("floatInsp").style.display="none";return}
  if(["INPUT","SELECT","TEXTAREA"].includes(document.activeElement.tagName))return;
  if(e.key==="1")setTool("select");
  else if(e.key==="2")setTool("qubit");
  else if(e.key==="3")setTool("via");
  else if(e.key==="4")setTool("erase");
  else if(e.key===" "){e.preventDefault();$("play").click()}
  else if(e.key.toLowerCase()==="r")setCamPreset("3d");
  else if((e.ctrlKey||e.metaKey)&&e.key.toLowerCase()==="z"){$("undo").click()}
});

// ---- Code Export ----
function qasm(){
  return ["OPENQASM 3.0;",`qubit[${S.q.length}] q;`,...ordered().map(g=>`${g.n}${g.a!==undefined?`(${(g.a*Math.PI/180).toFixed(6)})`:""} ${g.q.map(idx=>`q[${idx}]`).join(", ")};`)].join("\n");
}
function qiskitCode(){
  const lines=["from qiskit import QuantumCircuit",`qc = QuantumCircuit(${S.q.length})`];
  ordered().forEach(g=>{
    if(g.a!==undefined) lines.push(`qc.${g.n}(${(g.a*Math.PI/180).toFixed(4)}, ${g.q.join(", ")})`);
    else lines.push(`qc.${g.n}(${g.q.join(", ")})`);
  });
  lines.push("qc.measure_all()");
  return lines.join("\n");
}
function renderCode(){$("code").textContent=codeFmt==="qasm"?qasm():qiskitCode()}
$("codeQasm").onclick=()=>{codeFmt="qasm";$("codeQasm").classList.add("on-pill");$("codeQiskit").classList.remove("on-pill");renderCode()};
$("codeQiskit").onclick=()=>{codeFmt="qiskit";$("codeQiskit").classList.add("on-pill");$("codeQasm").classList.remove("on-pill");renderCode()};
$("copyCode").onclick=()=>{navigator.clipboard&&navigator.clipboard.writeText($("code").textContent);say("Copied "+codeFmt.toUpperCase()+" code to clipboard.")};

// ---- Simulation, Ket & Entanglement ----
function phaseColor(r){const deg=((r*180/Math.PI)%360+360)%360;const th=document.body.dataset.theme;if(th==="oscillo")return `hsl(162,78%,${(36+deg/360*30).toFixed(0)}%)`;const dk=th==="jetage"||th==="starlite";return `hsl(${deg.toFixed(0)},${dk?68:62}%,${dk?62:48}%)`;}
function bars(res){
  $("out").innerHTML=res.slice(0,12).map(([key,p,ph,idealP])=>`
    <div class="row"><span>|${key}&gt;</span>
    <div class="barwrap">
      <i style="width:${Math.min(100,p*100)}%;background:${ph!==undefined?phaseColor(ph):"var(--accent)"}"></i>
      ${idealP!==undefined?`<b style="left:${Math.min(99,idealP*100)}%"></b>`:""}
    </div><span>${(p*100).toFixed(1)}%</span></div>`).join("");
}

function renderEntanglementUI(now){
  const ent=(now&&now.entanglement)||[];
  const maxE=Math.min(1,Math.max(0,(now&&now.max_entanglement)||0));
  const maxC=(now&&now.max_concurrence!==undefined)?now.max_concurrence:maxE;
  const maxS=(now&&now.max_chsh!==undefined)?now.max_chsh:0;
  const pct=Math.round(maxE*100);
  const fill=$("entBarFill");
  if(fill){fill.style.width=pct+"%";fill.classList.toggle("live",pct>5);}
  if($("entPct"))$("entPct").textContent=pct+"%";
  if($("entMetrics"))$("entMetrics").textContent=`C=${maxC.toFixed(2)} · CHSH S=${maxS.toFixed(2)}`;
  if($("entBellTag")){
    const tag=$("entBellTag");
    if(maxS>2.01){tag.textContent="Bell Nonlocal";tag.style.display="inline-block";}
    else if(ent.length>=2&&maxC<0.05){tag.textContent="Multipartite";tag.style.display="inline-block";}
    else tag.style.display="none";
  }
  if($("entPairs")){
    $("entPairs").innerHTML=ent.slice(0,5).map(it=>`<span class="entPairChip">q${it[0]}&harr;q${it[1]} ${Math.round(it[2]*100)}%</span>`).join("");
  }
  const banner=$("entBanner");
  if(banner)banner.classList.toggle("active",ent.length>0);
  if($("entText")){
    $("entText").textContent=ent.length?"": "0% (no 2Q entangling gate active yet): click ENT + 2 qubits, or place H then CNOT";
  }
  const n=S.q.length;
  if(n>7){$("entMap").textContent="Pairwise matrix shown for <= 7 qubits (ENT bar still tracks 8-14Q entanglement).";return}
  if(!ent.length){$("entMap").textContent="No entangled pairs yet. Click ENT and select two qubits!";return}
  const map=new Map();
  ent.forEach(it=>{map.set(`${it[0]},${it[1]}`,it[2]);map.set(`${it[1]},${it[0]}`,it[2])});
  let html=`<div class="entGrid" style="grid-template-columns:repeat(${n},1fr)">`;
  for(let r=0;r<n;r++)for(let c=0;c<n;c++){
    const v=r===c?1:(map.get(`${r},${c}`)||0);
    const bg=r===c?"var(--border)":`color-mix(in srgb,var(--ent) ${Math.round((0.14+0.86*v)*100)}%,transparent)`;
    html+=`<div class="entCell" style="background:${bg};color:${v>.35&&r!==c?"var(--ent-fg)":"var(--muted)"}" title="q${r}-q${c}: ${Math.round(v*100)}%">${r===c?"q"+r:v>0.05?Math.round(v*100):"."}</div>`;
  }
  $("entMap").innerHTML=html+"</div>";
}

function show(){
  const now=T[k]; if(!now)return;
  const n=S.q.length;
  probs=(now.bloch||[]).map(b=>(1-b[2])/2);
  let res=[];
  if(now.top) res=now.top.map(([key,p,ph])=>[key,p,ph,undefined]);
  else if(now.p) res=now.p.map((p,i)=>[i.toString(2).padStart(n,"0"),p,now.phases?now.phases[i]:0,now.p_ideal?now.p_ideal[i]:undefined]).filter(r=>r[1]>1e-4||(r[3]&&r[3]>1e-4)).sort((a,b)=>b[1]-a[1]);
  bars(res);
  $("ketBox").textContent=now.ket?`|psi> = ${now.ket}`:`Top state: |${res[0]?res[0][0]:"0"}> (${res[0]?(res[0][1]*100).toFixed(1):100}%)`;
  renderEntanglementUI(now);
  const isEst=!!now.is_estimate;
  $("kFid").textContent=(now.fidelity*100).toFixed(1)+"%"+(isEst?"*":"");
  $("kPur").textContent=now.purity.toFixed(2)+(isEst?"*":"");
  $("kFid").title=isEst?"Rough analytical estimate for noisy runs above 7 qubits":"Exact state fidelity";
  $("kPur").title=isEst?"Rough analytical estimate for noisy runs above 7 qubits":"Exact state purity";
  $("kTime").textContent=Math.round(now.time_ns||0)+" ns";
  const g=k?ordered()[k-1]:null;
  $("at").textContent=`${k}/${T.length-1}${g?" "+g.n.toUpperCase():""}`;
  $("step").value=k; wires(); chip(); checkCoach();
}
function stop(){clearInterval(timer);timer=null;$("play").textContent="Play"}

async function change(topoChanged=true){
  stop(); try{localStorage.qa_v10=JSON.stringify(S)}catch(e){}
  renderLayerStack(); wires(); chip(); renderCode();
  if(topoChanged) updateMaterials(false);
  const me=++seq, p2=+$("p2q").value;
  if(_traceCtrl) try{_traceCtrl.abort();}catch(e){}
  _traceCtrl=new AbortController();
  try{
    const u=await fastPost("/trace",{
      qasm:qasm(), engine:$("noise").checked?"noisy":"ideal", edges:S.e, route_on_chip:$("routedSim").checked,
      t1:+$("t1").value, t2:+$("t2").value, p1q:p2/8, p2q:p2, readout:+$("ro").value, zz_mhz:(+$("zz").value)/1000
    },_traceCtrl.signal);
    if(me!==seq)return;
    T=u.steps; k=T.length-1; $("step").max=k;
    $("engBadge").textContent=u.trace_mode||"Density";
    $("swapsBadge").textContent=u.unroutable?`${u.swaps} SWAPs · ${u.unroutable} unrouted`:`${u.swaps} SWAP${u.swaps===1?"":"s"}`;
    if(u.unroutable) say(`Warning: ${u.unroutable} 2Q gate(s) span disconnected qubits - wire them or add a VIA.`);
    try{if(matState) localStorage.qa_boot_cache_v1=JSON.stringify({sig:JSON.stringify([S.q,S.e,S.vias,S.g]),mat:matState,trace:u});}catch(e){}
    show();
  }catch(e){if(e.name!=="AbortError"&&me===seq){T=[];k=0;$("step").max=0;$("out").innerHTML="";say(e.message)}}
}

// ============================================================================
// INTEGRATED CODE LAB (UP TO 100Q)
// ============================================================================
let labScene=null, labCam=null, labGl=null, labChip=null, labRay=null, labRad=9, labDefRad=9, labTh=0.5, labPh=1.1, labDrag=null, labSeq=0;
function initLab3D(){
  if(labGl) return;
  const lv=$("labView");
  try{
    if(typeof THREE==="undefined") throw new Error("Three.js CDN unavailable");
    labScene=new THREE.Scene();
    labCam=new THREE.PerspectiveCamera(42,1,.1,300);
    labRay=new THREE.Raycaster();
    labGl=new THREE.WebGLRenderer({antialias:true,alpha:true,powerPreference:"high-performance"});
    labGl.setPixelRatio(Math.min(window.devicePixelRatio||1,2));
    lv.innerHTML="";
    lv.appendChild(labGl.domElement);
    labChip=new THREE.Group();
    labScene.add(labChip);
    labScene.add(new THREE.HemisphereLight(0xffffff,0x475569,1.0));
    const dl=new THREE.DirectionalLight(0xffffff,.75); dl.position.set(6,12,8); labScene.add(dl);
    lv.onpointerdown=e=>{labDrag={x:e.clientX,y:e.clientY}};
    lv.onwheel=e=>{e.preventDefault();labRad=Math.min(120,Math.max(4,labRad*(e.deltaY>0?1.12:.88)));labDraw()};
    lv.onpointermove=e=>{
      if(labDrag||!labChip||!labRay||activeTab!=="lab")return;
      const r=lv.getBoundingClientRect();
      labRay.setFromCamera({x:(e.clientX-r.left)/r.width*2-1,y:1-(e.clientY-r.top)/r.height*2},labCam);
      const hit=labRay.intersectObjects(labChip.children).find(h=>h.object.userData.q!==undefined);
      $("labHover").textContent=hit?`q${hit.object.userData.q} · P(|1>)=${(hit.object.userData.p1*100).toFixed(1)}%`:"";
    };
    addEventListener("pointerup",()=>{labDrag=null});
    addEventListener("pointermove",e=>{
      if(!labDrag||activeTab!=="lab")return;
      labTh-=(e.clientX-labDrag.x)/140;
      labPh=Math.min(1.52,Math.max(.1,labPh-(e.clientY-labDrag.y)/140));
      labDrag={x:e.clientX,y:e.clientY};
      labDraw();
    });
  }catch(e){
    lv.innerHTML=`<div style="display:grid;place-items:center;height:100%;padding:24px;text-align:center;color:var(--muted)"><div><b style="color:var(--text)">3D Lattice WebGL unavailable</b><br><small>Simulation results and charts on the left remain fully active.</small></div></div>`;
  }
}
function labDraw(){
  if(!labGl)return;
  labCam.position.set(labRad*Math.sin(labPh)*Math.sin(labTh), labRad*Math.cos(labPh), labRad*Math.sin(labPh)*Math.cos(labTh));
  labCam.lookAt(0,0,0);
  labGl.render(labScene,labCam);
}
function labSize(){
  if(!labGl)return;
  const lv=$("labView"), w=Math.max(100,lv.clientWidth), h=Math.max(100,lv.clientHeight);
  labGl.setSize(w,h); labCam.aspect=w/h; labCam.updateProjectionMatrix(); labDraw();
}
$("labCamReset").onclick=()=>{labTh=0.5;labPh=1.1;labRad=labDefRad;labDraw()};
$("labZoomIn").onclick=()=>{labRad=Math.max(4,labRad*0.84);labDraw()};
$("labZoomOut").onclick=()=>{labRad=Math.min(120,labRad*1.18);labDraw()};

function buildLabChip(d){
  window._lastLabData=d;
  if(!labChip)return;
  disposeGroup(labChip);
  const c=[0,1,2].map(idx=>Math.max(...d.pos.map(p=>p[idx]))/2);
  const atPts=d.pos.map(p=>new THREE.Vector3((p[0]-c[0])*1.6,(p[2]-c[2])*1.4,(p[1]-c[1])*1.6));
  const span=Math.max(3,...atPts.map(v=>v.length()));
  labDefRad=Math.min(85,Math.max(7,span*2.3));
  labRad=labDefRad;
  d.edges.forEach(([a,b])=>{
    if(atPts[a]&&atPts[b]) labChip.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints([atPts[a],atPts[b]]),new THREE.LineBasicMaterial({color:0x5a8db4})));
  });
  const p1Arr=Array.isArray(d.qubit_p1)?d.qubit_p1:null;
  atPts.forEach((v,i)=>{
    let p=0;
    if(p1Arr && p1Arr[i]!==undefined) p=p1Arr[i];
    else for(const [bs,r] of Object.entries(d.result)) if(bs[i]==="1") p+=r.p;
    p=Math.max(0,Math.min(1,p));
    const m=new THREE.Mesh(new THREE.SphereGeometry(.26,20,14),new THREE.MeshPhongMaterial({color:new THREE.Color(0x5A7FB5).lerp(new THREE.Color(0xC98A3E),p),shininess:70}));
    m.position.copy(v); m.userData={q:i,p1:p}; labChip.add(m);
  });
  $("labHover").textContent="";
  labDraw();
}

function fmtBitstr(bs){return bs.length>14?bs.slice(0,6)+"…"+bs.slice(-4):bs}

async function runLabCircuit(){
  const mySeq=++labSeq;
  $("labGo").disabled=true; $("labGo").textContent="Running...";
  $("labInfo").textContent="Running simulation...";
  $("labPlot").style.display="none";
  const t0=performance.now();
  try{
    const eng=$("labEng").value, p2=+$("p2q").value;
    const payload={
      qasm:$("labSrc").value, engine:eng, shots:+$("labShots").value,
      t1:+$("t1").value, t2:+$("t2").value, p1q:p2/8, p2q:p2, readout:+$("ro").value, zz_mhz:(+$("zz").value)/1000
    };
    const r=await fetch("/run",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(payload)});
    const d=await r.json();
    if(mySeq!==labSeq)return;
    if(!r.ok)throw Error(typeof d.detail==="string"?d.detail:"Invalid circuit");
    const ms=Math.round(performance.now()-t0);
    const extra=d.purity!==undefined?` · purity ${d.purity.toFixed(3)} · ${Math.round(d.duration_ns||0)} ns`:"";
    const unrt=d.unroutable?` · ${d.unroutable} unroutable`:"";
    const note=d.note?`: ${d.note}`:"";
    $("labInfo").textContent=`Done in ${ms} ms · ${d.pos.length} qubits · ${d.swaps} SWAPs on 3D lattice${extra}${unrt}.${note}`;
    $("labOut").innerHTML=Object.entries(d.result).sort((a,b)=>b[1].p-a[1].p).slice(0,16).map(([bs,v])=>`
      <div class="row"><button type="button" class="lab-bs" style="border:0;background:transparent;padding:0;text-align:left" title="|${bs}> (${v.c} shots): click to copy" onclick="navigator.clipboard&&navigator.clipboard.writeText('${bs}')">|${fmtBitstr(bs)}&gt;</button><div class="barwrap"><i style="width:${Math.min(100,v.p*100).toFixed(1)}%;background:var(--accent)"></i></div><span>${(v.p*100).toFixed(1)}%</span></div>`).join("");
    buildLabChip(d);
  }catch(e){
    if(mySeq===labSeq){$("labInfo").textContent="Error: "+e.message; $("labOut").innerHTML="";}
  }finally{
    if(mySeq===labSeq){$("labGo").disabled=false; $("labGo").textContent="Run Circuit";}
  }
}
$("labGo").onclick=runLabCircuit;
$("labSrc").addEventListener("keydown",e=>{if((e.ctrlKey||e.metaKey)&&e.key==="Enter"){e.preventDefault();runLabCircuit()}});

function plotLab(series,labels,note,errs=null){
  const cs=getComputedStyle(document.body);
  const axis=cs.getPropertyValue("--chart-axis"), sub=cs.getPropertyValue("--chart-sub");
  const cols=["var(--accent)","var(--ent)","var(--good)","var(--bad)"];
  let all=series.flat();
  if(errs) series.forEach((s,i)=>s.forEach((v,idx)=>{const er=(errs[i]&&errs[i][idx])||0; all.push(Math.max(0,v-er),v+er);}));
  const lo=Math.min(...all), hi=Math.max(...all), span=hi-lo||1;
  $("labPlot").style.display="block";
  const px=(idx,len)=>34+idx*276/Math.max(1,len-1);
  const py=v=>134-(v-lo)/span*106;
  const lines=series.map((s,i)=>{
    let svg=`<polyline fill="none" stroke-width="2" stroke="${cols[i%4]}" points="${s.map((v,idx)=>`${px(idx,s.length)},${py(v)}`).join(" ")}"/>`;
    if(errs&&errs[i]){
      s.forEach((v,idx)=>{
        const er=errs[i][idx]||0, x=px(idx,s.length), y1=py(v+er), y2=py(Math.max(0,v-er));
        svg+=`<line x1="${x}" y1="${y1}" x2="${x}" y2="${y2}" stroke="${cols[i%4]}" stroke-width="1.3" opacity="0.85"/>`;
        svg+=`<line x1="${x-3}" y1="${y1}" x2="${x+3}" y2="${y1}" stroke="${cols[i%4]}" stroke-width="1.3"/>`;
        svg+=`<line x1="${x-3}" y1="${y2}" x2="${x+3}" y2="${y2}" stroke="${cols[i%4]}" stroke-width="1.3"/>`;
        svg+=`<circle cx="${x}" cy="${py(v)}" r="2.2" fill="${cols[i%4]}"/>`;
      });
    }
    return svg;
  }).join("");
  const leg=(labels||[]).map((lb,i)=>`<text x="${36+i*66}" y="14" fill="${cols[i%4]}" font-size="11" font-family="monospace" font-weight="700">&#9632; ${lb}</text>`).join("");
  $("labPlot").innerHTML=`
    <line x1="34" y1="134" x2="310" y2="134" stroke="${axis}"/><line x1="34" y1="22" x2="34" y2="134" stroke="${axis}"/>
    ${lines}${leg}
    <text x="2" y="30" fill="${sub}" font-size="10" font-family="monospace">${hi.toFixed(2)}</text>
    <text x="2" y="136" fill="${sub}" font-size="10" font-family="monospace">${lo.toFixed(2)}</text>`;
  $("labInfo").textContent=note;
}
$("labDrag").onclick=async()=>{try{const aq=matState?`&alpha_mhz=${encodeURIComponent(matState.alpha_mhz)}`:""; const d=await fastGet("/pulse?method=drag"+aq); plotLab([0,1].map(j=>d.wave.map(w=>w[j])),["I(t)","Q(t)"],`DRAG pulse (alpha=${d.alpha_mhz} MHz): avg gate fidelity ${d.fidelity.toFixed(5)}, leakage ${d.leakage.toExponential(1)}.`)}catch(e){$("labInfo").textContent="Error: "+e.message}};
$("labGrape").onclick=async()=>{try{const aq=matState?`&alpha_mhz=${encodeURIComponent(matState.alpha_mhz)}`:""; const d=await fastGet("/pulse?method=grape"+aq); plotLab([0,1].map(j=>d.wave.map(w=>w[j])),["I(t)","Q(t)"],`Stochastic pulse search (alpha=${d.alpha_mhz} MHz): avg gate fidelity ${d.fidelity.toFixed(5)}, leakage ${d.leakage.toExponential(1)}.`)}catch(e){$("labInfo").textContent="Error: "+e.message}};
$("labQec").onclick=async()=>{try{const d=await fastGet("/qec"); plotLab(Object.values(d.curves),Object.keys(d.curves).map(k=>"d="+k),"Repetition QEC logical error rate (d = 1, 3, 5, 7).")}catch(e){$("labInfo").textContent="Error: "+e.message}};
$("labSurface").onclick=async()=>{try{$("labInfo").textContent="Running Stim + PyMatching surface code (d=3, 5, 7)..."; const d=await fastGet("/surface"); const keys=Object.keys(d.curves); plotLab(keys.map(k=>d.curves[k]),keys,`Stim + PyMatching rotated surface code (${d.shots} shots/pt, 1-sigma error bars, p=${d.p[0]} to ${d.p[d.p.length-1]}).`,keys.map(k=>d.errors[k]))}catch(e){$("labInfo").textContent="Error: "+e.message}};

const LAB_DEMOS={
  Bell:"OPENQASM 3.0;\nqubit[2] q;\nh q[0];\ncx q[0], q[1];",
  GHZ:"OPENQASM 3.0;\nqubit[8] q;\nh q[0];\n"+Array.from({length:7},(_,i)=>`cx q[${i}], q[${i+1}];`).join("\n"),
  Toffoli:"OPENQASM 3.0;\nqubit[3] q;\nx q[0];\nx q[1];\nccx q[0], q[1], q[2];",
  QFT:"OPENQASM 3.0;\nqubit[3] q;\nx q[0];\nh q[2];\ncp(pi/2) q[1], q[2];\ncp(pi/4) q[0], q[2];\nh q[1];\ncp(pi/2) q[0], q[1];\nh q[0];\nswap q[0], q[2];",
  Teleport:"OPENQASM 3.0;\nqubit[3] q;\nbit[2] c;\nry(pi/3) q[0];\nh q[1];\ncx q[1], q[2];\ncx q[0], q[1];\nh q[0];\nc[0] = measure q[0];\nc[1] = measure q[1];\nif (c[1] == 1) x q[2];\nif (c[0] == 1) z q[2];",
  "GHZ-20 (MPS)":"OPENQASM 3.0;\nqubit[20] q;\nh q[0];\n"+Array.from({length:19},(_,i)=>`cx q[${i}], q[${i+1}];`).join("\n"),
  "Clifford-50 (Stab)":"OPENQASM 3.0;\nqubit[50] q;\nh q[0];\n"+Array.from({length:49},(_,i)=>`cx q[${i}], q[${i+1}];`).join("\n"),
  "Clifford-100 (Stab)":"OPENQASM 3.0;\nqubit[100] q;\nh q[0];\n"+Array.from({length:99},(_,i)=>`cx q[${i}], q[${i+1}];`).join("\n")
};
$("labDemo").onchange=()=>{
  const k=$("labDemo").value; if(!k)return;
  $("labSrc").value=LAB_DEMOS[k];
  $("labEng").value=k==="Teleport"?"dynamic":k.includes("MPS")?"mps":k.includes("Stab")?"stabilizer":"ideal";
  runLabCircuit();
};

// ============================================================================
// INTERACTIVE STEP-BY-STEP COACH
// ============================================================================
let playedOnce=false, sampledOnce=false, syncedMatOnce=false, openedGuideOnce=false;
const MISSIONS=[
  {
    name:"Lesson 1: How to Entangle Two Qubits",
    steps:[
      {
        text:"Start with a clean 2-qubit pair (q0 and q1) with no gates yet.",
        why:"Both qubits begin in |00>. You can entangle manually (H + CNOT) or use the 1-click ENT button!",
        target:"#clear",
        check:()=>S.q.length===2&&S.g.length===0,
        auto:()=>{save();S.q=[[2,1,0],[3,1,0]];S.e=[[0,1]];S.vias=[];S.g=[];activeLayer=0;change();}
      },
      {
        text:"Click the cyan <b>ENT</b> button on the right (just like X or Y), then click <b>q0</b> and <b>q1</b>: or place <b>H</b> on q0 then <b>CNOT(q0, q1)</b>!",
        why:"Clicking ENT shows you a full warning of every gate and wire change before applying H + CNOT to link q0 and q1.",
        target:"[data-t=ent]",
        check:()=>S.g.some(g=>g.n==="h"&&g.q[0]===0)&&S.g.some(g=>g.n==="cx"&&g.q[0]===0&&g.q[1]===1),
        auto:()=>{openEntangleWarning(0,1);}
      },
      {
        text:"Click <b>Sample 1024</b> (or <b>Play</b>) to measure your entangled pair!",
        why:"Every shot lands on |00> or |11> (~50/50). Measuring q0 instantly determines q1!",
        target:"#shoot",
        check:()=>sampledOnce||playedOnce,
        auto:()=>{$("shoot").click();}
      }
    ]
  },
  {
    name:"Lesson 2: Build a 3D Multi-Layer Chip",
    steps:[
      {
        text:"Click <b>M2 · Coupler Bus</b> in the Metal Layer Stack on the left to build on Layer 2.",
        why:"Real superconducting chips stack multiple metal layers vertically to avoid wire crossings.",
        target:'.layerRow[data-layer="1"]',
        check:()=>activeLayer===1,
        auto:()=>{activeLayer=1;renderLayerStack();chip();checkCoach();}
      },
      {
        text:"Drag or click <b>Transmon Qubit</b> onto the blue workplane to place a qubit on M2.",
        why:"The grid lifts to M2 so your new qubit snaps cleanly above M1.",
        target:'[data-t="qubit"]',
        check:()=>S.q.some(q=>q[2]>=1),
        auto:()=>{$("quick3D").click();}
      },
      {
        text:"Switch the ViewCube to <b>Side</b> to inspect the vertical gold VIA connecting layers!",
        why:"Side view lets you inspect plated indium bumps and TSVs in cross-section.",
        target:"#camSide",
        check:()=>lastCamMode==="side",
        auto:()=>{setCamPreset("side");}
      }
    ]
  },
  {
    name:"Lesson 3: Tune Materials for Longer T1",
    steps:[
      {
        text:"Open the <b>Materials Foundry</b> tab at the top.",
        why:"Qubit coherence (T1) is limited by microscopic defects in the wafer and metal surface oxide.",
        target:"#tabMat",
        check:()=>activeTab==="mat",
        auto:()=>{setTab("mat");}
      },
      {
        text:"Click <b>Material Guide</b> to compare all 64 wafer + superconductor pairs in plain language.",
        why:"Alpha-Tantalum on Sapphire beats Quartz by over 10x because its oxide has far fewer TLS defects.",
        target:"#guideBtn",
        check:()=>openedGuideOnce,
        auto:()=>{openGuide();}
      },
      {
        text:"Click <b>Sync to 3D Chip</b> to push your materials physics into the circuit simulator.",
        why:"Now your 3D circuit fidelity reflects real T1, T2, gate error, and ZZ crosstalk.",
        target:"#applyMat",
        check:()=>syncedMatOnce,
        auto:()=>{$("applyMat").click();}
      }
    ]
  },
  {
    name:"Lesson 4: 3-Qubit GHZ Entanglement",
    steps:[
      {
        text:"Load a 3+ qubit chip or add a third qubit on the board.",
        why:"GHZ states entangle three or more qubits so all of them collapse to 000 or 111 together.",
        target:'[data-t="qubit"]',
        check:()=>S.q.length>=3,
        auto:()=>{save();S.q=[[1,1,0],[2,1,0],[3,1,0]];S.e=[[0,1],[1,2]];S.vias=[];S.g=[];change();}
      },
      {
        text:"Build the GHZ chain: <b>H</b> on q0, <b>CNOT(q0,q1)</b>, then <b>CNOT(q1,q2)</b>.",
        why:"Entanglement spreads along the couplers, lighting up cyan beams across all three qubits!",
        target:"[data-t=cx]",
        check:()=>S.g.some(g=>g.n==="h")&&S.g.filter(g=>g.n==="cx").length>=2,
        auto:()=>{save();S.g=[{n:"h",q:[0],c:0},{n:"cx",q:[0,1],c:1},{n:"cx",q:[1,2],c:2}];change();}
      },
      {
        text:"Click <b>Play</b> to watch entanglement propagate step-by-step across the chip!",
        why:"Scrub the timeline slider at the top to inspect the state after every single gate.",
        target:"#play",
        check:()=>playedOnce,
        auto:()=>{$("play").click();}
      }
    ]
  }
];

let mIdx=0, sIdx=0, coachOpen=false;
function clearHighlights(){document.querySelectorAll(".coach-target").forEach(el=>el.classList.remove("coach-target"))}
function renderCoach(){
  clearHighlights();
  $("coachCard").style.display=coachOpen?"block":"none";
  $("coachToggle").classList.toggle("on-pill",coachOpen);
  if(!coachOpen)return;
  const m=MISSIONS[mIdx], step=m.steps[sIdx];
  $("cTitle").textContent=m.name;
  $("missionPick").value=String(mIdx);
  $("cSteps").innerHTML=m.steps.map((_,i)=>`<i class="${i<sIdx?"done":i===sIdx?"cur":""}"></i>`).join("");
  if(!step){
    $("cBody").innerHTML=`<b>Lesson complete!</b> You've finished ${m.name.split(": ")[1]}. Try the next lesson from the dropdown!`;
    $("cWhy").textContent="Hover over any control, KPI, or 3D part anytime to keep learning as you design.";
    $("cDo").style.display="none";
    $("cNext").textContent=mIdx<MISSIONS.length-1?"Next Lesson ->":"Done";
    return;
  }
  $("cDo").style.display="inline-block";
  $("cNext").textContent="Skip ->";
  $("cBody").innerHTML=`<b>Step ${sIdx+1}/${m.steps.length}:</b> ${step.text}`;
  $("cWhy").textContent=step.why;
  const el=step.target?document.querySelector(step.target):null;
  if(el) el.classList.add("coach-target");
}
function checkCoach(){
  if(!coachOpen)return;
  const m=MISSIONS[mIdx], step=m.steps[sIdx];
  if(step && step.check()) sIdx++;
  renderCoach();
}
$("missionPick").onchange=()=>{mIdx=+$("missionPick").value;sIdx=0;playedOnce=sampledOnce=syncedMatOnce=openedGuideOnce=false;renderCoach()};
$("cDo").onclick=()=>{const step=MISSIONS[mIdx].steps[sIdx]; if(step&&step.auto)step.auto();};
$("cNext").onclick=()=>{
  const m=MISSIONS[mIdx];
  if(sIdx<m.steps.length)sIdx++;
  else if(mIdx<MISSIONS.length-1){mIdx++;sIdx=0;}
  else coachOpen=false;
  renderCoach();
};
$("cReset").onclick=()=>{sIdx=0;playedOnce=sampledOnce=syncedMatOnce=openedGuideOnce=false;renderCoach()};
$("cClose").onclick=()=>{coachOpen=false;renderCoach()};
$("coachToggle").onclick=()=>{coachOpen=!coachOpen;renderCoach()};

// ---- Materials Foundry, Photomask, BCS & VNA/Cryo ----
function matPayload(){
  return {
    substrate:$("mSub").value, metal:$("mMet").value, passivation:$("mPas").value,
    via_type:$("viaTech").value,
    ox_pressure_torr:+$("mOxP").value, ox_time_min:+$("mOxT").value, jj_area_um2:+$("mArea").value,
    pad_width_um:+$("mPW").value, pad_gap_um:+$("mPG").value,
    cpw_w_um:+$("mCW").value, cpw_s_um:+$("mCS").value, res_len_mm:+$("mRL").value,
    coupling_g_mhz:+$("mG").value, temp_mk:+$("mTemp").value,
    purcell_filter:!!($("mPurcell")&&$("mPurcell").checked),
    qubits:S.q, edges:S.e, vias:S.vias, qubit_freqs:S.freqs||[]
  };
}

function drawMask(d){
  const flt=$("maskLayer").value;
  const sx=x=>70+x*80, sy=y=>55+y*60;
  let els=`<rect width="540" height="285" fill="${d.substrate.color_dark}"/>`;
  els+=`<g opacity="0.18" stroke="#64748b" stroke-width="0.6">`;
  for(let x=0;x<=540;x+=20)els+=`<line x1="${x}" y1="0" x2="${x}" y2="285"/>`;
  for(let y=0;y<=285;y+=20)els+=`<line x1="0" y1="${y}" x2="540" y2="${y}"/>`;
  els+=`</g>`;
  S.e.forEach(([a,b],eIdx)=>{
    const qa=S.q[a], qb=S.q[b]; if(!qa||!qb)return;
    if(flt!=="all" && String(qa[2])!==flt && String(qb[2])!==flt)return;
    const isCol=!!getCollisionForEdge(a,b);
    const strokeCol=isCol?"#C2543B":getL(qa[2]).color;
    els+=`<path d="M ${sx(qa[0])} ${sy(qa[1])} H ${sx(qb[0])} V ${sy(qb[1])}" fill="none" stroke="${strokeCol}" stroke-width="${isCol?5.5:4}" opacity="${isCol?1:0.85}"/>`;
  });
  S.q.forEach((p,i)=>{
    if(flt!=="all" && String(p[2])!==flt)return;
    const x=sx(p[0]), y=sy(p[1]), L=getL(p[2]);
    els+=`<rect x="${x-18}" y="${y-18}" width="36" height="36" rx="4" fill="#070d14" stroke="${L.color}" stroke-width="1.2" stroke-dasharray="3 2"/>`;
    els+=`<rect x="${x-13}" y="${y-4}" width="26" height="8" rx="2" fill="${L.color}"/>`;
    els+=`<rect x="${x-4}" y="${y-13}" width="8" height="26" rx="2" fill="${L.color}"/>`;
    els+=`<circle cx="${x}" cy="${y}" r="2.2" fill="#facc15"/>`;
    els+=`<text x="${x}" y="${y+29}" text-anchor="middle" fill="#cbd5e1" font-family="monospace" font-size="9">q${i} ${L.code}</text>`;
  });
  S.vias.forEach(v=>{
    if(flt!=="all" && (Number(flt)<Math.min(v.from,v.to)||Number(flt)>Math.max(v.from,v.to)))return;
    els+=`<circle cx="${sx(v.x)}" cy="${sy(v.y)}" r="7.5" fill="#facc15" stroke="#92400e" stroke-width="1.5"/><circle cx="${sx(v.x)}" cy="${sy(v.y)}" r="3.2" fill="#070d14"/>`;
  });
  els+=`<text x="12" y="20" fill="#e2ecf5" font-family="monospace" font-size="11">PHOTOMASK: ${d.metal.name} on ${d.substrate.name} (${d.n_qubits}Q, ${d.n_vias} VIAs)</text>`;
  els+=`<text x="12" y="274" fill="#94a3b8" font-family="monospace" font-size="10.5">AlOx=${d.d_ox_nm}nm · Lj=${d.lj_nh}nH · f01=${d.f01_ghz}GHz · Z0=${d.z0_ohm} Ohm · Yield (est.)=${d.yield_pct}%</text>`;
  $("maskSvg").innerHTML=els;
}

function drawVnaAndCryo(d){
  const cs=getComputedStyle(document.body);
  const axis=cs.getPropertyValue("--chart-axis"), txt=cs.getPropertyValue("--chart-text"), sub=cs.getPropertyValue("--chart-sub");
  const fx=d.vna.f_ghz, sy0=d.vna.s21_db, sy1=d.vna.s21_db_1||sy0;
  const x0=fx[0], x1=fx[fx.length-1], ylo=Math.min(-15,...sy0,...sy1), yhi=2;
  const mapVna=(arr,ys,h,yTop)=>arr.map((f,i)=>`${42+(f-x0)/Math.max(1e-6,x1-x0)*403},${yTop+(yhi-ys[i])/Math.max(1,yhi-ylo)*h}`).join(" ");
  const pts0=mapVna(fx,sy0,165,24), pts1=mapVna(fx,sy1,165,24);
  const dipMarks=(d.res_freqs||[]).slice(0,8).map((rf,idx)=>{
    const xp=42+(rf-x0)/Math.max(1e-6,x1-x0)*403;
    return `<line x1="${xp.toFixed(1)}" y1="24" x2="${xp.toFixed(1)}" y2="189" stroke="${axis}" stroke-dasharray="2 3" opacity=".45"/><text x="${(xp-6).toFixed(1)}" y="185" fill="${sub}" font-size="9" font-family="monospace">q${idx}</text>`;
  }).join("");
  $("vnaSvg").innerHTML=`
    <line x1="42" y1="189" x2="445" y2="189" stroke="${axis}"/><line x1="42" y1="24" x2="42" y2="189" stroke="${axis}"/>
    ${dipMarks}
    <polyline fill="none" stroke="var(--ent)" stroke-width="1.8" stroke-dasharray="4 3" points="${pts1}"/>
    <polyline fill="none" stroke="var(--accent)" stroke-width="2.1" points="${pts0}"/>
    <text x="46" y="15" fill="${txt}" font-size="10.5" font-family="monospace">|S21(f)| ${d.n_qubits} Resonators (QL=${Math.round(d.q_tot||0)}, k/2pi=${d.kappa_mhz} MHz)</text>
    <text x="4" y="32" fill="${sub}" font-size="9.5" font-family="monospace">0 dB</text>
    <text x="2" y="188" fill="${sub}" font-size="9.5" font-family="monospace">${ylo.toFixed(0)}dB</text>
    <text x="42" y="206" fill="${sub}" font-size="10" font-family="monospace">${x0.toFixed(3)} GHz</text>
    <text x="372" y="206" fill="${sub}" font-size="10" font-family="monospace">${x1.toFixed(3)} GHz</text>`;

  // Dispersive Doublet Zoom around q0
  if($("zoomSvg") && d.vna.f_zoom_ghz){
    const fz=d.vna.f_zoom_ghz, z0=d.vna.s21_zoom_0, z1=d.vna.s21_zoom_1;
    const zx0=fz[0], zx1=fz[fz.length-1], zlo=Math.min(-15,...z0,...z1), zhi=2;
    const zp=(ys)=>fz.map((f,i)=>`${42+(f-zx0)/Math.max(1e-6,zx1-zx0)*403},${24+(zhi-ys[i])/Math.max(1,zhi-zlo)*130}`).join(" ");
    $("zoomSvg").innerHTML=`
      <line x1="42" y1="154" x2="445" y2="154" stroke="${axis}"/><line x1="42" y1="24" x2="42" y2="154" stroke="${axis}"/>
      <polyline fill="none" stroke="var(--ent)" stroke-width="2.1" stroke-dasharray="5 3" points="${zp(z1)}"/>
      <polyline fill="none" stroke="var(--accent)" stroke-width="2.3" points="${zp(z0)}"/>
      <text x="46" y="15" fill="${txt}" font-size="10.5" font-family="monospace">2*chi/2pi = ${(2*Math.abs(d.chi_mhz)).toFixed(2)} MHz  |  2|chi|/kappa = ${d.readout_metrics.two_chi_over_kappa}</text>
      <text x="315" y="38" fill="var(--accent)" font-size="10" font-family="monospace">&#9644; |0&gt;</text>
      <text x="368" y="38" fill="var(--ent)" font-size="10" font-family="monospace">- - |1&gt;</text>
      <text x="42" y="170" fill="${sub}" font-size="9.5" font-family="monospace">${zx0.toFixed(4)} GHz</text>
      <text x="366" y="170" fill="${sub}" font-size="9.5" font-family="monospace">${zx1.toFixed(4)} GHz</text>`;
  }

  // Single-Shot IQ Constellation
  const rm=d.readout_metrics;
  if($("iqSvg") && rm){
    const span=Math.max(4.5, rm.sep_half+2.8);
    const ix=v=>230+(v/span)*185, iy=v=>96-(v/span)*70;
    const c0=rm.iq0.map(([x,y])=>`<circle cx="${ix(x).toFixed(1)}" cy="${iy(y).toFixed(1)}" r="2.7" fill="var(--accent)" opacity=".82"/>`).join("");
    const c1=rm.iq1.map(([x,y])=>`<circle cx="${ix(x).toFixed(1)}" cy="${iy(y).toFixed(1)}" r="2.7" fill="var(--ent)" opacity=".82"/>`).join("");
    $("iqSvg").innerHTML=`
      <line x1="35" y1="96" x2="435" y2="96" stroke="${axis}" opacity=".55"/>
      <line x1="230" y1="22" x2="230" y2="174" stroke="var(--warn)" stroke-width="1.6" stroke-dasharray="4 3"/>
      ${c0}${c1}
      <circle cx="${ix(-rm.sep_half).toFixed(1)}" cy="96" r="5" fill="none" stroke="var(--accent)" stroke-width="2"/>
      <circle cx="${ix(rm.sep_half).toFixed(1)}" cy="96" r="5" fill="none" stroke="var(--ent)" stroke-width="2"/>
      <text x="12" y="15" fill="${txt}" font-size="10.5" font-family="monospace">IQ Plane (F_ro=${rm.fidelity_pct}%, SNR=${rm.snr}, n_ro=${rm.n_ro}/${rm.n_crit} n_crit)</text>
      <text x="12" y="182" fill="var(--accent)" font-size="10" font-family="monospace">&#9679; |0&gt; ground</text>
      <text x="180" y="182" fill="var(--warn)" font-size="10" font-family="monospace">threshold</text>
      <text x="345" y="182" fill="var(--ent)" font-size="10" font-family="monospace">&#9679; |1&gt; excited</text>`;
    if($("roErrBox")){
      $("roErrBox").innerHTML=`<b>Readout Error Budget (${rm.tau_ro_ns} ns pulse, eta=0.45):</b> Separation <b>${rm.err_sep_pct}%</b> &middot; T1 decay <b>${rm.err_t1_pct}%</b> &middot; Thermal <b>${rm.err_th_pct}%</b> &rarr; <b>F_ro = ${rm.fidelity_pct}%</b>`;
    }
  }

  // Time-Domain T1 + Ramsey T2* / Hahn Echo T2E
  const tx=d.traces.t_us;
  const pT1=d.traces.t1.map((v,i)=>`${38+i*405/(d.traces.t1.length-1)},${124-v*98}`).join(" ");
  $("t1Svg").innerHTML=`
    <line x1="38" y1="124" x2="443" y2="124" stroke="${axis}"/><line x1="38" y1="22" x2="38" y2="124" stroke="${axis}"/>
    <polyline fill="none" stroke="var(--good)" stroke-width="2.2" points="${pT1}"/>
    <text x="44" y="15" fill="${txt}" font-size="10.5" font-family="monospace">T1 Relaxation = ${d.t1_us} us (Bulk ${d.t1_bulk_us} / Surf ${d.t1_surf_us} / Purc ${d.t1_purcell_us} us)</text>
    <text x="38" y="139" fill="${sub}" font-size="9.5" font-family="monospace">0 us</text>
    <text x="395" y="139" fill="${sub}" font-size="9.5" font-family="monospace">${tx[tx.length-1]} us</text>`;

  const pRam=d.traces.ramsey.map((v,i)=>`${38+i*405/(d.traces.ramsey.length-1)},${124-v*98}`).join(" ");
  const pEcho=(d.traces.echo||[]).map((v,i)=>`${38+i*405/(d.traces.echo.length-1)},${124-v*98}`).join(" ");
  $("ramSvg").innerHTML=`
    <line x1="38" y1="124" x2="443" y2="124" stroke="${axis}"/><line x1="38" y1="22" x2="38" y2="124" stroke="${axis}"/>
    ${pEcho?`<polyline fill="none" stroke="var(--ent)" stroke-width="1.8" stroke-dasharray="4 3" points="${pEcho}"/>`:""}
    <polyline fill="none" stroke="var(--accent)" stroke-width="2.1" points="${pRam}"/>
    <text x="44" y="15" fill="${txt}" font-size="10.5" font-family="monospace">Ramsey T2* = ${d.t2_us} us  |  Hahn Echo T2E = ${d.t2_echo_us} us</text>
    <text x="38" y="139" fill="${sub}" font-size="9.5" font-family="monospace">0 us</text>
    <text x="395" y="139" fill="${sub}" font-size="9.5" font-family="monospace">${tx[tx.length-1]} us</text>`;

  $("cryoBox").innerHTML=d.cryo_stages.map(s=>{
    const pct=Math.min(100,(s.load_uw/s.cap_uw)*100);
    return `<div class="cryoRow"><b>${s.stage}</b><span>${s.temp}</span><div class="barwrap"><i style="width:${pct.toFixed(1)}%;background:${pct>80?"var(--bad)":"var(--accent)"}"></i></div><span>${s.load_uw} uW</span></div>`;
  }).join("");

  $("benchKpis").innerHTML=[
    ["Readout F_ro",(rm?rm.fidelity_pct:99)+"%"],["IQ SNR",rm?rm.snr:"-"],
    ["2|chi|/kappa",rm?rm.two_chi_over_kappa:"-"],["Crit Photons",rm?rm.n_crit:"-"],
    ["Quantum Vol (est.)",`2^${d.qv_log2} (${1<<d.qv_log2})`],["QEC p2Q/pth",d.qec_ratio+"x"],
    ["Wafer Yield (est.)",d.yield_pct+"%"],["VIA Parasitic L",d.via_l_total_ph+" pH"],
  ].map(([k,v])=>`<div class="kpi"><small>${k}</small><b>${v}</b></div>`).join("");
}

function applyMaterialData(d, syncSim=false, triggerTrace=true){
  matState=d;
  $("mNotes").innerHTML=`<b>Wafer:</b> ${d.substrate.plain}<br><b>Metal:</b> ${d.metal.plain}`;
  $("matKpis").innerHTML=[
    ["f01 Qubit",d.f01_ghz+" GHz"],["Anharm a",d.alpha_mhz+" MHz"],
    ["Total T1",d.t1_us+" us"],["Total T2",d.t2_us+" us"],
    ["BCS Gap",d.bcs_gap_uev+" ueV"],["Pair Break",d.pair_break_ghz+" GHz"],
    ["JJ Inductance",d.lj_nh+" nH"],["Shunt Cap",d.c_shunt_ff+" fF"],
    ["CPW Z0",d.z0_ohm+" Ohm"],["Kinetic ak",d.alpha_k_pct+"%"],
    ["EJ / EC",d.ej_ec],["Wafer Yield (est.)",d.yield_pct+"%"]
  ].map(([k,v])=>`<div class="kpi"><small>${k}</small><b>${v}</b></div>`).join("");

  if($("exactSpecBox") && d.f01_exact_ghz!==undefined){
    const dfSign=d.f01_diff_mhz>=0?"+":"";
    const daSign=d.alpha_diff_mhz>=0?"+":"";
    $("exactSpecBox").innerHTML=`
      <div>Charge-basis diagonalization (n in [-25, 25]) vs perturbative sqrt(8 EJ EC) - EC:</div>
      <div class="exact-grid">
        <span class="eh">Param</span><span class="eh">Approx</span><span class="eh">Exact</span><span class="eh">Delta</span>
        <span>f01</span><b>${d.f01_approx_ghz} GHz</b><b>${d.f01_exact_ghz} GHz</b><span>${dfSign}${d.f01_diff_mhz} MHz</span>
        <span>alpha</span><b>${d.alpha_approx_mhz} MHz</b><b>${d.alpha_exact_mhz} MHz</b><span>${daSign}${d.alpha_diff_mhz} MHz</span>
      </div>`;
  }
  if($("ifaceBox") && d.p_interfaces){
    const pi=d.p_interfaces;
    $("ifaceBox").innerHTML=`
      <div><b>TLS Participation:</b> MA <b>${pi.ma_ppm} ppm</b> &middot; MS <b>${pi.ms_ppm} ppm</b> &middot; SA <b>${pi.sa_ppm} ppm</b> (tanh sat=${pi.tls_sat})</div>
      <div><b>Dephasing:</b> T_phi=<b>${d.t_phi_us} us</b> &middot; T2E=<b>${d.t2_echo_us} us</b> &middot; n_th=<b>${d.n_th_res}</b> &middot; eps0=<b>${d.charge_disp_mhz} MHz</b></div>`;
  }

  const invTot=(1/d.t1_bulk_us)+(1/d.t1_surf_us)+(d.t1_via_us<1e8?1/d.t1_via_us:0)+(1/d.t1_purcell_us)+(1/d.t1_qp_us);
  const parts=[
    ["Surface Interfaces (MA/MS/SA)",1/d.t1_surf_us/invTot,d.t1_surf_us,"var(--ent)"],
    ["Bulk Substrate Loss",1/d.t1_bulk_us/invTot,d.t1_bulk_us,"var(--m1)"],
    ["Purcell Radiation",1/d.t1_purcell_us/invTot,d.t1_purcell_us,"var(--warn)"],
    ["3D VIA / TSV Loss",(d.t1_via_us<1e8?1/d.t1_via_us:0)/invTot,d.t1_via_us,"var(--good)"],
    ["Thermal Quasiparticles",1/d.t1_qp_us/invTot,d.t1_qp_us,"var(--bad)"]
  ];
  const fmtUs=v=>v>=1e5?">100 ms":v>=1000?(v/1000).toFixed(1)+" ms":v.toFixed(1)+" us";
  $("lossBudget").innerHTML=parts.map(([name,frac,us,col])=>`
    <div style="font-size:12px;display:flex;justify-content:space-between"><span>${name}</span><b>${(frac*100).toFixed(0)}% (${fmtUs(us)})</b></div>
    <div class="barwrap" style="margin:2px 0 6px"><i style="width:${(frac*100).toFixed(1)}%;background:${col}"></i></div>`).join("");

  $("drcBox").innerHTML=d.warnings.length
    ? d.warnings.map(w=>`<div class="warn">Warning: ${w}</div>`).join("")
    : `<div class="ok">All Quantum &amp; 3D-IC DRC checks passed (${d.n_qubits}Q, ${d.n_vias} VIAs, 0 collisions).</div>`;

  maskDirty=true; vnaDirty=true;
  if(activeTab==="mat"){maskDirty=false; drawMask(d);}
  if(activeTab==="vna"){vnaDirty=false; drawVnaAndCryo(d);}
  $("kQv").textContent=`2^${d.qv_log2}`;
  $("matBadge").textContent=`${d.n_qubits}Q · ${d.metal.short}/${d.substrate.short} · T1=${d.t1_us}us`;
  applySubstrateVisuals();

  if(syncSim){
    const sp=d.sim_params;
    $("t1").value=Math.min(400,Math.max(2,sp.t1)); $("vT1").textContent=sp.t1+" us";
    $("t2").value=Math.min(400,Math.max(2,sp.t2)); $("vT2").textContent=sp.t2+" us";
    $("p2q").value=Math.min(0.12,sp.p2q); $("vP2").textContent=(sp.p2q*100).toFixed(1)+"%";
    $("ro").value=Math.min(0.15,sp.readout); $("vRo").textContent=(sp.readout*100).toFixed(1)+"%";
    $("zz").value=Math.min(200,sp.zz_khz); $("vZz").textContent=sp.zz_khz+" kHz";
    $("noise").checked=true;
    if(triggerTrace) change(false);
  }
}

async function updateMaterials(syncSim=false){
  if(_matCtrl) try{_matCtrl.abort();}catch(e){}
  _matCtrl=new AbortController();
  try{
    const d=await fastPost("/materials",matPayload(),_matCtrl.signal);
    applyMaterialData(d, syncSim, true);
  }catch(e){if(e.name!=="AbortError") console.error(e);}
}
function debouncedMaterials(){
  clearTimeout(_matTimer);
  _matTimer=setTimeout(()=>updateMaterials(false),50);
}

function setCryoTemp(mk){$("mTemp").value=mk;$("mvTemp").textContent=mk+" mK";updateMaterials(false)}
$("cryo15").onclick=()=>setCryoTemp(15);
$("cryo60").onclick=()=>setCryoTemp(60);
$("cryo160").onclick=()=>setCryoTemp(160);

$("autoTune").onclick=()=>{
  S.freqs=[];
  updateMaterials(true).then(()=>{
    if(matState&&matState.qubit_freqs) S.freqs=[...matState.qubit_freqs];
    say(`Auto-tuned frequencies: ${matState.collisions.length} collision(s) remaining.`);
  });
};

async function runSweep(kind){
  const cs=getComputedStyle(document.body);
  const axis=cs.getPropertyValue("--chart-axis"), txt=cs.getPropertyValue("--chart-text"), sub=cs.getPropertyValue("--chart-sub");
  const d=await fastPost("/materials/sweep?kind="+kind,matPayload());
  const xs=d.x, ys=d.y, lo=Math.min(...ys), hi=Math.max(...ys), span=hi-lo||1;
  const pts=ys.map((v,i)=>`${42+i*400/(ys.length-1)},${162-(v-lo)/span*136}`).join(" ");
  $("sweepSvg").innerHTML=`
    <line x1="42" y1="162" x2="442" y2="162" stroke="${axis}"/><line x1="42" y1="22" x2="42" y2="162" stroke="${axis}"/>
    <polyline fill="none" stroke="var(--accent)" stroke-width="2.6" points="${pts}"/>
    <text x="48" y="16" fill="${txt}" font-size="11" font-family="monospace">${d.title}</text>
    <text x="46" y="34" fill="${sub}" font-size="10" font-family="monospace">max ${hi.toFixed(1)} ${d.unit}</text>
    <text x="46" y="156" fill="${sub}" font-size="10" font-family="monospace">min ${lo.toFixed(1)} ${d.unit}</text>
    <text x="42" y="178" fill="${sub}" font-size="10" font-family="monospace">${xs[0]}</text>
    <text x="386" y="178" fill="${sub}" font-size="10" font-family="monospace">${xs[xs.length-1]} ${d.x_unit}</text>`;
  $("sweepNote").textContent=d.note;
}
$("swTemp").onclick=()=>runSweep("temp"); $("swOx").onclick=()=>runSweep("ox");
$("swCpw").onclick=()=>runSweep("cpw"); $("swGap").onclick=()=>runSweep("gap"); if($("swRo"))$("swRo").onclick=()=>runSweep("readout");
$("applyMat").onclick=()=>{syncedMatOnce=true;updateMaterials(true);setTab("bench");say("Synced material stack & VIA physics to 3D chip.")};
$("maskLayer").onchange=()=>{if(matState)drawMask(matState)};
$("viaTech").onchange=()=>updateMaterials(false);
$("dlSvg").onclick=()=>{
  const a=document.createElement("a");
  a.href=URL.createObjectURL(new Blob([`<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 540 285">${$("maskSvg").innerHTML}</svg>`],{type:"image/svg+xml"}));
  a.download="qap_photomask.svg"; a.click();
};
$("dlSpec").onclick=()=>{
  if(!matState)return;
  const a=document.createElement("a");
  a.href=URL.createObjectURL(new Blob([JSON.stringify({inputs:matPayload(),physics:matState,chip:S},null,2)],{type:"application/json"}));
  a.download="qap_spec.json"; a.click();
};

const bindMat=(id,outId,fmt)=>{$(id).oninput=()=>{$(outId).textContent=fmt(+$(id).value); debouncedMaterials();};};
bindMat("mOxP","mvP",v=>`${v.toFixed(1)} Torr`); bindMat("mOxT","mvT",v=>`${v} min`);
bindMat("mArea","mvA",v=>`${v.toFixed(3)} um2`); bindMat("mPW","mvPW",v=>`${v} um`);
bindMat("mPG","mvPG",v=>`${v} um`); bindMat("mCW","mvCW",v=>`${v} um`);
bindMat("mCS","mvCS",v=>`${v} um`); bindMat("mRL","mvRL",v=>`${v.toFixed(1)} mm`);
bindMat("mG","mvG",v=>`${v} MHz`); bindMat("mTemp","mvTemp",v=>`${v} mK`);
$("mSub").onchange=()=>updateMaterials(false); $("mMet").onchange=()=>updateMaterials(false); $("mPas").onchange=()=>updateMaterials(false); if($("mPurcell"))$("mPurcell").onchange=()=>updateMaterials(false);

// ---- Presets ----
function makeStack(cols,rows,layers){
  const q=[], e=[], vias=[], idx=(x,y,l)=>l*cols*rows+y*cols+x;
  for(let l=0;l<layers;l++)for(let y=0;y<rows;y++)for(let x=0;x<cols;x++)q.push([x+1,y+1,l]);
  for(let l=0;l<layers;l++)for(let y=0;y<rows;y++)for(let x=0;x<cols;x++){
    if(x+1<cols)e.push([idx(x,y,l),idx(x+1,y,l)]);
    if(y+1<rows)e.push([idx(x,y,l),idx(x,y+1,l)]);
    if(l+1<layers){e.push([idx(x,y,l),idx(x,y,l+1)]); vias.push({x:x+1,y:y+1,from:l,to:l+1,type:l===0?"indium_bump":"tsv"});}
  }
  return {q,e,vias};
}
const TOPOS={
  pair:{q:[[2,1,0],[3,1,0]],e:[[0,1]],vias:[]},
  sq4:{q:[[2,1,0],[3,1,0],[2,2,0],[3,2,0]],e:[[0,1],[1,3],[3,2],[2,0]],vias:[]},
  via6:makeStack(3,1,2),
  hex8:{q:[[1,0,0],[2,0,0],[3,0,0],[2,1,0],[1,2,0],[2,2,0],[3,2,0],[4,1,1]],e:[[0,1],[1,2],[1,3],[3,5],[4,5],[5,6],[2,7],[6,7]],vias:[{x:4,y:1,from:0,to:1,type:"indium_bump"}]},
  grid12:makeStack(4,3,1), stack16:makeStack(2,2,4), hex20:makeStack(5,2,2), core24:makeStack(3,2,4)
};
$("topo").onchange=()=>{
  const v=$("topo").value; if(!v)return; save();
  S.q=TOPOS[v].q.map(p=>[...p]); S.e=TOPOS[v].e.map(e=>[...e]);
  const needL=Math.max(4,...S.q.map(p=>p[2]+1));
  if(S.layers.length<needL){S.layers=defaultLayers(needL);layerVis=S.layers.map(()=>true);}
  S.vias=TOPOS[v].vias.map(x=>({...x})); S.freqs=[];
  S.g=S.g.filter(g=>g.q.every(i=>i<S.q.length));
  $("topo").value=""; change();
};

const ALGOS={
  bell:{q:[[2,1,0],[3,1,0]],e:[[0,1]],vias:[],g:[{n:"h",q:[0],c:0},{n:"cx",q:[0,1],c:1}]},
  ghz4:{q:[[1,1,0],[2,1,0],[3,1,0],[4,1,0]],e:[[0,1],[1,2],[2,3]],vias:[],g:[{n:"h",q:[0],c:0},{n:"cx",q:[0,1],c:1},{n:"cx",q:[1,2],c:2},{n:"cx",q:[2,3],c:3}]},
  ghz10:{q:Array.from({length:10},(_,i)=>[i%5,Math.floor(i/5),0]),e:Array.from({length:9},(_,i)=>[i,i+1]),vias:[],g:[{n:"h",q:[0],c:0},...Array.from({length:9},(_,i)=>({n:"cx",q:[i,i+1],c:i+1}))]},
  grover:{q:[[2,1,0],[3,1,0]],e:[[0,1]],vias:[],g:[{n:"h",q:[0],c:0},{n:"h",q:[1],c:0},{n:"cz",q:[0,1],c:1},{n:"h",q:[0],c:2},{n:"h",q:[1],c:2},{n:"x",q:[0],c:3},{n:"x",q:[1],c:3},{n:"cz",q:[0,1],c:4},{n:"x",q:[0],c:5},{n:"x",q:[1],c:5},{n:"h",q:[0],c:6},{n:"h",q:[1],c:6}]},
  qft3:{q:[[1,1,0],[2,1,0],[3,1,0]],e:[[0,1],[1,2]],vias:[],g:[{n:"x",q:[0],c:0},{n:"x",q:[2],c:0},{n:"h",q:[2],c:1},{n:"rz",q:[1],c:2,a:45},{n:"cx",q:[1,2],c:3},{n:"rz",q:[2],c:4,a:-45},{n:"cx",q:[1,2],c:5},{n:"h",q:[1],c:6},{n:"h",q:[0],c:7},{n:"swap",q:[0,2],c:8}]},
  superdense:{q:[[2,1,0],[3,1,0]],e:[[0,1]],vias:[],g:[{n:"h",q:[0],c:0},{n:"cx",q:[0,1],c:1},{n:"z",q:[0],c:2},{n:"x",q:[0],c:3},{n:"cx",q:[0,1],c:4},{n:"h",q:[0],c:5}]}
};
$("algo").onchange=()=>{const v=$("algo").value;if(!v)return;save();S={...JSON.parse(JSON.stringify(ALGOS[v])),layers:S.layers,freqs:[]};$("algo").value="";change()};

const bindSlider=(id,outId,fmt)=>{$(id).oninput=()=>{$(outId).textContent=fmt(+$(id).value)}; $(id).onchange=change;};
bindSlider("t1","vT1",v=>`${v} us`); bindSlider("t2","vT2",v=>`${v} us`);
bindSlider("p2q","vP2",v=>`${(v*100).toFixed(1)}%`); bindSlider("ro","vRo",v=>`${(v*100).toFixed(1)}%`);
bindSlider("zz","vZz",v=>`${v} kHz`);
$("noise").onchange=change; $("routedSim").onchange=change;
$("undo").onclick=()=>{if(hist.length){S=JSON.parse(hist.pop());layerVis=S.layers.map(()=>true);pick=pend=null;change();say("Undid last change.");}};
$("clear").onclick=()=>{save();S.g=[];pend=null;change(false);say("Cleared circuit gates (chip layout kept).");};
$("step").oninput=()=>{stop();k=+$("step").value;show()};
$("play").onclick=()=>{
  playedOnce=true; checkCoach();
  if(timer)return stop(); if(T.length<2)return;
  if(k>=T.length-1)k=0; show(); $("play").textContent="Pause";
  timer=setInterval(()=>{if(k>=T.length-1)return stop();k++;show()},700);
};
$("shoot").onclick=()=>{
  sampledOnce=true; checkCoach();
  const now=T[k]; if(!now)return;
  if(now.top){bars(now.top);return say("Sampled basis shots from MPS/Statevector engine.");}
  const count={}, n=S.q.length, shots=1024;
  for(let j=0;j<shots;j++){let r=Math.random(),i=0;while(i<now.p.length-1&&(r-=now.p[i])>0)i++;const key=i.toString(2).padStart(n,"0");count[key]=(count[key]||0)+1}
  bars(Object.entries(count).map(([key,c])=>[key,c/shots,undefined,now.p[parseInt(key,2)]]).sort((a,b)=>b[1]-a[1]));
  say("1024 hardware shots sampled.");
};
$("save").onclick=()=>{const a=document.createElement("a");a.href=URL.createObjectURL(new Blob([JSON.stringify(S,null,2)],{type:"application/json"}));a.download="qap_chip.json";a.click()};
$("load").onclick=()=>$("file").click();
$("file").onchange=async()=>{
  try{
    const d=JSON.parse(await $("file").files[0].text());
    if(!d.q||d.q.length>24)throw 0;
    save(); S=d;
    if(!S.vias)S.vias=[];
    if(!S.layers)S.layers=defaultLayers(4);
    if(!Array.isArray(S.freqs))S.freqs=[];
    layerVis=S.layers.map(()=>true);
    pick=pend=null;
    await change(true);
    if(matState&&matState.qubit_freqs&&(!S.freqs||S.freqs.length<S.q.length)){
      S.freqs=[...matState.qubit_freqs];
    }
    say(`Loaded ${S.q.length}-qubit chip (${matState?matState.collisions.length:0} collisions).`);
  }
  catch(e){say("Invalid chip JSON (max 24 qubits).")} $("file").value="";
};

// ---- Rich Hover Learning System ----
const HELP={
 "[data-t=select]":["Select & Wire Tool","Tool","Click two qubits to route or remove a coupler trace. Drag any qubit to reposition it.","Cross-layer wires automatically drop a vertical VIA."],
 "[data-t=qubit]":["Transmon Qubit","Part","A superconducting artificial atom storing one quantum bit (|0> and |1>).","Drag straight onto the workplane to add it."],
 "[data-t=via]":["Plated 3D VIA / TSV","Part","A vertical superconducting post linking two metal layers in a 3D chip stack.","Lets dense chips route signals without wires crossing."],
 "[data-t=erase]":["Erase Tool","Tool","Click any qubit, plated VIA, or gate block to delete it.","Press Ctrl+Z anytime to undo."],
 "[data-t=ent]":["ENT: One-Click Entangle","Macro Gate","Works like X or Y: click ENT, then click two qubits to entangle them with H + CNOT.","Always opens a full warning showing every gate, wire, and VIA change before applying."],
 "#quickBell":["Quick Entangle q0 & q1","Shortcut","Opens the entanglement change warning for q0 and q1.","Review and confirm before any gates or wires are modified."],
 "#quick3D":["Add 3D Flip-Chip Qubit","Shortcut","Drops a new qubit on metal layer M2 with a plated vertical VIA down to M1.","Try clicking Side on the ViewCube right after."],
 "[data-t=h]":["Hadamard Gate (H)","1Q Gate","Puts a qubit into an equal 50/50 superposition of |0> and |1>.","Step 1 of entangling two qubits."],
 "[data-t=x]":["Pauli-X Gate (NOT)","1Q Gate","Flips |0> to |1> and |1> to |0>.","Quantum version of a classical NOT gate."],
 "[data-t=y]":["Pauli-Y Gate","1Q Gate","Rotates the Bloch vector 180 degrees around the Y axis.","Flips the bit and adds an imaginary phase."],
 "[data-t=z]":["Pauli-Z Gate","1Q Gate","Flips the sign (phase) of |1> without changing |0> or |1> odds.","Drives interference in Grover and QFT."],
 "[data-t=sx]":["Sqrt(X) Gate","1Q Gate","Rotates 90 degrees around X - halfway to a full X flip.","Native microwave pulse on superconducting chips."],
 "[data-t=s]":["Phase Gate (S)","1Q Gate","Quarter turn (90 deg) around the Z axis.","Clifford gate used in error-correcting codes."],
 "[data-t=t]":["T Gate","1Q Gate","Eighth turn (45 deg) around the Z axis.","Makes Clifford circuits universal."],
 "[data-t=rx]":["RX Rotation","1Q Gate","Rotates around X by the angle slider below.","Used in VQE/QAOA circuits."],
 "[data-t=ry]":["RY Rotation","1Q Gate","Rotates around Y by the angle slider below.","Smoothly tunes |0> vs |1> odds."],
 "[data-t=rz]":["RZ Rotation","1Q Gate","Rotates around Z by the angle slider below.","Virtual zero-time phase shift on real hardware."],
 "[data-t=cx]":["CNOT Gate (CX)","2Q Gate","Flips target qubit only when control qubit is |1>.","Step 2 of entanglement: follow H(q0) with CNOT(q0,q1)!"],
 "[data-t=cz]":["Controlled-Z (CZ)","2Q Gate","Flips phase when both qubits are |1>.","Native 2-qubit gate on tunable transmon chips."],
 "[data-t=swap]":["SWAP Gate","2Q Gate","Exchanges quantum states of two qubits.","Costs 3 CNOTs on hardware."],
 "[data-t=iswap]":["iSWAP Gate","2Q Gate","Swaps two qubits and adds a 90-degree phase.","Natural capacitive-coupler interaction."],
 "[data-t=rzz]":["RZZ Interaction","2Q Gate","Adds phase based on whether two qubits match.","Core QAOA building block."],
 "#tabLab":["Code Lab (Up to 100Q)","Tab","Write and run OpenQASM 3.0 circuits up to 64Q (MPS) or 100Q (Stabilizer), plus DRAG pulses and QEC curves.","No page reload - import your 3D chip circuit in one click."],
 "#themeBtn":["Airbrush & Googie Themes","UI","Cycles Noir Chrome (default dark: solid black + #A2AAAD + #E0591F orange) -> Alloy Light (default light: #A2AAAD + solid black + #E0591F orange) -> Starlite -> Cryo Scope -> Googie Aqua -> Sunburst -> Auto.","Every panel, airbrush gradient, chart, gate chip, and 3D scene re-themes instantly; your pick is remembered."],
 "#coachToggle":["Interactive Lessons","Learn","Opens or hides the step-by-step coach that teaches entanglement, 3D VIAs, and materials.","Watches your real clicks and guides each step."],
 "#entBanner":["Blue Quantum Entanglement Bar","Quantum Physics","Live meter of peak qubit entanglement (0-100%), Wootters Concurrence C, and Horodecki CHSH Bell score S.","When CHSH S > 2.00, your circuit violates Bell's inequality and proves true quantum nonlocality."],
 "#mPurcell":["Bandpass Purcell Filter","Readout Physics","Blocks microwave decay at the qubit frequency while letting readout photons pass, cutting Purcell loss by ~18x.","Used on modern Google Sycamore/Willow and IBM Heron chips to boost T1."],
 "#guideBtn":["Material Science Guide","Learn","Compares all 64 wafer/superconductor pairs in plain language with BCS specs.","Click Apply on any pair to test it live."],
 "#topo":["Chip Topology Preset","Preset","Loads a ready-made 2Q to 24Q superconducting chip layout (including 3D multi-layer stacks).","Switch presets anytime without losing Undo history."],
 "#algo":["Quantum Circuit Preset","Preset","Loads a textbook quantum algorithm (Bell, GHZ, Grover, QFT, Superdense Coding).","Click Play to step through it gate by gate."],
 "#play":["Play / Pause Circuit","Playback","Animates the quantum state, Bloch arrows, and Blue Entanglement Bar one gate at a time.","Press Space as a keyboard shortcut."],
 "#shoot":["Sample 1024 Shots","Measurement","Simulates 1024 noisy hardware measurements and compares them against the ideal markers.","Real quantum processors return discrete bitstrings, not amplitudes."],
 "#autoTune":["Auto-Tune Qubit Frequencies","Fab Tool","Graph-colors connected qubits so neighboring transmons avoid frequency and |02> straddling collisions.","Re-runs DRC automatically."],
 "#applyMat":["Sync Materials to 3D Chip","Fab Tool","Pushes your calculated T1, T2, 2Q gate error, readout error, and ZZ crosstalk into the 3D circuit simulator.","See how materials directly impact algorithm fidelity."],
 "#learnBtn":["Hover Help Toggle","Learn","Turns these plain-English hover cards on or off.","Leave ON while exploring new parts."]
};

const KPI_HELP={
 "Fidelity":["State Fidelity","KPI","How closely the noisy output matches an ideal quantum computer.","100% is perfect."],
 "Purity":["State Purity","KPI","Measures whether noise has mixed the quantum state.","1.00 = pure; lower = decohered."],
 "Quantum Vol (est.)":["Quantum Volume (Estimate)","KPI","Rough estimate of the largest useful square circuit this chip can run.","Higher powers of 2 = stronger chip."],
 "Duration":["Circuit Duration","KPI","Total microwave execution time in nanoseconds.","Must stay well below T1 and T2."],
 "f01 Qubit":["Qubit Frequency f01","Physics","Microwave frequency driving |0> to |1>.","Typically 4 to 6 GHz for transmons."],
 "Anharm a":["Anharmonicity alpha","Physics","Gap between |0>-|1> and |1>-|2> transitions.","Target -200 to -300 MHz to prevent leakage."],
 "Total T1":["Energy Lifetime T1","Physics","Combined relaxation time from bulk, surfaces, VIAs, Purcell, and quasiparticles.","Higher is better."],
 "Total T2":["Phase Lifetime T2","Physics","How long quantum superpositions keep their phase.","Capped at 2 * T1."],
 "BCS Gap":["BCS Energy Gap","Materials","Energy needed to break a superconducting Cooper pair.","Larger gap resists heat and stray photons."],
 "Pair Break":["Pair-Breaking Freq","Materials","Photon frequency above which Cooper pairs break (2*Delta/h).","Must sit far above 5 GHz."],
 "JJ Inductance":["Josephson Inductance Lj","Physics","Nonlinear inductance of the AlOx tunnel junction.","Sets f01 together with shunt capacitance."],
 "Shunt Cap":["Shunt Capacitance","Physics","Capacitance across the transmon pads.","Controls charging energy Ec and anharmonicity."],
 "CPW Z0":["CPW Impedance Z0","Readout","Characteristic impedance of the microwave readout line.","Aim for 50 Ohms."],
 "Kinetic ak":["Kinetic Inductance %","Materials","Share of inductance from Cooper-pair inertia.","High in TiN, NbN, grAl."],
 "EJ / EC":["Transmon Ratio EJ/EC","Physics","Ratio of Josephson energy to charging energy.","Sweet spot is 40 to 80."],
 "Wafer Yield (est.)":["Estimated Yield","Fab","Estimated share of working chips.","Drops with qubit count, VIAs, and collisions."]
};

const tip=$("tip");
function showTip(entry,e){
  if(!learnMode||!entry){tip.style.display="none";return}
  const [title,tag,body,why]=entry;
  tip.innerHTML=`<div class="tHead"><span>${title}</span><span class="tTag">${tag}</span></div><div>${body}</div>${why?`<div class="tWhy">${why}</div>`:""}`;
  tip.style.display="block";
  const w=tip.offsetWidth||280, h=tip.offsetHeight||90;
  tip.style.left=Math.min(innerWidth-w-12,Math.max(8,e.clientX+16))+"px";
  tip.style.top=Math.min(innerHeight-h-12,Math.max(8,e.clientY+16))+"px";
}

addEventListener("pointermove",e=>{
  if(!learnMode)return;
  if(e.target.tagName==="CANVAS" && activeTab==="bench"){
    if(e.buttons)return showTip(null,e);
    const h=pickAt(e);
    if(h.i>=0){
      const q=S.q[h.i], L=getL(q[2]);
      const f=matState&&matState.qubit_freqs&&matState.qubit_freqs[h.i]?matState.qubit_freqs[h.i]+" GHz":"";
      return showTip([`Qubit q${h.i} (${L.code})`,"3D Part",`Grid (${q[0]}, ${q[1]}) · P(|1>) = ${((probs[h.i]||0)*100).toFixed(1)}%${f?" · f01="+f:""}`,"Click to inspect or wire to another qubit. Drag to move."],e);
    }
    if(h.via>=0){
      const v=S.vias[h.via];
      return showTip([`Plated VIA #${h.via}`,"3D Interconnect",`Vertical ${v.type} linking ${getL(v.from).code} and ${getL(v.to).code} at (${v.x}, ${v.y}).`,"Click to inspect or use Erase (4) to remove."],e);
    }
    if(h.edge>=0 && S.e[h.edge]){
      const [ea,eb]=S.e[h.edge], col=getCollisionForEdge(ea,eb);
      if(col) return showTip([`Colliding Coupler q${ea}-q${eb}`,"Frequency Collision",col.reason,"Click this red coupler to inspect and fix."],e);
      return showTip([`Coupler q${ea}-q${eb}`,"Coupler","Connects q"+ea+" and q"+eb+".","Click to inspect detuning."],e);
    }
    return showTip(null,e);
  }
  let el=e.target.closest("button,select,input,.kpi,.layerRow,label");
  if(el&&el.tagName==="LABEL")el=el.querySelector("input,select")||el.nextElementSibling||el;
  if(!el)return showTip(null,e);
  if(el.matches(".kpi")) return showTip(KPI_HELP[el.querySelector("small").textContent],e);
  if(el.matches(".layerRow")){
    const L=getL(+el.dataset.layer);
    return showTip([`${L.code} · ${L.name}`,"Metal Layer",`Role: ${L.role}. Click to make this the active build layer.`,"Use Hide/Show to peel back upper layers."],e);
  }
  if(el.matches(".cell[data-gate]")){
    const gEntry=HELP[`[data-t=${el.dataset.gate}]`];
    if(gEntry) return showTip(gEntry,e);
  }
  const key=Object.keys(HELP).find(k=>el.matches(k));
  showTip(key?HELP[key]:null,e);
});

// ---- Material Guide Modal ----
async function openGuide(){
  openedGuideOnce=true; checkCoach();
  const modal=$("guideModal"), box=$("guideBox");
  modal.style.display="grid"; box.innerHTML="Evaluating all 64 substrate/superconductor combinations...";
  try{
    const d=await fastPost("/materials/guide",matPayload());
    box.innerHTML=`
      <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:10px">
        <div><h2 style="margin:0;font-size:17px">Plain-Language Material Science Guide</h2>
        <div style="font-size:12px;color:var(--muted)">All 64 wafer + superconductor pairs ranked for your current chip geometry (model estimates).</div></div>
        <button id="gClose" class="primary">Close</button>
      </div>
      <h3 style="margin:10px 0 6px;font-size:13.5px">Top Recommended Stacks (Fewest DRC Warnings, Longest T1)</h3>
      ${d.rank.map((x,i)=>`<div class="gRow">
        <div><b>${i+1}. ${x.name}</b> <span class="badge">${x.warn} warning${x.warn===1?"":"s"}</span></div>
        <div style="display:flex;align-items:center;gap:10px;font-family:monospace">
          <span>T1=${x.t1} us · Yield (est.)=${x.yield_pct}%</span>
          <button data-i="${i}" class="primary" style="padding:4px 10px">Apply</button>
        </div></div>`).join("")}
      <h3 style="margin:16px 0 4px;font-size:13.5px">Superconductor Thin Films (BCS &amp; Inductance Physics)</h3>
      <div class="gCards">${d.metals.map(m=>`<div class="gCard">
        <b>${m.name}</b><p>${m.plain}</p>
        <div class="gSpecs">
          <span>Tc: <b>${m.tc} K</b></span><span>Gap: <b>${m.gap_uev} ueV</b></span>
          <span>Pair-break: <b>${m.pair_ghz} GHz</b></span><span>Lk: <b>${m.lk} pH/sq</b></span>
          <span>London lL: <b>${m.lambda_l} nm</b></span><span>Oxide: <b>${m.oxide_nm} nm</b></span>
        </div></div>`).join("")}</div>
      <h3 style="margin:16px 0 4px;font-size:13.5px">Wafer Substrates (Dielectric Loss &amp; Thermal Physics)</h3>
      <div class="gCards">${d.substrates.map(s=>`<div class="gCard">
        <b>${s.name}</b><p>${s.plain}</p>
        <div class="gSpecs">
          <span>er: <b>${s.eps_r}</b></span><span>tan d: <b>${s.tan_d.toExponential(1)}</b></span>
          <span>k (4K): <b>${s.k_4k} W/mK</b></span><span>Wafer: <b>${s.wafer_mm} mm</b></span>
        </div></div>`).join("")}</div>`;
    $("gClose").onclick=()=>modal.style.display="none";
    box.querySelectorAll("[data-i]").forEach(b=>b.onclick=()=>{
      const x=d.rank[b.dataset.i];
      $("mSub").value=x.sub; $("mMet").value=x.met;
      modal.style.display="none"; updateMaterials(true); say("Applied "+x.name+".");
    });
  }catch(e){box.innerHTML=`Could not load material guide. <button onclick="document.getElementById('guideModal').style.display='none'">Close</button>`}
}
$("guideBtn").onclick=openGuide;
$("guideModal").onclick=e=>{if(e.target===$("guideModal"))$("guideModal").style.display="none"};
// Hover-intent prefetch for instant modal/tab retrieval
let _prefetchedGuide=false, _prefetchedQec=false;
if($("guideBtn")) $("guideBtn").addEventListener("pointerenter",()=>{if(!_prefetchedGuide){_prefetchedGuide=true;fastPost("/materials/guide",matPayload()).catch(()=>{});}},{passive:true});
if($("tabLab")) $("tabLab").addEventListener("pointerenter",()=>{if(!_prefetchedQec){_prefetchedQec=true;fastGet("/qec").catch(()=>{});}},{passive:true});

function applySubstrateVisuals(){
  const on=document.body.classList.contains("dark"), th=document.body.dataset.theme;
  if(HAS_3D){
    const gCols={jetage:0x0B0C0E,chrome:0x969EA1,starlite:0x1E1138,oscillo:0x08211B,miami:0xC2ECE6,sunburst:0xF4DDB0};
    if(th==="oscillo"){ground.material.color.set(0x08211B);if(ghost)ghost.material.color.set(0x28F0B4);if(viaGhost)viaGhost.material.color.set(0xFFC83D);}
    else if(matState){ground.material.color.set(th==="jetage"?0x0B0C0E:th==="chrome"?0x9AA2A5:(on?matState.substrate.color_dark:matState.substrate.color_3d));if(ghost)ghost.material.color.set(0xE0591F);if(viaGhost)viaGhost.material.color.set(0xA2AAAD);}
    else ground.material.color.set(gCols[th]||(on?0x0F1C33:0xC2ECE6));
    const g={jetage:[0x2A2E30,0xA2AAAD],chrome:[0x6C7377,0x141618],starlite:[0x3B2461,0x6B47A6],oscillo:[0x1B4A40,0x2E7D6C],miami:[0x84C4BC,0x2E8C89],sunburst:[0xD4B07A,0xA87A40]}[th]||(on?[0x2A2E30,0xA2AAAD]:[0x6C7377,0x141618]);
    gridFine.material.color.set(g[0]); gridMajor.material.color.set(g[1]);
    scheduleChip();
  }else{drawPreview2D();}
  if(matState){
    if(activeTab==="vna"){vnaDirty=false; drawVnaAndCryo(matState);}
    else vnaDirty=true;
  }
}

function size(){
  if(HAS_3D){
    gl.setSize(view.clientWidth,view.clientHeight);
    cam.aspect=view.clientWidth/Math.max(1,view.clientHeight);
    cam.updateProjectionMatrix(); scheduleDraw();
  }else{drawPreview2D();}
  if(activeTab==="lab") labSize();
}

// Instant zero-round-trip boot hydration (works for BOTH default and saved custom chips!)
onresize=size;
renderLayerStack();
applyTheme();
let _hydrated=false;
if(hasSavedLayout){
  try{
    const c=JSON.parse(localStorage.qa_boot_cache_v1||"null");
    if(c && c.sig===JSON.stringify([S.q,S.e,S.vias,S.g]) && c.mat && c.trace && Array.isArray(c.trace.steps)){
      applyMaterialData(c.mat, true, false);
      const u=c.trace;
      T=u.steps; k=T.length-1; $("step").max=k;
      $("engBadge").textContent=u.trace_mode||"Density";
      $("swapsBadge").textContent=u.unroutable?`${u.swaps} SWAPs · ${u.unroutable} unrouted`:`${u.swaps} SWAP${u.swaps===1?"":"s"}`;
      renderCode(); show(); _hydrated=true;
    }
  }catch(e){}
}else if(window.__QAP_BOOT__){
  const boot=window.__QAP_BOOT__;
  applyMaterialData(boot.mat, true, false);
  const u=boot.trace;
  T=u.steps; k=T.length-1; $("step").max=k;
  $("engBadge").textContent=u.trace_mode||"Density";
  $("swapsBadge").textContent=u.unroutable?`${u.swaps} SWAPs · ${u.unroutable} unrouted`:`${u.swaps} SWAP${u.swaps===1?"":"s"}`;
  renderCode(); show(); _hydrated=true;
}
if(!_hydrated){
  wires(); renderCode(); drawPreview2D();
  updateMaterials(true);
}
renderCoach();
// Yield 1 frame so the browser paints the complete Tokyo UI before loading/initializing WebGL
requestAnimationFrame(()=>setTimeout(()=>onThreeReady(initMain3D),0));
document.querySelectorAll('.tabs [role="tab"]').forEach((btn,idx,list)=>{
  btn.addEventListener("keydown",e=>{
    if(e.key==="ArrowRight"||e.key==="ArrowLeft"){
      e.preventDefault();
      const nxt=list[(idx+(e.key==="ArrowRight"?1:list.length-1))%list.length];
      nxt.focus(); nxt.click();
    }
  });
});
addEventListener("keydown",e=>{
  if(e.key==="Escape"){
    if($("guideModal").style.display==="grid"){$("guideModal").style.display="none"; $("guideBtn").focus();}
    else if($("entModal").style.display==="grid"){$("entModal").style.display="none"; $("entWhyBtn").focus();}
    else if($("entWarnModal").style.display==="grid"){$("entWarnModal").style.display="none";}
    else if($("floatInsp").style.display==="block"){$("floatInsp").style.display="none";}
    else if(coachOpen){coachOpen=false; renderCoach(); $("coachToggle").focus();}
  }
});
say("Click ENT (like X or Y) to entangle any two qubits with a full change preview, or switch to Code Lab (100Q) above.");
</script></body></html>
"""



PAGE = r"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>QAP Code Lab: Quantum Architectural Processor</title>
<link rel="icon" type="image/svg+xml" href="data:image/svg+xml,%3Csvg%20xmlns%3D%22http%3A%2F%2Fwww.w3.org%2F2000%2Fsvg%22%20viewBox%3D%22-48%20-48%20352%20352%22%3E%3Crect%20x%3D%22-48%22%20y%3D%22-48%22%20width%3D%22352%22%20height%3D%22352%22%20rx%3D%2248%22%20fill%3D%22%23141618%22%2F%3E%3Cpath%20fill%3D%22%23F4F4F1%22%20d%3D%22M60%2014h43v43h-43ZM106%2014h43v43h-43ZM152%2014h43v43h-43ZM14%2060h43v43h-43ZM198%2060h43v43h-43ZM14%20106h43v43h-43ZM198%20106h43v43h-43ZM14%20152h43v43h-43ZM152%20152h43v43h-43ZM60%20198h43v43h-43ZM106%20198h43v43h-43Z%22%2F%3E%3Cpath%20fill%3D%22%23E0591F%22%20d%3D%22M207%20193L232%20205V234L207%20246Z%22%2F%3E%3C%2Fsvg%3E">
<style>
*{box-sizing:border-box}
:root{
  --mono:"JetBrains Mono","Cascadia Code","Fira Code",ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;
  --display:"Futura","Century Gothic","Avant Garde","Trebuchet MS","Segoe UI",sans-serif;
  --serif:var(--display);
  --bg:#000000;--panel:#0D0E10;--panel2:#16181B;--border:#636A6E;--ink-frame:#A2AAAD;
  --text:#F4F4F1;--muted:#A2AAAD;--accent:#E0591F;--accent-bg:#2E1206;--accent-fg:#000000;--accent-link:#FF8552;
  --code:#000000;--code-fg:#F4F4F1;--kintsugi:#E0591F;--via:#E0591F;--ent:#D0D6D9;--ent-fg:#000000;
  --good:#34D399;--warn:#FBBF24;--bad:#FB7185;--canvas:#070809;
  --chart-axis:#636A6E;--chart-text:#F4F4F1;--chart-sub:#A2AAAD;
  --chrome:rgba(162,170,173,.28);
  --air1:rgba(224,89,31,.18);--air2:rgba(162,170,173,.14);
  --shadow:0 10px 28px rgba(0,0,0,.78),0 2px 0 var(--ink-frame);
  --shadow-sm:0 4px 12px rgba(0,0,0,.62),0 1px 0 var(--ink-frame);
  --m1:#E0591F;--m2:#A2AAAD;--m3:#F4F4F1;--m4:#636A6E;
  --r-googie:18px 6px 18px 6px;--r-btn:14px 5px 14px 5px;
  color-scheme:dark;
}
body[data-theme="chrome"]{
  --bg:#A2AAAD;--panel:#F2F4F5;--panel2:#DCE0E2;--border:#4B5256;--ink-frame:#000000;
  --text:#000000;--muted:#262A2C;--accent:#E0591F;--accent-bg:#F7DDD1;--accent-fg:#000000;--accent-link:#993207;
  --code:#000000;--code-fg:#F4F4F1;--kintsugi:#993207;--via:#993207;--ent:#141618;--ent-fg:#F4F4F1;
  --good:#116B43;--warn:#8A4F00;--bad:#B51F1F;--canvas:#A2AAAD;
  --chart-axis:#4B5256;--chart-text:#000000;--chart-sub:#262A2C;
  --chrome:rgba(255,255,255,.85);
  --air1:rgba(224,89,31,.16);--air2:rgba(255,255,255,.32);
  --shadow:0 8px 22px rgba(0,0,0,.20),0 2px 0 #000000;
  --shadow-sm:0 3px 10px rgba(0,0,0,.16),0 1px 0 #000000;
  --m1:#E0591F;--m2:#000000;--m3:#A2AAAD;--m4:#4B5256;
  color-scheme:light;
}
body[data-theme="starlite"]{
  --bg:#120A1E;--panel:#1B1030;--panel2:#251740;--border:#48306E;--ink-frame:#8A66BF;
  --text:#FAF2FF;--muted:#C8B3E6;--accent:#FF4D8D;--accent-bg:#40142A;--accent-fg:#120309;--accent-link:#FF94BA;
  --code:#0D0717;--code-fg:#EFE3FF;--kintsugi:#FCD34D;--via:#F59E0B;--ent:#A8F03C;--ent-fg:#0D1A02;
  --good:#4ADE80;--warn:#FCD34D;--bad:#FF6B8B;--canvas:#170D28;
  --chart-axis:#6C4D9C;--chart-text:#FAF2FF;--chart-sub:#C8B3E6;
  --chrome:rgba(255,230,255,.17);
  --air1:rgba(255,77,141,.18);--air2:rgba(168,240,60,.12);
  --m1:#FF4D8D;--m2:#A8F03C;--m3:#FCD34D;--m4:#8A66BF;
  color-scheme:dark;
}
body[data-theme="oscillo"]{
  --bg:#05120F;--panel:#0A1F1B;--panel2:#102B26;--border:#24544A;--ink-frame:#499686;
  --text:#E6FFF7;--muted:#9AD6C5;--accent:#28F0B4;--accent-bg:#0B3328;--accent-fg:#031A12;--accent-link:#6BFFCF;
  --code:#030D0B;--code-fg:#CCFFEF;--kintsugi:#FFD15C;--via:#F5B731;--ent:#FFC83D;--ent-fg:#1C1300;
  --good:#34F5B8;--warn:#FFD15C;--bad:#FF7A90;--canvas:#071A16;
  --chart-axis:#397D6E;--chart-text:#E6FFF7;--chart-sub:#9AD6C5;
  --chrome:rgba(180,255,235,.16);
  --air1:rgba(40,240,180,.16);--air2:rgba(255,200,61,.12);
  --m1:#28F0B4;--m2:#FFC83D;--m3:#499686;--m4:#34F5B8;
  color-scheme:dark;
}
body[data-theme="miami"]{
  --bg:#E4FAF7;--panel:#F7FFFE;--panel2:#D8F2EE;--border:#79B5AE;--ink-frame:#124249;
  --text:#0B2429;--muted:#29545C;--accent:#BE3306;--accent-bg:#FFE1D4;--accent-fg:#FFFFFF;--accent-link:#A82D05;
  --code:#0B2026;--code-fg:#DCFAF6;--kintsugi:#A36200;--via:#9E5E00;--ent:#006B75;--ent-fg:#FFFFFF;
  --good:#116B43;--warn:#8A5200;--bad:#B82424;--canvas:#D4F3EE;
  --chart-axis:#4E8782;--chart-text:#0B2429;--chart-sub:#29545C;
  --chrome:rgba(255,255,255,.78);
  --air1:rgba(255,106,43,.15);--air2:rgba(0,180,175,.18);
  --m1:#BE3306;--m2:#006B75;--m3:#116B43;--m4:#8A5200;
  color-scheme:light;
}
body[data-theme="sunburst"]{
  --bg:#FFF3DA;--panel:#FFFDF7;--panel2:#F8E5BF;--border:#C9A46B;--ink-frame:#3A2212;
  --text:#21130A;--muted:#5E3F2B;--accent:#C4271B;--accent-bg:#FFDCD7;--accent-fg:#FFFFFF;--accent-link:#9E1C12;
  --code:#1D120C;--code-fg:#FCEFD8;--kintsugi:#9A5B00;--via:#9A5B00;--ent:#144FB5;--ent-fg:#FFFFFF;
  --good:#1B6B3A;--warn:#8A4F00;--bad:#B51F1F;--canvas:#FAE7C0;
  --chart-axis:#8F6D40;--chart-text:#21130A;--chart-sub:#5E3F2B;
  --chrome:rgba(255,255,255,.82);
  --air1:rgba(244,120,40,.18);--air2:rgba(20,79,181,.12);
  --m1:#C4271B;--m2:#144FB5;--m3:#1B6B3A;--m4:#8A4F00;
  color-scheme:light;
}
body{margin:0;display:grid;grid-template-columns:408px 1fr;height:100vh;background:var(--bg);color:var(--text);font:12.5px/1.5 var(--mono);
  background-image:radial-gradient(ellipse 64% 55% at 12% 10%,var(--air1),transparent 65%),radial-gradient(ellipse 58% 52% at 88% 88%,var(--air2),transparent 62%)}
body::before{content:"";position:fixed;top:0;left:0;right:0;height:4px;z-index:50;background:linear-gradient(90deg,var(--m1) 0%,var(--m2) 38%,var(--m3) 72%,var(--m1) 100%)}
::selection{background:var(--accent);color:var(--accent-fg)}
*{scrollbar-width:thin;scrollbar-color:var(--ink-frame) var(--panel2)}
::-webkit-scrollbar{width:10px;height:10px}
::-webkit-scrollbar-track{background:var(--panel2)}
::-webkit-scrollbar-thumb{background:var(--ink-frame);border-radius:999px;border:2px solid var(--panel2)}
::-webkit-scrollbar-thumb:hover{background:var(--accent)}
aside{padding:22px 16px 16px;overflow:auto;border-right:2px solid var(--ink-frame);background:linear-gradient(180deg,var(--panel),color-mix(in srgb,var(--panel2) 45%,var(--panel)))}
h1{font-family:var(--display);font-weight:900;font-size:15px;letter-spacing:1.4px;text-transform:uppercase;margin:0 0 12px;display:flex;justify-content:space-between;align-items:center;gap:8px}
h1 small{font-family:var(--mono);font-weight:700;font-size:9.5px;opacity:.78;text-transform:uppercase;letter-spacing:1.5px}
a{color:var(--accent-link);font-size:11px;text-decoration:none;font-weight:800;text-transform:uppercase;letter-spacing:.5px;border-bottom:2px solid var(--accent);padding-bottom:1px}
a:hover{background:var(--accent);color:var(--accent-fg)}
textarea{width:100%;height:195px;box-sizing:border-box;background:var(--code);color:var(--code-fg);border:1.5px solid var(--ink-frame);border-radius:var(--r-googie);padding:10px;font:12px/1.5 var(--mono);resize:vertical}
select,button{margin:6px 6px 4px 0;padding:6px 11px;border-radius:var(--r-btn);border:1.5px solid var(--ink-frame);background:linear-gradient(180deg,color-mix(in srgb,var(--panel2) 85%,var(--panel)),var(--panel2));color:var(--text);cursor:pointer;font:700 11px var(--mono);text-transform:uppercase;letter-spacing:.5px;box-shadow:inset 0 1px 0 var(--chrome);transition:transform .12s ease,box-shadow .12s ease,border-color .12s ease}
button:hover:not(:disabled),select:hover{transform:translateY(-1px);border-color:var(--accent);box-shadow:inset 0 1px 0 var(--chrome),var(--shadow-sm)}
button:active:not(:disabled){transform:translateY(0);box-shadow:none}
button.primary{background:linear-gradient(135deg,var(--accent),color-mix(in srgb,var(--accent) 78%,var(--m3)));color:var(--accent-fg);border-color:var(--ink-frame);font-weight:800;box-shadow:inset 0 1px 0 var(--chrome),0 3px 12px color-mix(in srgb,var(--accent) 34%,transparent)}
button:disabled{cursor:not-allowed;opacity:.45;transform:none;box-shadow:none}
.row{display:grid;grid-template-columns:auto 1fr 52px;gap:8px;font:700 11px var(--mono);margin:3px 0;align-items:center}
.row i{background:var(--accent);height:9px;align-self:center;border-radius:999px;border:1px solid var(--ink-frame);display:block}
.bs{max-width:128px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;cursor:pointer}
#view{min-width:0;overflow:hidden;touch-action:none;background:var(--canvas);
  background-image:radial-gradient(ellipse 64% 54% at 50% 45%,var(--air2),transparent 65%),radial-gradient(color-mix(in srgb,var(--ink-frame) 18%,transparent) 1.2px,transparent 1.2px);
  background-size:100% 100%,24px 24px;outline:2px solid var(--ink-frame);outline-offset:-2px}
#info{margin:8px 0;font-size:11px;color:var(--muted)}
#info::before{content:"* ";color:var(--accent);font-weight:800}
:focus-visible{outline:3px solid var(--accent);outline-offset:2px}
@media(prefers-reduced-motion:reduce){*,*::before,*::after{animation-duration:.01ms!important;transition-duration:.01ms!important}}
@media(max-width:768px){body{grid-template-columns:1fr;grid-template-rows:auto 52vh;height:auto}button{min-height:44px}select,input,textarea{font-size:16px}}
</style></head><body data-theme="jetage" class="dark">
<aside>
  <h1 style="display:flex;align-items:center;justify-content:space-between;gap:10px"><span style="display:flex;align-items:center;gap:8px"><svg width="30" height="30" viewBox="-48 -48 352 352" aria-hidden="true"><rect x="-44" y="-44" width="344" height="344" rx="56" fill="var(--panel2)" stroke="var(--ink-frame)" stroke-width="14"/><path fill="var(--text)" d="M60 14h43v43h-43ZM106 14h43v43h-43ZM152 14h43v43h-43ZM14 60h43v43h-43ZM198 60h43v43h-43ZM14 106h43v43h-43ZM198 106h43v43h-43ZM14 152h43v43h-43ZM152 152h43v43h-43ZM60 198h43v43h-43ZM106 198h43v43h-43Z"/><path fill="var(--accent)" d="M207 193L232 205V234L207 246Z"/></svg><span style="display:flex;align-items:baseline;gap:8px"><svg height="15" viewBox="0 0 826 256" role="img" aria-label="QAP" style="display:block"><path fill="var(--text)" d="M60 14h43v43h-43ZM106 14h43v43h-43ZM152 14h43v43h-43ZM14 60h43v43h-43ZM198 60h43v43h-43ZM14 106h43v43h-43ZM198 106h43v43h-43ZM14 152h43v43h-43ZM152 152h43v43h-43ZM60 198h43v43h-43ZM106 198h43v43h-43ZM346 14h43v43h-43ZM392 14h43v43h-43ZM438 14h43v43h-43ZM300 60h43v43h-43ZM484 60h43v43h-43ZM300 106h43v43h-43ZM346 106h43v43h-43ZM392 106h43v43h-43ZM438 106h43v43h-43ZM484 106h43v43h-43ZM300 152h43v43h-43ZM484 152h43v43h-43ZM300 198h43v43h-43ZM484 198h43v43h-43ZM586 14h43v43h-43ZM632 14h43v43h-43ZM678 14h43v43h-43ZM724 14h43v43h-43ZM586 60h43v43h-43ZM770 60h43v43h-43ZM586 106h43v43h-43ZM632 106h43v43h-43ZM678 106h43v43h-43ZM724 106h43v43h-43ZM586 152h43v43h-43ZM586 198h43v43h-43Z"/><path fill="var(--accent)" d="M207 193L232 205V234L207 246Z"/></svg><small style="font-weight:600;font-size:11px;opacity:.78">Code Lab</small></span></span><span style="display:flex;gap:8px;align-items:center"><button id="themeBtn" style="margin:0;padding:4px 9px;font-size:11px">Jet-Age</button><a href="/">&larr; 3D Studio</a></span></h1>
  <textarea id="src">OPENQASM 3.0;
qubit[6] q;
h q[0];
cx q[0], q[5];
ry(pi/3) q[2];
cz q[2], q[5];</textarea>
  <div>
    <select id="eng"><option value="ideal">ideal (&lt;=16q)</option><option value="noisy">noisy T1/T2 (&lt;=8q)</option><option value="mps">mps (&lt;=64q)</option><option value="stabilizer">stabilizer (&lt;=100q)</option><option value="dynamic">dynamic mid-meas (&lt;=10q)</option></select>
    <select id="demo"><option value="">Examples...</option><option>Bell</option><option>GHZ</option><option>Toffoli</option><option>QFT</option><option>Teleport</option><option>GHZ-20 (MPS)</option><option>Clifford-50 (Stab)</option><option>Clifford-100 (Stab)</option></select>
  </div>
  <div>
    <button id="go" class="primary">Run Circuit</button>
    <select id="shots"><option value="256">256 shots</option><option value="1024" selected>1024 shots</option><option value="4096">4096 shots</option></select>
    <button id="drag">DRAG Pulse</button><button id="grape">Stochastic Pulse</button>
    <button id="qec">Repetition QEC</button><button id="surface" type="button">Surface QEC</button>
  </div>
  <svg id="plot" viewBox="0 0 300 150" hidden style="width:100%;margin-top:8px;background:var(--code);border:1.5px solid var(--border);border-radius:14px 5px 14px 5px"></svg>
  <div id="info" role="status"></div><div id="out"></div>
</aside>
<main id="view"></main>
<!--__QAP_LAB_BOOT__-->
<script>
let _labThreeDone=false;
function loadLabThree(cb){
  if(typeof THREE!=="undefined"){cb();return;}
  const add=(src,fb)=>{const s=document.createElement("script");s.src=src;s.async=true;s.onload=()=>{if(typeof THREE!=="undefined")cb();else if(fb)add(fb,null);};s.onerror=()=>{if(fb)add(fb,null);};document.head.appendChild(s);};
  add("/vendor/three.min.js","https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js");
}
const $=id=>document.getElementById(id), view=$("view");
const sysDark=window.matchMedia("(prefers-color-scheme: dark)");
const THEME_ORDER=["jetage","chrome","starlite","oscillo","miami","sunburst","auto"];
const THEME_META={
  jetage:{label:"Noir Chrome",dark:true},
  chrome:{label:"Alloy Light",dark:false},
  starlite:{label:"Starlite",dark:true},
  oscillo:{label:"Cryo Scope",dark:true},
  miami:{label:"Googie Aqua",dark:false},
  sunburst:{label:"Sunburst",dark:false}
};
let themeMode=localStorage.qa_theme_v16||"jetage";
if(themeMode==="light")themeMode="chrome";else if(themeMode==="dark")themeMode="jetage";
if(!THEME_ORDER.includes(themeMode))themeMode="jetage";
function applyTheme(){
  const t=themeMode==="auto"?(sysDark.matches?"jetage":"chrome"):themeMode,meta=THEME_META[t]||THEME_META.jetage;
  document.body.dataset.theme=t;
  document.body.classList.toggle("dark",meta.dark);
  $("themeBtn").textContent=themeMode==="auto"?`Auto:${meta.label}`:meta.label;
}
$("themeBtn").onclick=()=>{themeMode=THEME_ORDER[(THEME_ORDER.indexOf(themeMode)+1)%THEME_ORDER.length];try{localStorage.qa_theme_v16=themeMode}catch(e){}applyTheme()};
if(sysDark.addEventListener) sysDark.addEventListener("change",()=>{if(themeMode==="auto")applyTheme()});
applyTheme();

const _labCache=new Map();
async function labFastGet(url){
  if(_labCache.has(url))return _labCache.get(url);
  const r=await fetch(url); const d=await r.json();
  if(!r.ok)throw Error(typeof d.detail==="string"?d.detail:"Request failed");
  if(_labCache.size>=32)_labCache.delete(_labCache.keys().next().value);
  _labCache.set(url,d); return d;
}

let scene=null, cam=null, gl=null, chip=null, rad=9, th=0.5, ph=1.1, drag=null, lastLabRes=null;
function initStandalone3D(){
  if(gl || typeof THREE==="undefined") return;
  scene=new THREE.Scene(); cam=new THREE.PerspectiveCamera(42,1,.1,250);
  gl=new THREE.WebGLRenderer({antialias:true,alpha:true,powerPreference:"high-performance"}); chip=new THREE.Group();
  gl.setPixelRatio(Math.min(window.devicePixelRatio||1,2)); view.innerHTML=""; view.appendChild(gl.domElement); scene.add(chip);
  scene.add(new THREE.HemisphereLight(0xffffff,0x475569,1.0));
  const dl=new THREE.DirectionalLight(0xffffff,.7); dl.position.set(6,12,8); scene.add(dl);
  view.onpointerdown=e=>drag={x:e.clientX,y:e.clientY};
  view.onwheel=e=>{e.preventDefault();rad=Math.min(120,Math.max(4,rad*(e.deltaY>0?1.12:.88)));draw()};
  onpointerup=()=>drag=null;
  onpointermove=e=>{if(drag){th-=(e.clientX-drag.x)/140;ph=Math.min(1.52,Math.max(.1,ph-(e.clientY-drag.y)/140));drag={x:e.clientX,y:e.clientY};draw()}};
  size();
  if(lastLabRes) build(lastLabRes);
}
function draw(){if(!gl)return;cam.position.set(rad*Math.sin(ph)*Math.sin(th),rad*Math.cos(ph),rad*Math.sin(ph)*Math.cos(th));cam.lookAt(0,0,0);gl.render(scene,cam)}
function size(){if(!gl)return;const w=Math.max(100,view.clientWidth),h=Math.max(100,view.clientHeight);gl.setSize(w,h);cam.aspect=w/h;cam.updateProjectionMatrix();draw()}
function disposeChip(g){
  g.children.forEach(o=>{if(o.geometry)o.geometry.dispose();if(o.material)o.material.dispose()});
  g.clear();
}
function build(d){
  lastLabRes=d;
  if(!chip)return;
  disposeChip(chip);
  const c=[0,1,2].map(k=>Math.max(...d.pos.map(p=>p[k]))/2);
  const at=d.pos.map(p=>new THREE.Vector3((p[0]-c[0])*1.6,(p[2]-c[2])*1.4,(p[1]-c[1])*1.6));
  rad=Math.min(85,Math.max(7,Math.max(3,...at.map(v=>v.length()))*2.3));
  d.edges.forEach(([a,b])=>chip.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints([at[a],at[b]]),new THREE.LineBasicMaterial({color:0xa2aaad}))));
  const p1Arr=Array.isArray(d.qubit_p1)?d.qubit_p1:null;
  at.forEach((v,i)=>{
    let p=0;
    if(p1Arr && p1Arr[i]!==undefined) p=p1Arr[i];
    else for(const [k,r] of Object.entries(d.result)) if(k[i]==="1") p+=r.p;
    p=Math.max(0,Math.min(1,p));
    const m=new THREE.Mesh(new THREE.SphereGeometry(.26,20,14),new THREE.MeshPhongMaterial({color:new THREE.Color(0xA2AAAD).lerp(new THREE.Color(0xE0591F),p),shininess:80}));
    m.position.copy(v); chip.add(m);
  }); draw();
}
const fmtBs=bs=>bs.length>14?bs.slice(0,6)+"..."+bs.slice(-4):bs;
let runSeq=0;
$("go").onclick=async()=>{
  const mySeq=++runSeq;
  $("go").disabled=true; $("go").textContent="Running...";
  $("info").textContent="Running simulation...";
  $("plot").setAttribute("hidden","");
  const t0=performance.now();
  try{
    const r=await fetch("/run",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({qasm:$("src").value,engine:$("eng").value,shots:+$("shots").value})});
    const d=await r.json(); if(mySeq!==runSeq)return;
    if(!r.ok)throw Error(typeof d.detail==="string"?d.detail:"Invalid input");
    const ms=Math.round(performance.now()-t0);
    const extra=d.purity!==undefined?` · purity ${d.purity.toFixed(3)} · ${Math.round(d.duration_ns||0)} ns`:"";
    const note=d.note?`: ${d.note}`:"";
    $("info").textContent=`Done in ${ms} ms · ${d.pos.length} qubits · ${d.swaps} SWAPs on lattice${extra}.${note}`;
    $("out").innerHTML=Object.entries(d.result).sort((a,b)=>b[1].p-a[1].p).slice(0,16).map(([k,v])=>`<div class="row"><span class="bs" title="|${k}> (${v.c} shots)">|${fmtBs(k)}&gt;</span><i style="width:${Math.min(100,v.p*100)}%"></i><span>${(v.p*100).toFixed(1)}%</span></div>`).join("");
    build(d);
  }catch(e){if(mySeq===runSeq){$("info").textContent="Error: "+e.message; $("out").innerHTML="";}}
  finally{if(mySeq===runSeq){$("go").disabled=false; $("go").textContent="Run Circuit";}}
};
$("src").addEventListener("keydown",e=>{if((e.ctrlKey||e.metaKey)&&e.key==="Enter"){e.preventDefault();$("go").click()}});
function plot(series,labels,note,errs=null){
  const cols=["var(--accent)","var(--ent)","var(--good)","var(--bad)"];
  let all=series.flat();
  if(errs) series.forEach((s,i)=>s.forEach((v,k)=>{const er=(errs[i]&&errs[i][k])||0; all.push(Math.max(0,v-er),v+er);}));
  const lo=Math.min(...all), hi=Math.max(...all), span=hi-lo||1;
  $("plot").removeAttribute("hidden");
  const px=(k,len)=>30+k*264/Math.max(1,len-1), py=v=>132-(v-lo)/span*104;
  const lines=series.map((s,i)=>{
    let svg=`<polyline fill="none" stroke-width="2" stroke="${cols[i%4]}" points="${s.map((v,k)=>`${px(k,s.length)},${py(v)}`).join(" ")}"/>`;
    if(errs&&errs[i]){
      s.forEach((v,k)=>{
        const er=errs[i][k]||0, x=px(k,s.length), y1=py(v+er), y2=py(Math.max(0,v-er));
        svg+=`<line x1="${x}" y1="${y1}" x2="${x}" y2="${y2}" stroke="${cols[i%4]}" stroke-width="1.3"/>`;
        svg+=`<line x1="${x-3}" y1="${y1}" x2="${x+3}" y2="${y1}" stroke="${cols[i%4]}" stroke-width="1.3"/>`;
        svg+=`<line x1="${x-3}" y1="${y2}" x2="${x+3}" y2="${y2}" stroke="${cols[i%4]}" stroke-width="1.3"/>`;
      });
    }
    return svg;
  }).join("");
  const leg=(labels||[]).map((lb,i)=>`<text x="${32+i*62}" y="14" fill="${cols[i%4]}" font-size="11" font-family="monospace" font-weight="700">&#9632; ${lb}</text>`).join("");
  $("plot").innerHTML=`<line x1="30" y1="132" x2="294" y2="132" stroke="var(--chart-axis)" stroke-width="2"/><line x1="30" y1="22" x2="30" y2="132" stroke="var(--chart-axis)" stroke-width="2"/>${lines}${leg}<text x="2" y="28" fill="var(--chart-sub)" font-size="10" font-family="monospace">${hi.toFixed(2)}</text><text x="2" y="134" fill="var(--chart-sub)" font-size="10" font-family="monospace">${lo.toFixed(2)}</text>`;
  $("info").textContent=note;
}
for(const m of ["drag","grape"]) $(m).onclick=async()=>{try{const d=await labFastGet("/pulse?method="+m); plot([0,1].map(j=>d.wave.map(w=>w[j])),["I(t)","Q(t)"],`${m==="grape"?"Stochastic pulse search":"DRAG"} (alpha=${d.alpha_mhz} MHz): avg gate fidelity ${d.fidelity.toFixed(5)}, leakage ${d.leakage.toExponential(1)}.`)}catch(e){$("info").textContent="Error: "+e.message}};
$("qec").onclick=async()=>{try{const d=await labFastGet("/qec"); plot(Object.values(d.curves),Object.keys(d.curves).map(k=>"d="+k),"Repetition QEC (d=1,3,5,7)")}catch(e){$("info").textContent="Error: "+e.message}};
$("surface").onclick=async()=>{try{$("info").textContent="Running Stim + PyMatching surface code (d=3, 5, 7)..."; const d=await labFastGet("/surface"); const keys=Object.keys(d.curves); plot(keys.map(k=>d.curves[k]),keys,`Stim + PyMatching rotated surface code (${d.shots} shots/pt, 1-sigma error bars).`,keys.map(k=>d.errors[k]))}catch(e){$("info").textContent="Error: "+e.message}};
const demos={
  Bell:"OPENQASM 3.0;\nqubit[2] q;\nh q[0];\ncx q[0], q[1];",
  GHZ:"OPENQASM 3.0;\nqubit[8] q;\nh q[0];\n"+Array.from({length:7},(_,i)=>`cx q[${i}], q[${i+1}];`).join("\n"),
  Toffoli:"OPENQASM 3.0;\nqubit[3] q;\nx q[0];\nx q[1];\nccx q[0], q[1], q[2];",
  QFT:"OPENQASM 3.0;\nqubit[3] q;\nx q[0];\nh q[2];\ncp(pi/2) q[1], q[2];\ncp(pi/4) q[0], q[2];\nh q[1];\ncp(pi/2) q[0], q[1];\nh q[0];\nswap q[0], q[2];",
  Teleport:"OPENQASM 3.0;\nqubit[3] q;\nbit[2] c;\nry(pi/3) q[0];\nh q[1];\ncx q[1], q[2];\ncx q[0], q[1];\nh q[0];\nc[0] = measure q[0];\nc[1] = measure q[1];\nif (c[1] == 1) x q[2];\nif (c[0] == 1) z q[2];",
  "GHZ-20 (MPS)":"OPENQASM 3.0;\nqubit[20] q;\nh q[0];\n"+Array.from({length:19},(_,i)=>`cx q[${i}], q[${i+1}];`).join("\n"),
  "Clifford-50 (Stab)":"OPENQASM 3.0;\nqubit[50] q;\nh q[0];\n"+Array.from({length:49},(_,i)=>`cx q[${i}], q[${i+1}];`).join("\n"),
  "Clifford-100 (Stab)":"OPENQASM 3.0;\nqubit[100] q;\nh q[0];\n"+Array.from({length:99},(_,i)=>`cx q[${i}], q[${i+1}];`).join("\n")
};
$("demo").onchange=()=>{const k=$("demo").value;if(!k)return;$("src").value=demos[k];$("eng").value=k==="Teleport"?"dynamic":k.includes("MPS")?"mps":k.includes("Stab")?"stabilizer":"ideal";$("go").click()};
onresize=size;
if(window.__QAP_LAB_BOOT__){
  const d=window.__QAP_LAB_BOOT__;
  const entries=Object.entries(d.result||{}).sort((a,b)=>b[1].p-a[1].p);
  $("info").textContent=`Routed SWAPs: ${d.swaps||0}${d.purity!==undefined?" · Purity "+d.purity.toFixed(3):""}${d.duration_ns?" · "+Math.round(d.duration_ns)+" ns":""}`;
  $("out").innerHTML=entries.slice(0,24).map(([bs,r])=>`<div class="row"><span title="|${bs}>">|${fmtBs(bs)}&gt;</span><i style="width:${(r.p*100).toFixed(1)}%"></i><span>${(r.p*100).toFixed(1)}%</span></div>`).join("");
  lastLabRes=d;
}else{$("go").click();}
loadLabThree(initStandalone3D);
</script></body></html>
"""


# ============================================================================
# 6. FASTAPI ENDPOINTS & HIGH-SPEED RETRIEVAL CACHES
# ============================================================================
app = FastAPI(title="QAP: Quantum Architectural Processor")
app.add_middleware(GZipMiddleware, minimum_size=500, compresslevel=6)

_THREE_CDN_URL = "https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js"
_THREE_CACHE_PATH = Path.home() / ".cache" / "qap" / "three.r128.min.js"
_THREE_MEM_BYTES: bytes | None = None
_BOOT_HTML_CACHE: dict[str, tuple[str, bytes, str]] = {}
_MAT_CACHE: OrderedDict[tuple, dict] = OrderedDict()
_GUIDE_CACHE: OrderedDict[tuple, dict] = OrderedDict()
_SWEEP_CACHE: OrderedDict[tuple, dict] = OrderedDict()
_TRACE_CACHE: OrderedDict[tuple, dict] = OrderedDict()
_PULSE_CACHE: OrderedDict[tuple, dict] = OrderedDict()
_QEC_CACHE: dict[str, dict] = {}
_ATOM_BUILD_CACHE: OrderedDict[tuple, dict] = OrderedDict()
_ATOM_CATALOG_CACHE: dict | None = None


def _lru_get(cache: OrderedDict, key):
    hit = cache.get(key)
    if hit is not None:
        cache.move_to_end(key)
    return hit


def _lru_put(cache: OrderedDict, key, val, maxsize: int):
    cache[key] = val
    cache.move_to_end(key)
    while len(cache) > maxsize:
        cache.popitem(last=False)
    return val


class MaterialSpec(BaseModel):
    substrate: str = "sapphire"
    metal: str = "ta_alpha"
    passivation: str = "uhv_anneal"
    via_type: str = "indium_bump"
    ox_pressure_torr: float = 1.2
    ox_time_min: float = 26.0
    jj_area_um2: float = 0.06
    pad_width_um: float = 120.0
    pad_gap_um: float = 24.0
    cpw_w_um: float = 12.0
    cpw_s_um: float = 5.0
    res_len_mm: float = 4.2
    coupling_g_mhz: float = 75.0
    temp_mk: float = 15.0
    purcell_filter: bool = False
    qubits: list[list[int]] = Field(default_factory=list)
    edges: list[list[int]] = Field(default_factory=list)
    vias: list[dict] = Field(default_factory=list)
    qubit_freqs: list[float] = Field(default_factory=list)


class Job(BaseModel):
    qasm: str
    engine: str = "ideal"
    shots: int = 1024
    edges: list[list[int]] | None = None
    route_on_chip: bool = True
    t1: float = 82.0
    t2: float = 95.0
    p1q: float = 0.001
    p2q: float = 0.008
    readout: float = 0.01
    zz_mhz: float = 0.02


def _spec_key(spec: MaterialSpec) -> tuple:
    return (
        spec.substrate, spec.metal, spec.passivation, spec.via_type,
        round(spec.ox_pressure_torr, 4), round(spec.ox_time_min, 4), round(spec.jj_area_um2, 5),
        round(spec.pad_width_um, 3), round(spec.pad_gap_um, 3), round(spec.cpw_w_um, 3),
        round(spec.cpw_s_um, 3), round(spec.res_len_mm, 4), round(spec.coupling_g_mhz, 3),
        round(spec.temp_mk, 3), bool(spec.purcell_filter),
        tuple(tuple(q) for q in spec.qubits),
        tuple(tuple(e) for e in spec.edges),
        tuple((v.get("x"), v.get("y"), v.get("from"), v.get("to"), v.get("type")) for v in spec.vias),
        tuple(round(f, 4) for f in spec.qubit_freqs),
    )


def _cached_material_stack(spec: MaterialSpec) -> dict:
    key = _spec_key(spec)
    hit = _lru_get(_MAT_CACHE, key)
    if hit is not None:
        return hit
    return _lru_put(_MAT_CACHE, key, compute_material_stack(spec), 512)


def _build_boot_html(kind: str) -> tuple[str, bytes, str]:
    cached = _BOOT_HTML_CACHE.get(kind)
    if cached is not None:
        return cached
    if kind == "bench":
        def_q = [[1, 1, 0], [3, 1, 0], [1, 2, 0], [3, 2, 1]]
        def_e = [[0, 1], [0, 2], [1, 3], [2, 3]]
        def_v = [{"x": 3, "y": 2, "from": 0, "to": 1, "type": "indium_bump"}]
        mat = _cached_material_stack(MaterialSpec(qubits=def_q, edges=def_e, vias=def_v))
        sp = mat["sim_params"]
        def_qasm = "OPENQASM 3.0;\nqubit[4] q;\nh q[0];\ncx q[0], q[1];\ncx q[1], q[3];"
        tr = trace(Job(
            qasm=def_qasm, engine="noisy", edges=def_e, route_on_chip=True,
            t1=float(sp["t1"]), t2=float(sp["t2"]), p1q=float(sp["p2q"]) / 8.0,
            p2q=float(sp["p2q"]), readout=float(sp["readout"]), zz_mhz=float(sp["zz_khz"]) / 1000.0,
        ))
        payload = json.dumps({"mat": mat, "trace": tr}, separators=(",", ":")).replace("</", "<\\/")
        html = BENCH.replace("<!--__QAP_BOOT__-->", f"<script>window.__QAP_BOOT__={payload};</script>", 1)
    else:
        lab_qasm = "OPENQASM 3.0;\nqubit[8] q;\nh q[0];\n" + "\n".join(f"cx q[{i}], q[{i+1}];" for i in range(7))
        lab_res = run(Job(qasm=lab_qasm, engine="ideal", shots=1024))
        payload = json.dumps(lab_res, separators=(",", ":")).replace("</", "<\\/")
        html = PAGE.replace("<!--__QAP_LAB_BOOT__-->", f"<script>window.__QAP_LAB_BOOT__={payload};</script>", 1)
    raw = html.encode("utf-8")
    gz = gzip.compress(raw, compresslevel=6)
    etag = '"' + hashlib.sha256(raw).hexdigest()[:16] + '"'
    _BOOT_HTML_CACHE[kind] = (html, gz, etag)
    return html, gz, etag


def _serve_boot_html(request: Request, kind: str) -> Response:
    html, gz, etag = _build_boot_html(kind)
    if request.headers.get("if-none-match") == etag:
        return Response(status_code=304, headers={"ETag": etag, "Cache-Control": "no-cache", "Vary": "Accept-Encoding"})
    if "gzip" in request.headers.get("accept-encoding", "").lower():
        return Response(
            content=gz,
            media_type="text/html; charset=utf-8",
            headers={"Content-Encoding": "gzip", "ETag": etag, "Cache-Control": "no-cache", "Vary": "Accept-Encoding"},
        )
    return HTMLResponse(content=html, headers={"ETag": etag, "Cache-Control": "no-cache", "Vary": "Accept-Encoding"})


@app.get("/", response_class=HTMLResponse)
def bench(request: Request):
    return _serve_boot_html(request, "bench")


@app.get("/lab", response_class=HTMLResponse)
def home(request: Request):
    return _serve_boot_html(request, "lab")


_THREE_WARM_STARTED = False


def _warm_three_bg():
    """Background daemon: load Three.js from disk cache or download once without blocking requests."""
    global _THREE_MEM_BYTES
    try:
        if _THREE_CACHE_PATH.is_file() and _THREE_CACHE_PATH.stat().st_size > 100_000:
            _THREE_MEM_BYTES = _THREE_CACHE_PATH.read_bytes()
            return
        req = urllib.request.Request(_THREE_CDN_URL, headers={"User-Agent": "QAP-Local-Cache/1.0"})
        with urllib.request.urlopen(req, timeout=5.0) as resp:
            data = resp.read()
        if len(data) > 100_000:
            _THREE_MEM_BYTES = data
            try:
                _THREE_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
                tmp = _THREE_CACHE_PATH.with_suffix(".tmp")
                tmp.write_bytes(data)
                os.replace(tmp, _THREE_CACHE_PATH)
            except OSError:
                pass
    except Exception:
        pass


def _start_bg_warmup():
    global _THREE_WARM_STARTED
    if _THREE_WARM_STARTED:
        return
    _THREE_WARM_STARTED = True
    def _runner():
        for fn in (
            lambda: _build_boot_html("bench"),
            lambda: _build_boot_html("lab"),
            lambda: materials_guide(MaterialSpec()),
            lambda: qec(),
            _warm_three_bg,
        ):
            try:
                fn()
            except Exception:
                pass
    threading.Thread(target=_runner, daemon=True).start()


@app.get("/vendor/three.min.js")
def vendor_three():
    """Serve Three.js instantly from RAM/disk cache, or 302 redirect to CDN with zero server stall."""
    global _THREE_MEM_BYTES
    headers = {"Cache-Control": "public, max-age=31536000, immutable"}
    if _THREE_MEM_BYTES is not None:
        return Response(content=_THREE_MEM_BYTES, media_type="application/javascript; charset=utf-8", headers=headers)
    if _THREE_CACHE_PATH.is_file() and _THREE_CACHE_PATH.stat().st_size > 100_000:
        _THREE_MEM_BYTES = _THREE_CACHE_PATH.read_bytes()
        return Response(content=_THREE_MEM_BYTES, media_type="application/javascript; charset=utf-8", headers=headers)
    _start_bg_warmup()
    return RedirectResponse(url=_THREE_CDN_URL, status_code=302)


@app.post("/materials")
def materials_endpoint(spec: MaterialSpec):
    return _cached_material_stack(spec)


@app.post("/materials/guide")
def materials_guide(spec: MaterialSpec):
    """Per-metal & per-substrate plain-language guide + all 64 pairs ranked."""
    gkey = _spec_key(spec.model_copy(update={"substrate": "*", "metal": "*"}))
    hit = _lru_get(_GUIDE_CACHE, gkey)
    if hit is not None:
        return hit
    metals = [{
        "id": key, "name": m["name"], "plain": m["plain"], "tc": m["tc_k"], "lk": m["lk_ph_sq"],
        "lambda_l": m["lambda_l_nm"], "oxide_nm": m["oxide_nm"],
        "gap_uev": round(1.764 * 86.173 * m["tc_k"]),
        "pair_ghz": round(3.528 * 20.837 * m["tc_k"]),
    } for key, m in METALS.items()]
    substrates = [{
        "id": key, "name": s["name"], "plain": s["plain"],
        "eps_r": s["eps_r"], "tan_d": s["tan_d"], "k_4k": s["k_4k"], "wafer_mm": s["wafer_mm"],
    } for key, s in SUBSTRATES.items()]
    rank = []
    for sk, sub in SUBSTRATES.items():
        for mk, met in METALS.items():
            d = _cached_material_stack(spec.model_copy(update={"substrate": sk, "metal": mk}))
            rank.append({
                "sub": sk, "met": mk, "name": met["name"] + " on " + sub["name"],
                "t1": d["t1_us"], "yield_pct": d["yield_pct"], "warn": len(d["warnings"]),
            })
    rank.sort(key=lambda r: (r["warn"], -r["t1"]))
    out = {"metals": metals, "substrates": substrates, "rank": rank[:10]}
    return _lru_put(_GUIDE_CACHE, gkey, out, 64)


@app.post("/materials/sweep")
def materials_sweep(spec: MaterialSpec, kind: str = "temp"):
    skey = (kind, _spec_key(spec))
    hit = _lru_get(_SWEEP_CACHE, skey)
    if hit is not None:
        return hit
    if kind == "temp":
        xs = [10, 20, 35, 50, 75, 100, 130, 160, 190, 220, 250]
        ys = [_cached_material_stack(spec.model_copy(update={"temp_mk": x}))["t1_us"] for x in xs]
        res = {"x": xs, "y": ys, "title": "T1 Relaxation vs Cryostat Temp", "unit": "us", "x_unit": "mK",
               "note": "Above ~120 mK, thermally broken Cooper pairs (quasiparticles) rapidly collapse T1."}
    elif kind == "ox":
        xs = [2, 5, 10, 15, 22, 30, 40, 50, 60]
        ys = [_cached_material_stack(spec.model_copy(update={"ox_time_min": x}))["f01_ghz"] for x in xs]
        res = {"x": xs, "y": ys, "title": "Qubit f01 vs AlOx Oxidation Time", "unit": "GHz", "x_unit": "min",
               "note": "Longer O2 exposure thickens the AlOx tunnel barrier, lowering Ic and f01."}
    elif kind == "gap":
        xs = [8, 12, 16, 20, 28, 36, 48, 60, 75]
        ratio = spec.pad_width_um / max(6.0, spec.pad_gap_um)
        ys = [_cached_material_stack(spec.model_copy(update={"pad_gap_um": x, "pad_width_um": x * ratio}))["t1_us"] for x in xs]
        res = {"x": xs, "y": ys, "title": "T1 vs Shunt Pad Gap (Constant f01)", "unit": "us", "x_unit": "um",
               "note": "Scaling pad gap and width together keeps f01 fixed while pulling electric fields out of lossy surface oxides (TLS), extending T1."}
    elif kind == "readout":
        xs = [25, 40, 55, 70, 85, 105, 125, 150, 175]
        ys = [_cached_material_stack(spec.model_copy(update={"coupling_g_mhz": x}))["readout_metrics"]["fidelity_pct"] for x in xs]
        res = {"x": xs, "y": ys, "title": "Single-Shot Readout Fidelity vs Coupling g/2pi", "unit": "%", "x_unit": "MHz",
               "note": "Higher g boosts dispersive shift 2*chi and IQ SNR, until Purcell T1 decay during readout lowers fidelity."}
    else:
        xs = [2, 4, 6, 8, 10, 12, 15, 18, 22]
        ys = [_cached_material_stack(spec.model_copy(update={"cpw_s_um": x}))["z0_ohm"] for x in xs]
        res = {"x": xs, "y": ys, "title": "CPW Impedance Z0 vs Gap S", "unit": "Ohm", "x_unit": "um",
               "note": "Match Z0 near 50 Ohm to minimize microwave reflections."}
    return _lru_put(_SWEEP_CACHE, skey, res, 128)


@app.post("/run")
def run(job: Job):
    limits = {"ideal": 16, "noisy": 8, "mps": 64, "stabilizer": 100, "dynamic": 10}
    try:
        n, gates = parse(job.qasm, limit=limits.get(job.engine, 16))
        pos, edges = lattice(n)
        routed, swaps, layout, unroutable = route(n, gates, edges)
        has_dyn = any(nm in ("reset", "if") for nm, _, _ in gates)
        note = "Circuit uses reset/if feed-forward - switch engine to 'dynamic' for mid-circuit control." if (has_dyn and job.engine != "dynamic") else ""
        if job.engine == "ideal":
            res, p1 = simulate(n, gates, job.shots, return_p1=True)
            return {"result": res, "qubit_p1": p1, "pos": pos, "edges": edges, "swaps": swaps, "unroutable": unroutable, "note": note}
        if job.engine == "noisy":
            cfg = {"t1": job.t1, "t2": job.t2, "p1q": job.p1q, "p2q": job.p2q, "readout": job.readout, "zz_mhz": job.zz_mhz}
            res, pur, dur, p1 = noisy_simulate(n, routed, job.shots, cfg, edges, layout=layout, return_p1=True)
            return {"result": res, "qubit_p1": p1, "pos": pos, "edges": edges, "swaps": swaps, "unroutable": unroutable, "purity": pur, "duration_ns": dur, "note": note}
        if job.engine == "mps":
            res, p1 = mps_simulate(n, gates, job.shots, return_p1=True)
            return {"result": res, "qubit_p1": p1, "pos": pos, "edges": edges, "swaps": swaps, "unroutable": unroutable, "note": note}
        if job.engine == "stabilizer":
            res, p1 = stab_simulate(n, gates, job.shots, return_p1=True)
            return {"result": res, "qubit_p1": p1, "pos": pos, "edges": edges, "swaps": swaps, "unroutable": unroutable, "note": note}
        if job.engine == "dynamic":
            res, p1 = dynamic_simulate(n, gates, job.shots, return_p1=True)
            return {"result": res, "qubit_p1": p1, "pos": pos, "edges": edges, "swaps": swaps, "unroutable": unroutable, "note": ""}
        raise ValueError("unknown engine")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/trace")
def trace(job: Job):
    tkey = (
        job.qasm, job.engine,
        tuple(tuple(e) for e in job.edges) if job.edges is not None else None,
        bool(job.route_on_chip), round(job.t1, 3), round(job.t2, 3),
        round(job.p1q, 6), round(job.p2q, 6), round(job.readout, 5), round(job.zz_mhz, 5),
    )
    hit = _lru_get(_TRACE_CACHE, tkey)
    if hit is not None:
        return hit
    try:
        n, gates = parse(job.qasm, limit=24)
        edges = job.edges if job.edges is not None else lattice(n)[1]
        if job.route_on_chip:
            routed, swaps, layout, unroutable = route(n, gates, edges)
        else:
            routed, swaps, layout, unroutable = gates, 0, list(range(n)), 0
        cfg = {"t1": job.t1, "t2": job.t2, "p1q": job.p1q, "p2q": job.p2q, "readout": job.readout, "zz_mhz": job.zz_mhz}

        lay = list(range(n))

        def move(a, b):
            lay[:] = [b if p == a else a if p == b else p for p in lay]

        def logical(psi):
            return psi.reshape([2] * n).transpose(lay).reshape(-1)

        if n <= 7:
            mode = "Density" if job.engine == "noisy" else "Statevector"
            psi = np.zeros(1 << n, complex)
            psi[0] = 1.0
            rho = np.outer(psi, psi.conj())
            steps = [{**analyze_state(rho, psi, n, job.readout if job.engine == "noisy" else 0.0), "time_ns": 0.0}]
            t_ns = 0.0
            for nm, qs, ang in routed:
                if nm in ("measure", "reset", "if"):
                    continue
                psi = apply(psi, n, nm, qs, ang)
                if ang == "route":
                    move(*qs)
                is_swap = nm == "swap" or ang == "route"
                if job.engine == "noisy":
                    if nm in ("cx", "cz", "swap"):
                        rho = _apply_2q_rho(rho, n, nm, qs)
                    else:
                        rho = channel(rho, n, qs[0], [matrix(nm, ang)])
                    for _ in range(3 if is_swap else 1):
                        rho, dt = _apply_noise_step(rho, n, qs, nm, cfg, edges)
                        t_ns += dt
                else:
                    rho = np.outer(psi, psi.conj())
                    t_ns += 720.0 if is_swap else 240.0 if nm in ("cx", "cz") else 35.0
                if ang == "route":
                    continue
                order = lay + [n + p for p in lay]
                rho_l = rho.reshape([2] * (2 * n)).transpose(order).reshape(1 << n, 1 << n)
                steps.append({**analyze_state(rho_l, logical(psi), n, job.readout if job.engine == "noisy" else 0.0), "time_ns": round(t_ns, 1)})
            res_out = {"steps": steps, "swaps": swaps, "unroutable": unroutable, "trace_mode": mode, "is_estimate": False}
            return _lru_put(_TRACE_CACHE, tkey, res_out, 256)

        if n <= 14:
            is_ideal = job.engine != "noisy"
            psi = np.zeros(1 << n, complex)
            psi[0] = 1.0
            t_ns, n2q = 0.0, 0
            steps = [analyze_statevector_fast(psi, n, 0.0, job.t1, job.t2, job.p2q, 0, ideal=is_ideal)]
            for nm, qs, ang in routed:
                if nm in ("measure", "reset", "if"):
                    continue
                psi = apply(psi, n, nm, qs, ang)
                if ang == "route":
                    move(*qs)
                    t_ns += 720.0
                    n2q += 3
                    continue
                is_swap = nm == "swap"
                is2 = nm in ("cx", "cz", "swap")
                t_ns += 720.0 if is_swap else 240.0 if is2 else 35.0
                n2q += 3 if is_swap else (1 if is2 else 0)
                steps.append(analyze_statevector_fast(logical(psi), n, t_ns, job.t1, job.t2, job.p2q, n2q, ideal=is_ideal))
            mode14 = "Statevector" if is_ideal else "Statevector (rough est.)"
            res_out = {"steps": steps, "swaps": swaps, "unroutable": unroutable, "trace_mode": mode14, "is_estimate": not is_ideal}
            return _lru_put(_TRACE_CACHE, tkey, res_out, 256)

        mps = _mps_init(n)
        cx4 = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], complex)
        cz4 = np.diag([1, 1, 1, -1]).astype(complex)
        sw4 = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], complex)
        t_ns, n2q = 0.0, 0
        b0, top0 = _mps_bloch_and_sample(mps, n, shots=256, seed=42)
        steps = [{
            "top": top0, "bloch": b0, "fidelity": 1.0, "purity": 1.0, "entropy": 0.0,
            "entanglement": [], "max_entanglement": 0.0, "max_concurrence": 0.0, "max_chsh": 0.0, "time_ns": 0.0,
        }]
        for nm, qs, ang in routed:
            if nm in ("measure", "reset", "if"):
                continue
            if ang == "route":
                move(*qs)
                _mps_apply_2q(mps, qs[0], qs[1], sw4, 64)
                t_ns += 720.0
                n2q += 3
                continue
            is_swap = nm == "swap"
            is2 = nm in ("cx", "cz", "swap")
            if nm == "cx":
                _mps_apply_2q(mps, qs[0], qs[1], cx4, 64)
            elif nm == "cz":
                _mps_apply_2q(mps, qs[0], qs[1], cz4, 64)
            elif nm == "swap":
                _mps_apply_2q(mps, qs[0], qs[1], sw4, 64)
            else:
                _mps_1q(mps, qs[0], matrix(nm, ang))
            t_ns += 720.0 if is_swap else 240.0 if is2 else 35.0
            n2q += 3 if is_swap else (1 if is2 else 0)
            bl, tp = _mps_bloch_and_sample(mps, n, shots=256, seed=42)
            bl = [bl[p] for p in lay]
            tp = [["".join(k[p] for p in lay), pr, ph] for k, pr, ph in tp]
            s1 = []
            for bx, by, bz in bl:
                r_len = min(1.0, math.sqrt(bx * bx + by * by + bz * bz))
                lp, lm = max(1e-12, (1.0 + r_len) * 0.5), max(1e-12, (1.0 - r_len) * 0.5)
                s1.append(float(-(lp * math.log2(lp) + lm * math.log2(lm))))
            ent_links = []
            for a, b in edges:
                if 0 <= a < n and 0 <= b < n and s1[a] > 0.12 and s1[b] > 0.12:
                    sv = round(min(1.0, min(s1[a], s1[b])), 3)
                    ent_links.append([a, b, sv, 0.0, 0.0])
            max_e = max(s1) if s1 else 0.0
            is_ideal_mps = job.engine != "noisy"
            if is_ideal_mps:
                fid_mps, pur_mps = 1.0, 1.0
            else:
                est_f = math.exp(-t_ns / max(1000.0, job.t2 * 1000.0) * 0.4) * ((1.0 - job.p2q) ** n2q)
                fid_mps = round(max(0.0, min(1.0, est_f)), 4)
                pur_mps = round(max(0.0, min(1.0, est_f ** 1.4)), 4)
            steps.append({
                "top": tp, "bloch": bl, "fidelity": fid_mps,
                "purity": pur_mps, "is_estimate": not is_ideal_mps,
                "entropy": round(sum(s1) / max(1, n), 3),
                "entanglement": ent_links[:16], "max_entanglement": round(min(1.0, max_e), 3),
                "max_concurrence": 0.0, "max_chsh": 0.0, "time_ns": round(t_ns, 1),
            })
        is_ideal_mps = job.engine != "noisy"
        mode_mps = "MPS-24Q" if is_ideal_mps else "MPS-24Q (rough est.)"
        res_out = {"steps": steps, "swaps": swaps, "unroutable": unroutable, "trace_mode": mode_mps, "is_estimate": not is_ideal_mps}
        return _lru_put(_TRACE_CACHE, tkey, res_out, 256)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.get("/pulse")
def pulses(method: str = "drag", alpha_mhz: float | None = None):
    pkey = (method, None if alpha_mhz is None else round(float(alpha_mhz), 2))
    hit = _lru_get(_PULSE_CACHE, pkey)
    if hit is not None:
        return hit
    res = drag(alpha_mhz=alpha_mhz) if method == "drag" else grape(alpha_mhz=alpha_mhz)
    return _lru_put(_PULSE_CACHE, pkey, res, 64)


@app.get("/qec")
def qec():
    hit = _QEC_CACHE.get("default")
    if hit is None:
        hit = qec_sweep()
        _QEC_CACHE["default"] = hit
    return hit


@app.get("/surface")
def surface():
    return surface_sweep()


class AtomBuildReq(BaseModel):
    material_id: str = "si_hr"
    nx: int = 1
    ny: int = 1
    nz: int = 1


class AtomEditReq(BaseModel):
    structure: dict
    op: str
    atom_id: int | None = None
    el: str = "O"
    x: float | None = None
    y: float | None = None
    z: float | None = None
    dx: float = 0.0
    dy: float = 0.0
    dz: float = 0.0
    height_a: float = 2.0


class AtomSurfaceReq(BaseModel):
    material_id: str = "si_hr"
    h: int = 1
    k: int = 0
    l: int = 0
    layers: int = 4
    vacuum_a: float = 10.0
    repeat_xy: int = 2


class AtomInterfaceReq(BaseModel):
    metal_id: str = "ta_alpha"
    sub_id: str = "sapphire"
    hkl_m: list[int] = Field(default_factory=lambda: [1, 1, 0])
    hkl_s: list[int] = Field(default_factory=lambda: [0, 0, 1])
    metal_layers: int = 3
    sub_layers: int = 3
    gap_a: float = 2.3
    vacuum_a: float = 10.0


class AtomStructureReq(BaseModel):
    structure: dict
    fmt: str = "cif"
    wavelength_a: float = 1.540598


class AtomImportReq(BaseModel):
    fmt: str = "cif"
    text: str
    name: str = "Imported Crystal"


@app.get("/atoms/catalog")
def atoms_catalog():
    global _ATOM_CATALOG_CACHE
    if _ATOM_CATALOG_CACHE is None:
        _ATOM_CATALOG_CACHE = {
            "materials": {
                k: {
                    "name": v["name"], "category": v["category"], "space_group": v["space_group"],
                    "cell": v["cell"], "source": v["source"], "provenance": v["provenance"], "notes": v["notes"],
                }
                for k, v in CRYSTAL_DB.items()
            },
            "elements": {k: {"Z": v["Z"], "mass": v["mass"], "r_cov": v["r_cov"], "color": v["color"]} for k, v in ELEMENTS_DATA.items()},
        }
    return _ATOM_CATALOG_CACHE


@app.post("/atoms/build")
def atoms_build(req: AtomBuildReq):
    akey = (req.material_id, int(req.nx), int(req.ny), int(req.nz))
    hit = _lru_get(_ATOM_BUILD_CACHE, akey)
    if hit is not None:
        return hit
    try:
        st = build_crystal(req.material_id, req.nx, req.ny, req.nz)
        out = {"structure": st, "analysis": analyze_structure(st), "xrd": simulate_powder_xrd(st)}
        return _lru_put(_ATOM_BUILD_CACHE, akey, out, 64)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/atoms/edit")
def atoms_edit(req: AtomEditReq):
    try:
        st = edit_atoms(req.structure, req.op, req.atom_id, req.el, req.x, req.y, req.z, req.dx, req.dy, req.dz, req.height_a)
        return {"structure": st, "analysis": analyze_structure(st), "xrd": simulate_powder_xrd(st)}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/atoms/surface")
def atoms_surface(req: AtomSurfaceReq):
    try:
        st = cut_surface_slab(req.material_id, req.h, req.k, req.l, req.layers, req.vacuum_a, req.repeat_xy)
        return {"structure": st, "analysis": analyze_structure(st), "xrd": simulate_powder_xrd(st)}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/atoms/interface")
def atoms_interface(req: AtomInterfaceReq):
    try:
        st = build_interface(req.metal_id, req.sub_id, tuple(req.hkl_m), tuple(req.hkl_s), req.metal_layers, req.sub_layers, req.gap_a, req.vacuum_a)
        return {"structure": st, "analysis": analyze_structure(st), "xrd": simulate_powder_xrd(st)}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/atoms/analyze")
def atoms_analyze(req: AtomStructureReq):
    try:
        return {"analysis": analyze_structure(req.structure), "xrd": simulate_powder_xrd(req.structure, wavelength_a=req.wavelength_a)}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/atoms/export")
def atoms_export(req: AtomStructureReq):
    try:
        fmt = req.fmt.lower().strip()
        if fmt == "cif":
            content = export_cif(req.structure)
        elif fmt == "xyz":
            content = export_xyz(req.structure)
        elif fmt == "poscar":
            content = export_poscar(req.structure)
        else:
            raise ValueError(f"Unsupported format: {fmt}")
        return {"fmt": fmt, "text": content}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/atoms/import")
def atoms_import(req: AtomImportReq):
    try:
        fmt = req.fmt.lower().strip()
        if fmt == "cif":
            st = import_cif(req.text, req.name)
        elif fmt == "xyz":
            st = import_xyz(req.text, req.name)
        elif fmt == "poscar":
            st = import_poscar(req.text, req.name)
        else:
            raise ValueError(f"Unsupported format: {fmt}")
        return {"structure": st, "analysis": analyze_structure(st), "xrd": simulate_powder_xrd(st)}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


# ============================================================================
# 7. SELF-TEST SUITE (python q_architect_omni.py --selftest)
# ============================================================================
def run_selftest():
    # 1. Default material physics sanity
    mat_d = compute_material_stack(MaterialSpec())
    assert 4.5 <= mat_d["f01_ghz"] <= 5.5, f"f01 out of range: {mat_d['f01_ghz']}"
    assert -300.0 <= mat_d["alpha_mhz"] <= -200.0, f"alpha out of range: {mat_d['alpha_mhz']}"
    assert 35.0 <= mat_d["ej_ec"] <= 80.0, f"EJ/EC out of range: {mat_d['ej_ec']}"
    assert mat_d["bcs_gap_uev"] > 500.0 and mat_d["lj_nh"] > 5.0

    # 2. Bloch Y-axis sign check (Rx(+pi/2)|0> -> -Y)
    psi = apply(np.array([1.0 + 0j, 0.0]), 1, "rx", [0], math.pi / 2)
    b_fast = analyze_statevector_fast(psi, 1)["bloch"][0]
    assert abs(b_fast[1] + 1.0) < 1e-3, f"Bloch Y sign wrong: {b_fast}"

    # 3. DRAG pulse fidelity & low leakage
    dr = drag()
    assert dr["fidelity"] > 0.99 and dr["leakage"] < 1e-4, f"DRAG failed: {dr['fidelity']}, {dr['leakage']}"

    # 4. Stabilizer vs exact statevector across 50 random Clifford circuits
    rng = np.random.default_rng(123)
    for _ in range(50):
        n = 3
        gates = []
        for _ in range(12):
            g = rng.choice(["h", "s", "x", "z", "cx", "cz"])
            if g in ("cx", "cz"):
                a, b = rng.choice(n, size=2, replace=False)
                gates.append((g, [int(a), int(b)], None))
            else:
                gates.append((g, [int(rng.integers(0, n))], None))
        exact = simulate(n, gates, shots=1, seed=1)
        stab = stab_simulate(n, gates, shots=128, seed=1)
        for bitstr in stab:
            assert bitstr in exact and exact[bitstr]["p"] > 1e-5, f"Stabilizer mismatch: {bitstr}"

    # 5. MPS vs exact on entangled 6-qubit circuit
    n_m, g_m = parse("qubit[6] q; h q[0]; cx q[0], q[1]; cx q[1], q[2]; ry(pi/3) q[3]; cx q[2], q[3]; cx q[3], q[5];")
    mps_res = mps_simulate(n_m, g_m, shots=512, seed=42)
    ex_res = simulate(n_m, g_m, shots=512, seed=42)
    overlap = sum(math.sqrt(mps_res.get(k, {"p": 0})["p"] * ex_res.get(k, {"p": 0})["p"]) for k in set(mps_res) | set(ex_res))
    assert overlap > 0.95, f"MPS overlap too low: {overlap}"

    # 6. Routed vs unrouted trace impact
    q_line = "OPENQASM 3.0;\nqubit[4] q;\nh q[0];\ncx q[0], q[3];"
    t_routed = trace(Job(qasm=q_line, engine="noisy", edges=[[0, 1], [1, 2], [2, 3]], route_on_chip=True))
    t_unrouted = trace(Job(qasm=q_line, engine="noisy", edges=[[0, 1], [1, 2], [2, 3]], route_on_chip=False))
    assert t_routed["swaps"] > 0 and t_routed["steps"][-1]["time_ns"] > t_unrouted["steps"][-1]["time_ns"]
    assert t_routed["steps"][-1]["fidelity"] < t_unrouted["steps"][-1]["fidelity"]

    # 7. Guide & Sweep endpoints
    guide = materials_guide(MaterialSpec())
    assert len(guide["metals"]) == 8 and len(guide["substrates"]) == 8 and len(guide["rank"]) == 10
    sw = materials_sweep(MaterialSpec(), kind="gap")
    assert len(sw["x"]) == len(sw["y"]) and sw["y"][-1] > sw["y"][0]

    # 8. Bell state ket formula, Concurrence & CHSH Bell nonlocality
    bell_tr = trace(Job(qasm="qubit[2] q; h q[0]; cx q[0], q[1];", engine="ideal", edges=[[0, 1]]))
    assert "|00>" in bell_tr["steps"][-1]["ket"] and "|11>" in bell_tr["steps"][-1]["ket"]
    assert len(bell_tr["steps"][-1]["entanglement"]) == 1 and bell_tr["steps"][-1]["entanglement"][0][2] > 0.9
    assert bell_tr["steps"][-1]["max_concurrence"] > 0.99 and bell_tr["steps"][-1]["max_chsh"] > 2.8

    # 9. Exact 8Q two-Bell-pair separation & 8Q GHZ physics
    two_bell = trace(Job(qasm="qubit[8] q; h q[0]; cx q[0], q[1]; h q[2]; cx q[2], q[3];", engine="ideal", route_on_chip=False))
    pairs_2b = {(e[0], e[1]) for e in two_bell["steps"][-1]["entanglement"]}
    assert pairs_2b == {(0, 1), (2, 3)}, f"False cross-pair entanglement in 8Q: {pairs_2b}"
    ghz8 = trace(Job(qasm="qubit[8] q; h q[0]; " + " ".join(f"cx q[{i}], q[{i+1}];" for i in range(7)), engine="ideal", route_on_chip=False))
    assert ghz8["steps"][-1]["max_concurrence"] < 0.01 and abs(ghz8["steps"][-1]["max_entanglement"] - 0.5) < 0.02

    # 10. Stabilizer sx Clifford accuracy vs exact statevector
    sx_ex = simulate(2, [("sx", [0], None), ("cx", [0, 1], None)], shots=1, seed=1)
    sx_st = stab_simulate(2, [("sx", [0], None), ("cx", [0, 1], None)], shots=128, seed=1)
    for bs in sx_st:
        assert bs in sx_ex and sx_ex[bs]["p"] > 0.4, f"Stabilizer sx mismatch: {bs}"

    # 11. Purcell filter 18x suppression & disconnected-chip unroutable detection
    mat_pf = compute_material_stack(MaterialSpec(purcell_filter=True))
    assert mat_pf["t1_purcell_us"] > mat_d["t1_purcell_us"] * 17.5
    disc_tr = trace(Job(qasm="qubit[2] q; h q[0]; cx q[0], q[1];", engine="ideal", edges=[], route_on_chip=True))
    assert disc_tr["unroutable"] == 1

    # 12. /trace above 7 qubits: ideal=100% & purity=1.00; noisy >7Q labeled rough estimate
    for n_big in (8, 16):
        q_big = f"OPENQASM 3.0;\nqubit[{n_big}] q;\nh q[0];\ncx q[0], q[1];"
        tr_id = trace(Job(qasm=q_big, engine="ideal", route_on_chip=False))
        assert tr_id["steps"][-1]["fidelity"] == 1.0 and tr_id["steps"][-1]["purity"] == 1.0, f"Ideal {n_big}Q not 100%: {tr_id['steps'][-1]}"
        assert tr_id["is_estimate"] is False
        tr_ns = trace(Job(qasm=q_big, engine="noisy", route_on_chip=False))
        assert tr_ns["is_estimate"] is True and "rough est." in tr_ns["trace_mode"], f"Noisy {n_big}Q missing rough estimate label: {tr_ns['trace_mode']}"

    # 13. Collision-free auto-assignment on 19Q 28-edge chip
    chip19_q = [[1,1,0],[2,1,0],[3,1,0],[2,2,0],[3,2,0],[1,2,0],[1,3,0],[2,3,0],[3,3,0],[4,1,0],[4,2,0],[4,3,0],[5,1,0],[5,2,0],[5,3,0],[6,1,0],[6,2,0],[4,2,1],[3,2,1]]
    chip19_e = [[0,1],[1,2],[1,3],[2,4],[3,4],[0,5],[3,5],[5,6],[3,7],[6,7],[4,8],[7,8],[2,9],[4,10],[9,10],[8,11],[10,11],[9,12],[10,13],[12,13],[11,14],[13,14],[12,15],[13,16],[15,16],[10,17],[17,18],[4,18]]
    mat_c19 = compute_material_stack(MaterialSpec(qubits=chip19_q, edges=chip19_e, vias=[{"x":4,"y":2,"from":0,"to":1,"type":"indium_bump"}], qubit_freqs=[]))
    assert len(mat_c19["collisions"]) == 0, f"19Q chip still has collisions: {mat_c19['collisions']}"
    abs_a_ghz = abs(mat_c19["alpha_mhz"]) / 1000.0
    for ea, eb in chip19_e:
        df_e = abs(mat_c19["qubit_freqs"][ea] - mat_c19["qubit_freqs"][eb])
        assert df_e >= 0.065 and abs(df_e - abs_a_ghz) >= 0.035 and df_e < abs_a_ghz, f"Edge {ea}-{eb} df={df_e}"

    # 14. DRAG uses device anharmonicity and reports average gate fidelity
    dr_dev = drag(alpha_mhz=mat_d["alpha_mhz"])
    assert abs(dr_dev["alpha_mhz"] - mat_d["alpha_mhz"]) < 0.2, f"DRAG alpha mismatch: {dr_dev['alpha_mhz']} vs {mat_d['alpha_mhz']}"
    assert dr_dev["metric"] == "average_gate_fidelity" and dr_dev["fidelity"] > 0.999 and dr_dev["leakage"] < 1e-4
    dr_alt = drag(alpha_mhz=-180.0)
    assert abs(dr_alt["alpha_mhz"] - (-180.0)) < 0.2 and dr_alt["beta_ns"] != dr_dev["beta_ns"]

    # 15. Exact charge-basis diagonalization & Stim+PyMatching d=3,5,7 with error bars
    assert abs(mat_d["f01_exact_ghz"] - mat_d["f01_approx_ghz"]) < 0.1
    assert mat_d["alpha_exact_mhz"] < mat_d["alpha_approx_mhz"]
    assert mat_d["estimates"]["yield_pct"] and mat_d["estimates"]["qv_log2"] and mat_d["estimates"]["zz_khz"]
    surf = surface_sweep(distances=(3, 5, 7), shots=600)
    assert set(surf["curves"].keys()) == {"d=3", "d=5", "d=7"} and set(surf["errors"].keys()) == {"d=3", "d=5", "d=7"}
    assert all(len(surf["curves"][k]) == len(surf["p"]) and len(surf["errors"][k]) == len(surf["p"]) for k in ("d=3", "d=5", "d=7"))
    assert surf["curves"]["d=7"][0] <= surf["curves"]["d=3"][0] + 0.02

    # 16. Downstream exact transmon propagation & provenance
    assert mat_d["f01_ghz"] == mat_d["f01_exact_ghz"]
    assert mat_d["alpha_mhz"] == mat_d["alpha_exact_mhz"]
    assert "provenance" in mat_d and mat_d["provenance"]["alpha_mhz"]["kind"] == "computed"

    # 17. Atom Engine: Si nearest-neighbor ~2.35 A, bcc Ta CN = 8, Si XRD (111) near 28.4 deg and (222) absent
    si_c = build_crystal("si_hr", 1, 1, 1)
    si_an = analyze_structure(si_c)
    assert abs(si_an["nn_min_a"] - 2.3517) < 0.02, f"Si nearest-neighbor wrong: {si_an['nn_min_a']}"
    assert abs(si_an["coordination_mean"] - 4.0) < 1e-6, f"Si CN wrong: {si_an['coordination_mean']}"

    ta_c = build_crystal("ta_alpha", 1, 1, 1)
    ta_an = analyze_structure(ta_c)
    assert abs(ta_an["coordination_mean"] - 8.0) < 1e-6, f"bcc Ta CN wrong: {ta_an['coordination_mean']}"

    si_xrd = simulate_powder_xrd(si_c, wavelength_a=1.540598)
    p111 = [p for p in si_xrd["peaks"] if sorted(abs(x) for x in p["hkl"]) == [1, 1, 1]]
    p222 = [p for p in si_xrd["peaks"] if sorted(abs(x) for x in p["hkl"]) == [2, 2, 2]]
    assert len(p111) == 1 and 28.2 <= p111[0]["two_theta"] <= 28.6, f"Si (111) XRD peak wrong: {p111}"
    assert len(p222) == 0, f"Si (222) should be systematically absent: {p222}"

    # 18. Atom Engine: Round-trip export -> import (CIF, XYZ, POSCAR) keeps every atom
    si_ed = edit_atoms(si_c, "substitute", atom_id=0, el="Ge")
    si_ed = edit_atoms(si_ed, "interstitial", el="O")
    for fmt_name, exp_fn, imp_fn in [
        ("cif", export_cif, import_cif),
        ("xyz", export_xyz, import_xyz),
        ("poscar", export_poscar, import_poscar),
    ]:
        reimp = imp_fn(exp_fn(si_ed))
        assert len(reimp["atoms"]) == len(si_ed["atoms"]), f"{fmt_name} atom count mismatch"
        assert Counter(a["el"] for a in reimp["atoms"]) == Counter(a["el"] for a in si_ed["atoms"]), f"{fmt_name} species mismatch"

    # 19. Atom Engine: Surface slab & metal-substrate interface sanity
    slab_si111 = cut_surface_slab("si_hr", 1, 1, 1, layers=3, vacuum_a=10.0, repeat_xy=1)
    assert len(slab_si111["atoms"]) >= 6 and slab_si111["pbc"] == [True, True, False]
    iface_ta_sap = build_interface("ta_alpha", "sapphire", (1, 1, 0), (0, 0, 1))
    assert iface_ta_sap["interface_info"] is not None and len(iface_ta_sap["atoms"]) > 10

    # 20. Airbrush & Googie Themes + Fast Retrieval (pre-gzipped boot, LRU caches, zero em dashes)
    html_b, gz_b, etag_b = _build_boot_html("bench")
    html_l, gz_l, etag_l = _build_boot_html("lab")
    assert "window.__QAP_BOOT__=" in html_b and etag_b.startswith('"') and len(gz_b) < len(html_b.encode("utf-8"))
    assert "window.__QAP_LAB_BOOT__=" in html_l and etag_l.startswith('"') and len(gz_l) < len(html_l.encode("utf-8"))
    assert "@import url(" not in html_b and "@import url(" not in html_l
    assert "fonts.googleapis.com" not in html_b and "fonts.googleapis.com" not in html_l
    assert '<body data-theme="jetage" class="dark">' in html_b and '<body data-theme="jetage" class="dark">' in html_l
    assert "\u2014" not in html_b and "\u2014" not in html_l
    g1 = materials_guide(MaterialSpec())
    g2 = materials_guide(MaterialSpec())
    assert g1 is g2 and len(g1["rank"]) == 10
    sw1 = materials_sweep(MaterialSpec(), kind="temp")
    sw2 = materials_sweep(MaterialSpec(), kind="temp")
    assert sw1 is sw2
    p1 = pulses("drag", -280.0)
    p2 = pulses("drag", -280.0)
    assert p1 is p2
    ab1 = atoms_build(AtomBuildReq(material_id="si_hr"))
    ab2 = atoms_build(AtomBuildReq(material_id="si_hr"))
    assert ab1 is ab2
    assert "readout_metrics" in mat_d and 50.0 <= mat_d["readout_metrics"]["fidelity_pct"] <= 99.99
    assert mat_d["t2_echo_us"] >= mat_d["t2_us"] and len(mat_d["vna"]["s21_db_1"]) == len(mat_d["vna"]["s21_db"])
    sw_ro = materials_sweep(MaterialSpec(), kind="readout")
    assert len(sw_ro["x"]) == len(sw_ro["y"]) and max(sw_ro["y"]) > 80.0

    print("ALL SELFTESTS PASSED:", {
        "f01_ghz": mat_d["f01_ghz"], "f01_exact_ghz": mat_d["f01_exact_ghz"],
        "alpha_mhz": mat_d["alpha_mhz"], "alpha_exact_mhz": mat_d["alpha_exact_mhz"],
        "t1_us": mat_d["t1_us"], "chip19_collisions": len(mat_c19["collisions"]),
        "drag_avg_fid": round(dr_dev["fidelity"], 5), "mps_overlap": round(overlap, 4),
        "routed_swaps": t_routed["swaps"], "surface_engine": surf["engine"],
        "si_nn_a": si_an["nn_min_a"], "ta_cn": ta_an["coordination_mean"],
        "si_111_deg": p111[0]["two_theta"], "si_222_absent": len(p222) == 0,
    })


def run_benchmark():
    import time as _time
    _BOOT_HTML_CACHE.clear()
    _MAT_CACHE.clear()
    _GUIDE_CACHE.clear()
    _SWEEP_CACHE.clear()
    _TRACE_CACHE.clear()

    t0 = _time.perf_counter()
    html_b, gz_b, etag_b = _build_boot_html("bench")
    t_boot = (_time.perf_counter() - t0) * 1000
    t0 = _time.perf_counter()
    _build_boot_html("bench")
    t_boot_hit = (_time.perf_counter() - t0) * 1000

    t0 = _time.perf_counter()
    materials_guide(MaterialSpec())
    t_guide_cold = (_time.perf_counter() - t0) * 1000
    t0 = _time.perf_counter()
    materials_guide(MaterialSpec())
    t_guide_hit = (_time.perf_counter() - t0) * 1000

    t0 = _time.perf_counter()
    materials_sweep(MaterialSpec(), kind="temp")
    t_sweep_cold = (_time.perf_counter() - t0) * 1000
    t0 = _time.perf_counter()
    materials_sweep(MaterialSpec(), kind="temp")
    t_sweep_hit = (_time.perf_counter() - t0) * 1000

    q8 = Job(qasm="OPENQASM 3.0;\nqubit[8] q;\nh q[0];\ncx q[0], q[1];", engine="ideal", route_on_chip=False)
    t0 = _time.perf_counter()
    trace(q8)
    t_trace8_cold = (_time.perf_counter() - t0) * 1000
    t0 = _time.perf_counter()
    trace(q8)
    t_trace8_hit = (_time.perf_counter() - t0) * 1000

    si_c = build_crystal("si_hr", 1, 1, 1)
    t0 = _time.perf_counter()
    simulate_powder_xrd(si_c)
    t_xrd_ms = (_time.perf_counter() - t0) * 1000

    print(json.dumps({
        "bench_raw_bytes": len(html_b.encode("utf-8")),
        "bench_gzip_bytes": len(gz_b),
        "gzip_ratio": round(len(html_b.encode("utf-8")) / len(gz_b), 2),
        "boot_build_cold_ms": round(t_boot, 2),
        "boot_build_cached_ms": round(t_boot_hit, 4),
        "guide_64pairs_cold_ms": round(t_guide_cold, 2),
        "guide_64pairs_cached_ms": round(t_guide_hit, 4),
        "sweep_temp_cold_ms": round(t_sweep_cold, 2),
        "sweep_temp_cached_ms": round(t_sweep_hit, 4),
        "trace_8q_cold_ms": round(t_trace8_cold, 2),
        "trace_8q_cached_ms": round(t_trace8_hit, 4),
        "xrd_si_ms": round(t_xrd_ms, 2),
        "etag": etag_b,
    }, indent=2))


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        run_selftest()
    elif "--bench" in sys.argv:
        run_benchmark()
    else:
        _start_bg_warmup()
        import uvicorn
        uvicorn.run(app, host="127.0.0.1", port=8000)
