import json
import numpy as np
import ot as pot
from pathlib import Path
from paths import HESTA_RAW, HESTA_SI, CKPT, FIGS

HERE = Path(__file__).resolve().parent

HEART_H5AD = HESTA_RAW / "Heart.gene.h5ad"
LIVER_H5AD = HESTA_RAW / "Liver.gene.h5ad"
RAW_H5AD = {"heart": HEART_H5AD, "liver": LIVER_H5AD}
T2B = HESTA_SI / "hesta_table2b_substructure_markers.csv"

DAYS = {"CS12-13": 30.75, "CS14-15": 35.0, "CS17": 40.5, "CS18": 43.5, "CS19": 46.0, "CS20": 48.5, "CS23": 55.5}
STAGES = ["CS12-13", "CS14-15", "CS17", "CS18", "CS19", "CS20", "CS23"]

MERGE = {
    "Ventricular myocardium": ["Ventricular myocardium", "Compact ventricular myocardium",
                               "Trabecular ventricular myocardium", "Trabecular myocardium"],
    "Atrial myocardium":      ["Atrial myocardium"],
    "Endocardium":            ["Endocardium"],
    "Epicardium":             ["Epicardium", "Pericardium"],
    "Outflow & cushions":     ["Outflow tract", "Cushions", "Atrioventricular cushions",
                               "Atrioventricular mesenchyme & cushions"],
    "Vessels & mesenchyme":   ["Vessels", "Large vessels", "Mediastinal mesenchyme",
                               "Mediastinal mesenchyme & vessels"],
}
SUB2MAJOR = {s: m for m, subs in MERGE.items() for s in subs}
HEART_CTS = list(MERGE.keys())
CTS = {
    "heart": HEART_CTS,
    "liver": ["Hepatoblasts", "Hepatocytes & Erythrocytes", "Cholangiocytes", "Hepatic stellate cells"],
}
CCOL = {
    "heart": {"Ventricular myocardium": "#e34948", "Atrial myocardium": "#3987e5", "Endocardium": "#1baf7a",
              "Epicardium": "#f0a800", "Outflow & cushions": "#9467bd", "Vessels & mesenchyme": "#8c8c8c"},
    "liver": {"Hepatoblasts": "#3987e5", "Hepatocytes & Erythrocytes": "#e34948",
              "Cholangiocytes": "#1baf7a", "Hepatic stellate cells": "#f0a800"},
}
CAP, SEED, N_HVG = 2000, 0, 2000
REG, REG_M = 0.1, 1.0
FIGDIR = {"heart": "fig4", "liver": "fig5"}


def figdir(organ):
    d = FIGS / FIGDIR[organ]; d.mkdir(exist_ok=True); return d


def figname(organ, letter, ps=""):
    return f"{FIGDIR[organ]}{letter}{ps}"


def stage_label(s, sep=" "):
    return f"{s}{sep}({DAYS[s]:g} d)"


def derived(organ):
    return HERE / organ


def ckpt(organ, tag):
    return CKPT / "hesta" / f"{organ}_{tag}"


def celltype_of(organ, substructure):
    return substructure.map(SUB2MAJOR) if organ == "heart" else substructure


def markers(organ):
    return json.loads((derived(organ) / f"{organ}_markers.json").read_text(encoding="utf-8"))


def ot_pseudo_v(X0, X1, dt, reg=REG, reg_m=REG_M):
    a = np.ones(len(X0)) / len(X0); b = np.ones(len(X1)) / len(X1)
    G = pot.unbalanced.sinkhorn_unbalanced(a, b, pot.dist(X0, X1), reg, reg_m, numItermax=2000)
    bary = (G @ X1) / (G.sum(1, keepdims=True) + 1e-12)
    return (bary - X0) / dt
