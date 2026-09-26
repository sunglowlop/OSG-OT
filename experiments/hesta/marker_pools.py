import re
from pathlib import Path
import numpy as np, pandas as pd
from experiments.hesta import common as hd
from experiments.hesta.common import T2B, derived, ckpt

LIVER_2B = {
    "Hepatoblasts": ["SPINK1"],
    "Hepatocytes & Erythrocytes": ["AFP", "APOA1", "APOC3", "TTR", "FGB", "AHSG", "SERPINA1", "ALB", "GSTA1"],
    "Cholangiocytes": ["SOX4", "CD24"],
    "Hepatic stellate cells": ["COL1A1", "DES"],
}
LIVER_LIT = {
    "Hepatoblasts": {"DLK1": "PMID 12665558 (Tanimizu 2003 J Cell Sci, doi 10.1242/jcs.00388)",
                     "AFP": "PMID 26081571 (Gordillo, Evans & Gouon-Evans 2015 Development review Orchestrating liver development)",
                     "TBX3": "PMID 19140222 (Lüdtke 2009 Hepatology, doi 10.1002/hep.22700)",
                     "PROX1": "PMID 10888866 (Sosa-Pineda 2000 Nat Genet, doi 10.1038/76996)",
                     "HNF4A": "PMID 12808453 (Parviz 2003 Nat Genet, doi 10.1038/ng1175)"},
    "Hepatocytes & Erythrocytes": {"ASGR1": "PMID 27143754 (Peters 2016 Development, doi 10.1242/dev.132209)",
                                   "CYP3A7": "PMID 8004129 (Schuetz 1994 Pharmacogenetics, doi 10.1097/00008571-199402000-00002)"},
    "Cholangiocytes": {"KRT19": "PMID 2461337 (Van Eyken 1988 Hepatology, doi 10.1002/hep.1840080619)",
                       "KRT7": "PMID 2461337 (Van Eyken 1988 Hepatology, doi 10.1002/hep.1840080619)",
                       "SOX9": "PMID 19403103 (Antoniou 2009 Gastroenterology, doi 10.1053/j.gastro.2009.02.051)",
                       "HNF1B": "PMID 11934849 (Coffinier 2002 Development, doi 10.1242/dev.129.8.1829)",
                       "EPCAM": "PMID 17664288 (Schmelzer 2007 J Exp Med, doi 10.1084/jem.20061603)"},
    "Hepatic stellate cells": {"ACTA2": "PMID 18195085 (Friedman 2008 Physiol Rev, doi 10.1152/physrev.00013.2007)",
                               "VIM": "PMID 18195085 (Friedman 2008 Physiol Rev, doi 10.1152/physrev.00013.2007)",
                               "PDGFRB": "PMID 19085956 (Asahina 2009 Hepatology, doi 10.1002/hep.22721)"},
}


def genes_of(s):
    return [g for g in re.findall(r"[A-Za-z0-9][A-Za-z0-9\-\.]*", str(s)) if g not in ("Hepatocytes", "Erythrocytes")]


POOL_EXTRA_HEART = {
    "Outflow & cushions": ["Atrioventricular mesenchyme"],
    "Ventricular myocardium": ["Compact myocardium"],
    "Epicardium": ["Epicardium & Pericardium"],
}


def pool(organ):
    if organ == "heart":
        rows = pd.read_csv(T2B).query("Organ == 'Heart'").set_index("Substructure")["Genes"].to_dict()
        return {m: list(dict.fromkeys(g for s in subs + POOL_EXTRA_HEART.get(m, []) for g in genes_of(rows[s]))) for m, subs in hd.MERGE.items()}
    return {k: LIVER_2B[k] + [g for g in LIVER_LIT[k] if g not in LIVER_2B[k]] for k in LIVER_2B}


def in_2b(organ, cls, gene):
    return 1 if organ == "heart" else int(gene in LIVER_2B[cls])


FORMAL = {"heart": dict(tag="highdm_pools", stage_from=None, genes_file=str(derived("heart") / "geneset_highdm_pools.txt")),
          "liver": dict(tag="highdm17", stage_from="CS17", genes_file=None)}


def model_genes(organ, tag=None):
    tag = tag or FORMAL[organ]["tag"]
    ns = ckpt(organ, tag) / "norm_stats.npz"
    return set(np.load(ns, allow_pickle=True)["genes"].astype(str))
