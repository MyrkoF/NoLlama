#!/usr/bin/env python3
"""quantize_embed_int8.py — quantifie nomic-embed-text-v1.5 en INT8 (poids ET activations)
avec NNCF, hors ligne, a partir de l'IR FP16 deja present sur T01.

Pourquoi : le CPU de T01 (Core Ultra 9 285H) n'a NI AVX-512 NI AMX, mais il a AVX-VNNI.
En FP32 les GEMM de l'encodeur plafonnent ; en INT8 elles passent par le produit scalaire
entier d'AVX-VNNI. C'est le seul levier qui puisse depasser le gain de ~30 % obtenu en
reglant les fils.

La calibration se fait sur du texte local (aucun telechargement).
"""
import os, sys, glob, random

SRC = os.path.expanduser(sys.argv[1] if len(sys.argv) > 1 else "~/ia/models/nomic-embed-text-v1.5-ov")
DST = os.path.expanduser(sys.argv[2] if len(sys.argv) > 2 else "~/ia/models/nomic-embed-text-v1.5-ov-int8")

import numpy as np
import openvino as ov
import nncf
from transformers import AutoTokenizer

print("source :", SRC)
print("cible  :", DST, flush=True)

core = ov.Core()
model = core.read_model(os.path.join(SRC, "openvino_model.xml"))
tok = AutoTokenizer.from_pretrained(SRC)

# --- corpus de calibration : uniquement des fichiers locaux ---------------------
textes = []
for motif in ("/home/myrko/ia/NoLlama/*.md", "/home/myrko/ia/NoLlama/docs/**/*.md",
              "/usr/share/doc/*/README*", "/home/myrko/ia/NoLlama/*.py"):
    for f in glob.glob(motif, recursive=True)[:40]:
        try:
            t = " ".join(open(f, encoding="utf-8", errors="replace").read().split())
        except Exception:
            continue
        for i in range(0, min(len(t), 60000), 3000):
            m = t[i:i + 3000]
            if len(m) > 500:
                textes.append("search_document: " + m)
random.seed(0); random.shuffle(textes)
textes = textes[:300]
print(f"corpus de calibration : {len(textes)} morceaux de ~3000 caracteres", flush=True)
if len(textes) < 50:
    sys.exit("corpus de calibration trop maigre — abandon plutot que quantifier a l'aveugle")


def echantillons():
    for t in textes:
        enc = tok(t, return_tensors="np", truncation=True, max_length=2048)
        d = {"input_ids": enc["input_ids"].astype(np.int64),
             "attention_mask": enc["attention_mask"].astype(np.int64)}
        if "token_type_ids" in enc:
            d["token_type_ids"] = enc["token_type_ids"].astype(np.int64)
        else:
            d["token_type_ids"] = np.zeros_like(d["input_ids"])
        yield d


ds = nncf.Dataset(list(echantillons()))
print("quantification en cours (quelques minutes)...", flush=True)
q = nncf.quantize(
    model, ds,
    model_type=nncf.ModelType.TRANSFORMER,
    preset=nncf.QuantizationPreset.PERFORMANCE,
    subset_size=len(textes),
)
os.makedirs(DST, exist_ok=True)
ov.save_model(q, os.path.join(DST, "openvino_model.xml"))
# la pipeline GenAI veut le tokenizer OpenVINO et les fichiers HF dans le meme dossier
import shutil
for f in ("openvino_tokenizer.xml", "openvino_tokenizer.bin", "tokenizer.json",
          "tokenizer_config.json", "special_tokens_map.json", "vocab.txt"):
    s = os.path.join(SRC, f)
    if os.path.exists(s):
        shutil.copy2(s, os.path.join(DST, f))
print("ecrit dans", DST, flush=True)
