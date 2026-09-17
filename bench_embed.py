#!/usr/bin/env python3
"""bench_embed.py — chronometre nomic-embed-text-v1.5 en OpenVINO GenAI, HORS du
processus NoLlama, pour separer « la pipeline est mal reglee » de « elle est etouffee
par la cohabitation avec le LLM ».

Usage :
  venv/bin/python bench_embed.py                      # reglages par defaut
  venv/bin/python bench_embed.py --threads 16
  venv/bin/python bench_embed.py --hint THROUGHPUT --streams 2
  venv/bin/python bench_embed.py --max-length 1024
  venv/bin/python bench_embed.py --all                # balayage complet
  venv/bin/python bench_embed.py --cosine             # FP16 de reference, vecteurs

Chaque mesure imprime la charge systeme (`uptime`) a cote, parce que T01 indexe en
parallele et qu'un chiffre sans sa charge ne vaut rien.
"""
import argparse, json, os, statistics, sys, time

MODEL_DEFAUT = os.path.expanduser("~/ia/models/nomic-embed-text-v1.5-ov")

# ---------------------------------------------------------------- charges de test
MOT = "palabra"

def texte(nb_mots, prefixe="search_document: "):
    return prefixe + " ".join([MOT] * nb_mots)

CHARGES = [
    # (nom, nb_textes, nb_mots)  — 1 mot "palabra" ~ 1,3 jeton pour ce tokenizer
    ("50 x 20 mots", 50, 20),
    ("1 x 2000 mots", 1, 2000),
    ("8 x 1500 mots (lot NOMAD)", 8, 1500),
    ("50 x 400 mots", 50, 400),
]



# ------------------------------------------------- charge REELLE, telle que NOMAD l'envoie
# Un morceau NOMAD fait ~3000 caracteres de prose. Le compte de JETONS, pas de mots, est
# ce qui compte : "palabra" repete coute 3 jetons par mot (sous-mots), alors que de la
# prose naturelle coute ~1 jeton pour 4 caracteres. Mesurer en mots surestime donc la
# vitesse attendue d'un facteur 3 — c'est le piege de la premiere estimation.
CORPUS = None

def corpus():
    global CORPUS
    if CORPUS is None:
        txt = ""
        for f in ("/home/myrko/ia/NoLlama/README.md", "/home/myrko/ia/NoLlama/TODONT.md"):
            try:
                txt += open(f, encoding="utf-8", errors="replace").read()
            except Exception:
                pass
        txt = " ".join(txt.split())
        CORPUS = txt or ("lorem ipsum dolor sit amet " * 5000)
    return CORPUS

def morceau(nchars, i=0):
    c = corpus()
    d = (i * nchars) % max(1, len(c) - nchars - 1)
    return "search_document: " + c[d:d + nchars]

CHARGES_REELLES = [
    ("NOMAD 8 x 3000 chars", lambda: [morceau(3000, i) for i in range(8)]),
    ("NOMAD 1 x 3000 chars", lambda: [morceau(3000, 3)]),
    ("NOMAD 32 x 3000 chars", lambda: [morceau(3000, i) for i in range(32)]),
    ("requete courte 1 x 80 chars", lambda: [morceau(80, 7)]),
]


def charge():
    return os.getloadavg()[0]


def construire(model_dir, device, **opts):
    import openvino_genai as ovg
    Pipe = ovg.TextEmbeddingPipeline
    cfg = Pipe.Config()
    cfg.pooling_type = Pipe.PoolingType.MEAN
    cfg.normalize = True
    if opts.get("max_length"):
        cfg.max_length = opts["max_length"]
    if opts.get("pad_to_max_length"):
        cfg.pad_to_max_length = True
    if opts.get("batch_size"):
        cfg.batch_size = opts["batch_size"]
    props = {}
    if opts.get("threads"):
        props["INFERENCE_NUM_THREADS"] = opts["threads"]
    if opts.get("hint"):
        props["PERFORMANCE_HINT"] = opts["hint"]
    if opts.get("streams"):
        props["NUM_STREAMS"] = opts["streams"]
    if opts.get("core_type"):
        props["SCHEDULING_CORE_TYPE"] = opts["core_type"]
    t0 = time.time()
    pipe = Pipe(model_dir, device, cfg, **props)
    return pipe, time.time() - t0, props


def jetons(pipe, texts):
    """Compte les jetons reellement soumis, si la pipeline expose son tokenizer."""
    try:
        tok = pipe.get_tokenizer()
        enc = tok.encode(texts)
        return int(enc.input_ids.shape[0]) * int(enc.input_ids.shape[1])
    except Exception:
        return 0


def mesurer(pipe, nom, n, mots, repetitions=1):
    textes = [texte(mots)] * n
    durees = []
    for _ in range(repetitions):
        t = time.time()
        vecs = pipe.embed_documents(textes)
        durees.append(time.time() - t)
    d = min(durees)
    nj = jetons(pipe, textes)
    dbg = f"  jetons~{nj:6d}  {nj/d:7.0f} jet/s" if nj else ""
    print(f"    {nom:28s} {d:7.2f}s{dbg}  charge={charge():.1f}", flush=True)
    return d, len(vecs[0])


def serie(titre, model_dir, device, repetitions=1, **opts):
    print(f"\n[{time.strftime('%F %T')}] {titre}  charge_depart={charge():.1f}", flush=True)
    pipe, t_load, props = construire(model_dir, device, **opts)
    print(f"    (chargement {t_load:.1f}s ; proprietes={props or 'defaut'})", flush=True)
    pipe.embed_documents(["echauffement"])
    res = {}
    for nom, n, mots in CHARGES:
        d, dim = mesurer(pipe, nom, n, mots, repetitions)
        res[nom] = d
    del pipe
    return res


def cosinus(model_dir, autre_dir):
    """Compare les vecteurs du modele de reference et d'un second modele (ex. INT8)."""
    import math
    # De la prose REELLE : un mot repete ("palabra palabra ...") est un cas degenere
    # pour la quantification — les statistiques de calibration n'y ressemblent pas et
    # le cosinus s'effondre sur un texte que personne n'indexera jamais. Mesurer la
    # derive sur ce qui est reellement envoye, sinon on rejette un modele pour rien.
    textes = [morceau(3000, i) for i in range(10)]
    a, _, _ = construire(model_dir, "CPU")
    va = a.embed_documents(textes); del a
    b, _, _ = construire(autre_dir, "CPU")
    vb = b.embed_documents(textes); del b
    sims = []
    for x, y in zip(va, vb):
        num = sum(p * q for p, q in zip(x, y))
        na = math.sqrt(sum(p * p for p in x)); nb = math.sqrt(sum(q * q for q in y))
        sims.append(num / (na * nb))
    for i, s in enumerate(sims):
        print(f"    texte {i+1:2d}  cos={s:.5f}")
    print(f"    min={min(sims):.5f}  moyenne={statistics.mean(sims):.5f}")
    return min(sims)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model-dir", default=MODEL_DEFAUT)
    p.add_argument("--device", default="CPU")
    p.add_argument("--threads", type=int)
    p.add_argument("--hint")
    p.add_argument("--streams", type=int)
    p.add_argument("--core-type")
    p.add_argument("--max-length", type=int)
    p.add_argument("--pad-to-max-length", action="store_true")
    p.add_argument("--batch-size", type=int)
    p.add_argument("--repetitions", type=int, default=1)
    p.add_argument("--all", action="store_true", help="balayage des reglages")
    p.add_argument("--cosine", help="repertoire du 2e modele a comparer (cosinus)")
    p.add_argument("--reel", action="store_true", help="charges telles que NOMAD les envoie")
    a = p.parse_args()

    print(f"hote={os.uname().nodename}  coeurs={os.cpu_count()}  "
          f"date={time.strftime('%F %T')}  charge={os.getloadavg()}", flush=True)
    import openvino as ov
    print(f"openvino={ov.__version__}", flush=True)
    try:
        c = ov.Core()
        print("CPU:", c.get_property("CPU", "FULL_DEVICE_NAME"),
              "| INFERENCE_NUM_THREADS defaut:", c.get_property("CPU", "INFERENCE_NUM_THREADS"),
              "| HINT:", c.get_property("CPU", "PERFORMANCE_HINT"), flush=True)
    except Exception as e:
        print("proprietes CPU indisponibles:", e, flush=True)

    if a.cosine:
        cosinus(a.model_dir, a.cosine)
        return


    if a.reel:
        print(f"\n[{time.strftime('%F %T')}] charge REELLE  charge_depart={charge():.1f}", flush=True)
        pipe, t_load, props = construire(a.model_dir, a.device, threads=a.threads,
                                         hint=a.hint, streams=a.streams, core_type=a.core_type,
                                         max_length=a.max_length,
                                         pad_to_max_length=a.pad_to_max_length,
                                         batch_size=a.batch_size)
        print(f"    (chargement {t_load:.1f}s ; proprietes={props or 'defaut'})", flush=True)
        pipe.embed_documents(["echauffement"])
        try:
            from transformers import AutoTokenizer
            tk = AutoTokenizer.from_pretrained(a.model_dir)
        except Exception:
            tk = None
        for nom, faire in CHARGES_REELLES:
            textes = faire()
            nj = sum(len(tk(t)["input_ids"]) for t in textes) if tk else 0
            best = None
            for _ in range(max(1, a.repetitions)):
                t0 = time.time(); pipe.embed_documents(textes); d = time.time() - t0
                best = d if best is None else min(best, d)
            par = best / len(textes)
            sup = f" jetons={nj:6d} {nj/best:7.0f} jet/s" if nj else ""
            print(f"    {nom:30s} {best:7.2f}s  ({par:6.3f}s/morceau){sup}  charge={charge():.1f}", flush=True)
        return

    if a.all:
        variantes = [
            ("defaut (LATENCY implicite)", {}),
            ("INFERENCE_NUM_THREADS=16", {"threads": 16}),
            ("INFERENCE_NUM_THREADS=12", {"threads": 12}),
            ("INFERENCE_NUM_THREADS=8", {"threads": 8}),
            ("hint=THROUGHPUT", {"hint": "THROUGHPUT"}),
            ("hint=THROUGHPUT streams=2 threads=16", {"hint": "THROUGHPUT", "streams": 2, "threads": 16}),
            ("core_type=ANY_CORE threads=16", {"core_type": "ANY_CORE", "threads": 16}),
            ("max_length=1024 threads=16", {"max_length": 1024, "threads": 16}),
            ("max_length=8192 pad_to_max threads=16", {"max_length": 8192, "pad_to_max_length": True, "threads": 16}),
            ("batch_size=1 threads=16", {"batch_size": 1, "threads": 16}),
        ]
        tout = {}
        for titre, opts in variantes:
            try:
                tout[titre] = serie(titre, a.model_dir, a.device, a.repetitions, **opts)
            except Exception as e:
                print(f"    ECHEC: {type(e).__name__}: {e}", flush=True)
        print("\n=== recapitulatif (secondes, plus bas = mieux) ===", flush=True)
        entetes = [n for n, _, _ in CHARGES]
        print(f"{'variante':40s} " + " ".join(f"{h[:22]:>22s}" for h in entetes))
        for titre, res in tout.items():
            print(f"{titre:40s} " + " ".join(f"{res.get(h, float('nan')):22.2f}" for h in entetes))
        return

    serie("mesure", a.model_dir, a.device, a.repetitions,
          threads=a.threads, hint=a.hint, streams=a.streams, core_type=a.core_type,
          max_length=a.max_length, pad_to_max_length=a.pad_to_max_length,
          batch_size=a.batch_size)


if __name__ == "__main__":
    main()
