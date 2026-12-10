"""
Punto di ingresso unico: allenare, valutare e visualizzare i 15 modelli della tesi.

    python scripts/main.py list
    python scripts/main.py download-models                   # pesi dalla release GitHub
    python scripts/main.py evaluate metastgat_pro            # pesi pubblicati in models/
    python scripts/main.py evaluate study2 --quick           # un gruppo, protocollo ridotto
    python scripts/main.py train metastgat_pro               # allena e poi valuta
    python scripts/main.py demo metastgat_pro                # replay nel browser

I nomi accettati sono i model_id di `registry.py` oppure i gruppi study1,
study2, study3, baselines, all. Tutto gira in-process (si possono mettere
breakpoint in train.py/test.py). Gli output vanno in outputs/<model_id>/.
"""

import argparse
import contextlib
import functools
import gc
import http.server
import os
import shutil
import socketserver
import sys

_SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
_ROOT_DIR = os.path.dirname(_SCRIPTS_DIR)
sys.path.insert(0, _ROOT_DIR)
sys.path.insert(0, _SCRIPTS_DIR)

from registry import MODEL_GROUPS, MODEL_REGISTRY, is_trainable, model_args, resolve_models  # noqa: E402

TRAIN_CONFIGS = [
    "configs/config_4x4_100m_train1.json",
    "configs/config_4x4_100m_train2.json",
    "configs/config_4x4_100m_train3.json",
]
VALIDATION_CONFIGS = [
    "configs/config_4x4_100m_6k_flat.json",
    "configs/config_4x4_100m_6k_flat2.json",
    "configs/config_4x4_100m_6k_flat3.json",
]
# Le 7 config di generalizzazione (mai viste in training); ognuna ha 5 varianti
# di seed del traffico (suffisso "", 2, 3, 4, 5): i risultati della tesi sono
# la media sulle 5.
TEST_CONFIGS = [
    "config_4x4_100m_6k_peak",
    "config_4x4_200m_6k_flat",
    "config_4x4_200m_6k_peak",
    "config_5x5_100m_9.4k_flat",
    "config_5x5_100m_9.4k_peak",
    "config_6x6_100m_11.5k_flat",
    "config_6x6_100m_11.5k_peak",
]
SEED_SUFFIXES = ["", "2", "3", "4", "5"]
DEMO_CONFIG = "configs/config_4x4_100m_6k_peak.json"
WEIGHTS_URL = ("https://github.com/minatialessio01/TrafficSignalControl/"
               "releases/download/v1.0/models.zip")


def evaluation_configs(quick: bool) -> list:
    """Protocollo completo della tesi: 3 config di training + 7 di test x 5 seed
    (38 episodi). Con quick: solo le 7 config di test, seed base (7 episodi)."""
    if quick:
        return [f"configs/{c}.json" for c in TEST_CONFIGS]
    tests = [f"configs/{c}{s}.json" for c in TEST_CONFIGS for s in SEED_SUFFIXES]
    return TRAIN_CONFIGS + tests


def _call_with_argv(parse_fn, argv):
    old_argv = sys.argv
    sys.argv = argv
    try:
        return parse_fn()
    finally:
        sys.argv = old_argv


def _free_memory():
    import torch
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def checkpoint_for(model_id, weights_dir, outputs_dir, from_training):
    """Checkpoint da valutare: i pesi pubblicati (default) o quelli prodotti da
    `main.py train` in outputs/<model_id>/. None per le baseline."""
    if not is_trainable(model_id):
        return None
    if from_training:
        import test as test_mod
        path = test_mod._find_checkpoint(os.path.join(outputs_dir, model_id))
        if path is None:
            sys.exit(f"[ERRORE] Nessun checkpoint in {outputs_dir}/{model_id}: "
                     f"allena prima il modello con `main.py train {model_id}`.")
        return path
    path = os.path.join(weights_dir, f"{model_id}.weights.pt")
    if not os.path.exists(path):
        sys.exit(f"[ERRORE] Pesi non trovati: {path}\n"
                 f"         Scaricali con `./run.sh download-models` (Windows: .\\run.ps1 download-models).")
    return path


def evaluate_model(model_id, config, output_dir, checkpoint):
    import test as test_mod
    argv = ["test.py", "--config", config, *model_args(model_id),
            "--model-id", model_id, "--output-dir", output_dir]
    if checkpoint:
        argv += ["--checkpoint", checkpoint]
    args = _call_with_argv(test_mod.parse_args, argv)
    return test_mod.evaluate(args)


# ── Sottocomandi ─────────────────────────────────────────────────────────────

def cmd_list(_args):
    print("Modelli (model_id -> nome nella tesi):")
    for model_id, info in MODEL_REGISTRY.items():
        kind = "" if is_trainable(model_id) else "  [baseline, non allenata]"
        print(f"  {model_id:<26} {info['label']}{kind}")
    print("\nGruppi:")
    for group, members in MODEL_GROUPS.items():
        print(f"  {group:<10} {', '.join(members)}")


def cmd_evaluate(args):
    model_ids = resolve_models(args.models)
    configs = args.configs or evaluation_configs(args.quick)
    print(f"[Evaluate] {len(model_ids)} modelli x {len(configs)} config")
    for model_id in model_ids:
        checkpoint = checkpoint_for(model_id, args.weights_dir, args.outputs_dir, args.from_training)
        output_dir = os.path.join(args.outputs_dir, model_id)
        for config in configs:
            evaluate_model(model_id, config, output_dir, checkpoint)
        _free_memory()

    if len(model_ids) > 1 and not args.no_plots:
        import compare_models
        plots_dir = os.path.join(args.outputs_dir, "plots")
        _call_with_argv(compare_models.main, [
            "compare_models.py", "--results-dir", args.outputs_dir,
            "--model-ids", *model_ids, "--output-dir", plots_dir])


def cmd_train(args):
    import train as train_mod
    model_ids = resolve_models(args.models)
    skipped = [m for m in model_ids if not is_trainable(m)]
    if skipped:
        print(f"[Train] Baseline non allenabili, solo valutate: {', '.join(skipped)}")
    for model_id in model_ids:
        if not is_trainable(model_id):
            continue
        info = MODEL_REGISTRY[model_id]
        argv = ["train.py", "--config", *TRAIN_CONFIGS, *model_args(model_id),
                "--episodes", str(args.episodes),
                "--select-best-config", *VALIDATION_CONFIGS,
                "--no-soft-update",
                "--seed", str(info["seed"]),
                "--output-dir", os.path.join(args.outputs_dir, model_id)]
        train_args = _call_with_argv(train_mod.parse_args, argv)
        train_mod.run_training(train_args)
        _free_memory()

    if not args.no_evaluate:
        args.from_training = True
        cmd_evaluate(args)


def cmd_download_models(args):
    """Scarica dalla release GitHub lo zip con i pesi dei 13 modelli allenati
    e lo estrae in models/."""
    import io
    import urllib.request
    import zipfile
    print(f"[Download] {args.url}")
    with urllib.request.urlopen(args.url) as resp:
        data = resp.read()
    os.makedirs(args.weights_dir, exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        names = [n for n in zf.namelist() if n.endswith(".weights.pt")]
        for name in names:
            target = os.path.join(args.weights_dir, os.path.basename(name))
            with zf.open(name) as src, open(target, "wb") as dst:
                shutil.copyfileobj(src, dst)
    print(f"[Download] {len(names)} file di pesi in {args.weights_dir}/")


def cmd_demo(args):
    model_id = resolve_models([args.model])[0]
    checkpoint = checkpoint_for(model_id, args.weights_dir, args.outputs_dir, args.from_training)
    run_dir = os.path.join(args.outputs_dir, "demo", model_id)
    evaluate_model(model_id, args.config, run_dir, checkpoint)

    # Visualizzatore web di CityFlow (submodule) con la patch di tools/: carica
    # da solo roadnet.log e replay.log dalla propria cartella.
    viewer_dir = os.path.join(args.outputs_dir, "demo", "viewer")
    os.makedirs(viewer_dir, exist_ok=True)
    frontend = os.path.join(_ROOT_DIR, "CityFlow", "frontend")
    patch = os.path.join(_ROOT_DIR, "tools", "cityflow-viewer-patch")
    for name in ("Point.js", "style.css", "spinner.css"):
        shutil.copy(os.path.join(frontend, name), viewer_dir)
    for name in ("index.html", "script.js"):
        shutil.copy(os.path.join(patch, name), viewer_dir)
    shutil.copy(os.path.join(run_dir, "roadnet_log.json"), os.path.join(viewer_dir, "roadnet.log"))
    shutil.copy(os.path.join(run_dir, "replay.txt"), os.path.join(viewer_dir, "replay.log"))

    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=viewer_dir)
    socketserver.TCPServer.allow_reuse_address = True
    with socketserver.TCPServer(("0.0.0.0", args.port), handler) as httpd:
        print(f"\n[Demo] {MODEL_REGISTRY[model_id]['label']} su {os.path.basename(args.config)}")
        print(f"[Demo] Apri http://localhost:{args.port} nel browser (Ctrl+C per chiudere).")
        print("[Demo] Tasti: Spazio pausa, frecce su/giu' velocita', sinistra/destra passo.")
        with contextlib.suppress(KeyboardInterrupt):
            httpd.serve_forever()


# ── CLI ──────────────────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--outputs-dir", default="outputs",
                        help="Cartella degli output (default: outputs/)")
    common.add_argument("--weights-dir", default="models",
                        help="Cartella dei pesi pubblicati (default: models/)")
    common.add_argument("--from-training", action="store_true",
                        help="Usa i checkpoint allenati con `train` in outputs/<model_id>/ "
                             "invece dei pesi pubblicati")

    eval_opts = argparse.ArgumentParser(add_help=False)
    eval_opts.add_argument("--quick", action="store_true",
                           help="Solo le 7 config di test con il seed base (7 episodi per "
                                "modello) invece del protocollo completo (38)")
    eval_opts.add_argument("--configs", nargs="+", default=None,
                           help="Config CityFlow esplicite, al posto del protocollo")
    eval_opts.add_argument("--no-plots", action="store_true",
                           help="Non generare i grafici di confronto tra modelli")

    sub.add_parser("list", help="Elenca modelli e gruppi")

    p = sub.add_parser("download-models", help="Scarica i pesi dei modelli allenati in models/")
    p.add_argument("--url", default=WEIGHTS_URL)
    p.add_argument("--weights-dir", default="models")

    p = sub.add_parser("evaluate", parents=[common, eval_opts],
                       help="Valuta uno o piu' modelli")
    p.add_argument("models", nargs="+", help="model_id o gruppi (study1, study2, study3, all)")

    p = sub.add_parser("train", parents=[common, eval_opts],
                       help="Allena uno o piu' modelli (100 episodi), poi li valuta")
    p.add_argument("models", nargs="+", help="model_id o gruppi (study1, study2, study3, all)")
    p.add_argument("--episodes", type=int, default=100,
                   help="Episodi di training (default 100, come nella tesi)")
    p.add_argument("--no-evaluate", action="store_true",
                   help="Non valutare i modelli dopo il training")

    p = sub.add_parser("demo", parents=[common],
                       help="Simula un modello e mostra il replay nel browser")
    p.add_argument("model", help="model_id (es. metastgat_pro, maxpressure)")
    p.add_argument("--config", default=DEMO_CONFIG, help=f"Config da simulare (default {DEMO_CONFIG})")
    p.add_argument("--port", type=int, default=8080)

    return parser.parse_args()


def main():
    args = parse_args()
    try:
        {"list": cmd_list, "download-models": cmd_download_models, "evaluate": cmd_evaluate,
         "train": cmd_train, "demo": cmd_demo}[args.command](args)
    except ValueError as e:
        sys.exit(f"[ERRORE] {e}")


if __name__ == "__main__":
    main()
