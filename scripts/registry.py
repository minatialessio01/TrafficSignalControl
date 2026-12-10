"""
Registro dei 15 modelli confrontati nella tesi, con i parametri esatti dei run
che hanno prodotto i risultati del Cap.4 (ricavati dai rispettivi
training_config.json).

Ogni modello allenabile usa l'aggiornamento "hard" del target network
(--no-soft-update), 100 episodi, le 3 config di training cicliche e le 3 di
validazione per la selezione finale: sono parte del protocollo comune, non di
un singolo modello, e vengono aggiunti da main.py.
"""

# Campi:
#   model:             classe di rete (MetaSTGAT / MetaSTGNN / MetaSTSONAR) o baseline
#   ablation:          preset di train.py/test.py (None per le baseline)
#   alpha:             peso del termine anti-starvation nella ricompensa
#   soft_wait_scale:   wait_vec = tanh(wait/300) invece del clip a 100s
#   num_layers:        layer del modulo spaziale (GAT/GCN)
#   sonar_recurrences: ricorrenze L di SONAR
#   seed:              seed del training originale
#   label:             nome usato nella tesi
MODEL_REGISTRY = {
    # ── Studio 1: peso della ricompensa sul caso peggiore ──────────────────
    "metastgat_pro": dict(
        model="MetaSTGAT", ablation="pro", alpha=0.08, soft_wait_scale=True,
        num_layers=1, sonar_recurrences=2, seed=7,
        label="MetaSTGAT-Pro (α=0.08)"),
    "metastgat_pro_alpha0.04": dict(
        model="MetaSTGAT", ablation="pro", alpha=0.04, soft_wait_scale=True,
        num_layers=1, sonar_recurrences=2, seed=7,
        label="MetaSTGAT-Pro (α=0.04)"),
    "metastgat_pro_alpha0.00": dict(
        model="MetaSTGAT", ablation="pro", alpha=0.0, soft_wait_scale=True,
        num_layers=1, sonar_recurrences=2, seed=7,
        label="MetaSTGAT-Pro (α=0.00)"),

    # ── Studio 2: ablazione delle modifiche rispetto al paper ──────────────
    "ablation_paper": dict(
        model="MetaSTGAT", ablation="paper", alpha=0.5, soft_wait_scale=False,
        num_layers=1, sonar_recurrences=2, seed=42,
        label="MetaSTGAT (paper)"),
    "ablation_environment": dict(
        model="MetaSTGAT", ablation="environment", alpha=0.5, soft_wait_scale=False,
        num_layers=1, sonar_recurrences=2, seed=42,
        label="MetaSTGAT (environment)"),
    "ablation_temporal": dict(
        model="MetaSTGAT", ablation="temporal", alpha=0.08, soft_wait_scale=True,
        num_layers=1, sonar_recurrences=2, seed=42,
        label="MetaSTGAT (temporal)"),
    "ablation_single_dqn": dict(
        model="MetaSTGAT", ablation="single_dqn", alpha=0.08, soft_wait_scale=True,
        num_layers=1, sonar_recurrences=2, seed=42,
        label="MetaSTGAT (single_dqn)"),
    "ablation_vanilla_buffer": dict(
        model="MetaSTGAT", ablation="vanilla_buffer", alpha=0.08, soft_wait_scale=True,
        num_layers=1, sonar_recurrences=2, seed=42,
        label="MetaSTGAT (vanilla_buffer)"),

    # ── Studio 3: meccanismo di comunicazione spaziale ─────────────────────
    "metastgat_2l": dict(
        model="MetaSTGAT", ablation="pro", alpha=0.08, soft_wait_scale=True,
        num_layers=2, sonar_recurrences=2, seed=42,
        label="MetaSTGAT 2L"),
    "metastgcn_1l": dict(
        model="MetaSTGNN", ablation="pro", alpha=0.08, soft_wait_scale=True,
        num_layers=1, sonar_recurrences=2, seed=42,
        label="MetaSTGCN 1L"),
    "metastgcn_2l": dict(
        model="MetaSTGNN", ablation="pro", alpha=0.08, soft_wait_scale=True,
        num_layers=2, sonar_recurrences=2, seed=42,
        label="MetaSTGCN 2L"),
    "metastsonar_l2": dict(
        model="MetaSTSONAR", ablation="pro", alpha=0.08, soft_wait_scale=True,
        num_layers=1, sonar_recurrences=2, seed=42,
        label="MetaSTSONAR L=2"),
    "metastsonar_l4": dict(
        model="MetaSTSONAR", ablation="pro", alpha=0.08, soft_wait_scale=True,
        num_layers=1, sonar_recurrences=4, seed=42,
        label="MetaSTSONAR L=4"),

    # ── Baseline non allenate ──────────────────────────────────────────────
    "fixedtime": dict(model="FixedTime", ablation=None, label="Fixed-Time"),
    "maxpressure": dict(model="MaxPressure", ablation=None, label="Max-Pressure"),
}

BASELINES = ["fixedtime", "maxpressure"]

MODEL_GROUPS = {
    "study1": ["metastgat_pro", "metastgat_pro_alpha0.04", "metastgat_pro_alpha0.00"] + BASELINES,
    "study2": ["metastgat_pro", "ablation_paper", "ablation_environment", "ablation_temporal",
               "ablation_single_dqn", "ablation_vanilla_buffer"] + BASELINES,
    "study3": ["metastgat_pro", "metastgat_2l", "metastgcn_1l", "metastgcn_2l",
               "metastsonar_l2", "metastsonar_l4"] + BASELINES,
    "baselines": BASELINES,
    "all": list(MODEL_REGISTRY),
}

# Cartella dei risultati della tesi da cui provengono i pesi pubblicati
# (usato solo da scripts/export_weights.py): nome della cartella in results/
# e checkpoint effettivamente usato per i test del Cap.4.
THESIS_CHECKPOINTS = {
    "metastgat_pro":           "pro_0.08_no_soft/selected_model.pth",
    "metastgat_pro_alpha0.04": "pro_0.04_no_soft/selected_model.pth",
    "metastgat_pro_alpha0.00": "pro_0.00_no_soft/selected_model.pth",
    "ablation_paper":          "ablation_paper/selected_model.pth",
    "ablation_environment":    "ablation_environment_no_soft/selected_model.pth",
    "ablation_temporal":       "ablation_temporal_no_soft/selected_model.pth",
    "ablation_single_dqn":     "ablation_single_dqn_no_soft/selected_model.pth",
    "ablation_vanilla_buffer": "ablation_vanilla_buffer/selected_model.pth",
    "metastgat_2l":            "pro_2l_no_soft/selected_model.pth",
    "metastgcn_1l":            "metastgcn_1l_pro_0.08_no_soft/final_model.pth",
    "metastgcn_2l":            "metastgcn_2l_pro_0.08_no_soft/final_model.pth",
    "metastsonar_l2":          "metastsonar_l2_pro_0.08_no_soft/final_model.pth",
    "metastsonar_l4":          "metastsonar_l4_pro_0.08_no_soft/final_model.pth",
}


def is_trainable(model_id: str) -> bool:
    return MODEL_REGISTRY[model_id]["ablation"] is not None


def resolve_models(names):
    """Espande nomi di modelli e di gruppi (study1, all, ...) in una lista
    ordinata e senza duplicati di model_id. Solleva ValueError su nomi ignoti."""
    resolved = []
    for name in names:
        if name in MODEL_GROUPS:
            candidates = MODEL_GROUPS[name]
        elif name in MODEL_REGISTRY:
            candidates = [name]
        else:
            valid = ", ".join(list(MODEL_GROUPS) + list(MODEL_REGISTRY))
            raise ValueError(f"Modello o gruppo sconosciuto: '{name}'. Validi: {valid}")
        for model_id in candidates:
            if model_id not in resolved:
                resolved.append(model_id)
    return resolved


def model_args(model_id: str) -> list:
    """Argomenti da riga di comando che definiscono il modello, comuni a
    train.py e test.py (devono coincidere tra training e valutazione)."""
    info = MODEL_REGISTRY[model_id]
    args = ["--model", info["model"]]
    if info["ablation"] is None:
        return args
    args += ["--ablation", info["ablation"],
             "--alpha", str(info["alpha"]),
             "--num-layers", str(info["num_layers"]),
             "--sonar-recurrences", str(info["sonar_recurrences"])]
    if info["soft_wait_scale"]:
        args.append("--soft-wait-scale")
    return args
