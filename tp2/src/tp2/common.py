"""Constantes, sementes, localização de arquivos e registro de versões."""
import glob, json, os, platform, random
import numpy as np

SEEDS = (42, 43, 44)          # >= 3 sementes (enunciado TP2)
SPLIT_SEED = 2026             # semente da partição (fixa; partição é salva em CSV e nunca recalculada)
MODALITY = "T1wCE"            # sequência do baseline do TP1 (GLCM) — o baseline é retreinado só com ela, como no TP1
SEQUENCES = ("FLAIR", "T1w", "T1wCE", "T2w")   # TODAS as sequências do treino oficial entram nos modelos profundos
N_SLICES = None               # None = TODOS os cortes axiais com tecido (sem subamostragem)
Z_FRAC = (0.0, 1.0)           # só usado se N_SLICES for inteiro
CH_OFFSET = 2                 # 2,5D: canais = cortes (s-2, s, s+2) = +-2 mm no volume de 1 mm
IMG_SIZE = int(os.environ.get("TP2_IMG", 168))   # resolução de entrada (reduzir resolução é permitido; 168 = múltiplo de 14, serve ao DINOv2)
NET_SIZE = int(os.environ.get("TP2_NET", 112))   # resolução de ENTRADA DA REDE (reduz custo; as imagens em cache ficam em IMG_SIZE). Múltiplo de 14 e 16.
TARGET_SPACING = 1.0          # mm, reamostragem isotrópica
SPLIT_FRACS = (0.70, 0.15, 0.15)   # treino / validação / teste
# Protocolo único (sem perfis reduzidos): todos os pacientes, todas as sementes, todos os cortes com tecido a cada época.
EPOCHS = int(os.environ.get("TP2_EPOCHS", 6))   # máx. de épocas (reduzir épocas é permitido pelo enunciado, desde que declarado)
SPP = None                    # None = todos os cortes de cada paciente a cada época

def set_seed(seed: int):
    random.seed(seed); np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:
        pass

def _walk_find(root, target, max_depth=6, skip=("competitions",)):
    """Busca limitada em profundidade; pula a pasta da competição (milhares de DICOM)."""
    if not os.path.isdir(root):
        return None
    root = root.rstrip("/"); base = root.count("/")
    for dp, dn, fn in os.walk(root):
        if dp.count("/") - base >= max_depth:
            dn[:] = []
        dn[:] = [d for d in dn if d not in skip]
        if target in fn:
            return os.path.join(dp, target)
    return None


def find_dir(cands):
    for c in cands:
        if c and os.path.isdir(c):
            return c
    return None

def find_data_dir():
    return find_dir([
        os.environ.get("RSNA_DATA_DIR"),
        "/kaggle/input/competitions/rsna-miccai-brain-tumor-radiogenomic-classification",
        "/kaggle/input/rsna-miccai-brain-tumor-radiogenomic-classification",
        "data/rsna-miccai-brain-tumor-radiogenomic-classification",
    ])

def find_file(name, required=True, extra_dirs=()):
    dirs = list(extra_dirs) + [".", "outputs_tp2", "data", "outputs_marco3_g3", "outputs_marco2_g3"]
    for d in dirs:
        p = os.path.join(d, name)
        if os.path.isfile(p):
            return p
    hit = _walk_find("/kaggle/input", name)
    if hit:
        return hit
    if required:
        raise FileNotFoundError(f"'{name}' não encontrado.")
    return None

def env_versions():
    v = {"python": platform.python_version(), "platform": platform.platform(), "epochs": EPOCHS, "slices_per_patient": SPP}
    for m in ["numpy", "pandas", "scipy", "sklearn", "skimage", "pydicom", "torch", "torchvision", "timm"]:
        try:
            mod = __import__(m); v[m] = getattr(mod, "__version__", "?")
        except ImportError:
            v[m] = None
    try:
        import torch
        v["cuda"] = torch.version.cuda
        v["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except ImportError:
        pass
    return v

def save_json(obj, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, default=str)


def find_cache(out="outputs_tp2"):
    import glob as g
    if os.path.isfile(os.path.join(out, "cache", "meta_cache.csv")):
        return os.path.join(out, "cache")
    hit = _walk_find("/kaggle/input", "meta_cache.csv")
    if hit:
        return os.path.dirname(hit)
    raise FileNotFoundError("cache não encontrado: rode tp2_00 ou adicione sua saída como Input.")


def find_caches(out="outputs_tp2"):
    """Devolve {sequência: pasta do cache}. Procura em `out` e em todos os Inputs do Kaggle (cada execução do nb 00 pode
    ter gerado uma ou mais sequências); pastas: cache_<SEQ>/ com meta_cache.csv."""
    import pandas as pd
    found = {}
    roots = [out]
    if os.path.isdir("/kaggle/input"):
        roots.append("/kaggle/input")
    for r in roots:
        for dp, dn, fn in os.walk(r):
            dn[:] = [d for d in dn if d != "competitions"]
            if "meta_cache.csv" in fn:
                seq = os.path.basename(dp).replace("cache_", "", 1)
                if seq in SEQUENCES and seq not in found:
                    found[seq] = dp
    if not found:
        raise FileNotFoundError("nenhum cache encontrado: rode tp2_00 ou adicione sua saída como Input.")
    return found


def load_runs(runs_dir, seqs="all", **kw):
    """Lê pred__*.csv. Execuções antigas (sem coluna `seqs`) eram só T1wCE. Filtra por `seqs` (None = tudo)."""
    import glob as g, pandas as pd
    R = pd.concat([pd.read_csv(f, **kw) for f in sorted(g.glob(os.path.join(runs_dir, "pred__*.csv")))])
    if "seqs" not in R: R["seqs"] = "T1wCE"
    R["seqs"] = R["seqs"].fillna("T1wCE")
    R.loc[R["regime"] == "classical", "seqs"] = "all"      # baselines do TP1 (GLCM usa T1wCE, como no TP1): sempre incluídos
    return R if seqs is None else R[R.seqs == seqs].copy()


def load_splits(path):
    import pandas as pd
    sp = pd.read_csv(path, dtype={"patient_id": str})
    return sp, {s: sp[sp["split"] == s].reset_index(drop=True) for s in ("train", "val", "test")}


def import_previous(out="outputs_tp2"):
    """No Kaggle, a saída de cada notebook anterior chega como Input em pastas separadas. Copia runs/, weights/ e tables/
    desses Inputs para `out` (sem sobrescrever), para que retomada, seleção e estatística enxerguem tudo."""
    import shutil
    if not os.path.isdir("/kaggle/input"):
        return
    n = 0
    for root, dirs, files in os.walk("/kaggle/input"):
        dirs[:] = [d for d in dirs if d != "competitions"]
        if os.path.basename(root) in ("runs", "weights", "tables"):
            dst = os.path.join(out, os.path.basename(root)); os.makedirs(dst, exist_ok=True)
            for f in files:
                if not os.path.exists(os.path.join(dst, f)):
                    shutil.copy2(os.path.join(root, f), os.path.join(dst, f)); n += 1
    print(f"import_previous: {n} arquivos copiados de saídas anteriores")
