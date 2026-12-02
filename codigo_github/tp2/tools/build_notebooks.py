"""Gera os notebooks tp2_00..06 (JSON nbformat 4, sem depender de nbformat)."""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, "..", "notebooks")
os.makedirs(OUT, exist_ok=True)

HEADER = '''import os, sys, glob, json
def _walk_find(root, target, max_depth=6, skip=("competitions",)):
    """Busca rápida e limitada em profundidade (não varre a pasta da competição, que tem milhares de DICOM)."""
    root = root.rstrip("/"); base = root.count("/")
    for dp, dn, fn in os.walk(root):
        if dp.count("/") - base >= max_depth:
            dn[:] = []
        dn[:] = [d for d in dn if d not in skip]
        if target in fn:
            return os.path.join(dp, target)
    return None
def _find_src():
    for p in ["src", "../src", "tp2/src", "/kaggle/working/tp2/src"]:
        if os.path.isfile(os.path.join(p, "tp2", "__init__.py")):
            return os.path.abspath(p)
    if os.path.isdir("/kaggle/input"):                       # busca rápida: ignora a pasta da competição (milhares de DICOM)
        base = "/kaggle/input".count(os.sep)
        for root, dirs, files in os.walk("/kaggle/input"):
            dirs[:] = [d for d in dirs if d != "competitions"]
            if root.count(os.sep) - base > 7:
                dirs[:] = []
            if os.path.basename(root) == "tp2" and "__init__.py" in files:
                return os.path.dirname(root)
    repo = os.environ.get("TP2_REPO")                         # alternativa: clonar o repositório (internet ligada)
    if repo:
        os.system(f"git clone --depth 1 {repo} /kaggle/working/tp2_repo")
        for p in glob.glob("/kaggle/working/tp2_repo/**/src", recursive=True):
            if os.path.isfile(os.path.join(p, "tp2", "__init__.py")):
                return p
    print("conteúdo de /kaggle/input:", os.listdir("/kaggle/input") if os.path.isdir("/kaggle/input") else "não existe")
    raise FileNotFoundError("pacote tp2 não encontrado. Anexe o dataset com a pasta tp2 em 'Add Input' (ele deve aparecer em /kaggle/input) "
                            "ou defina os.environ['TP2_REPO'] com a URL do repositório no GitHub.")
sys.path.insert(0, _find_src())
import numpy as np, pandas as pd, matplotlib
import matplotlib.pyplot as plt
from tp2 import common as C
OUT = os.environ.get("TP2_OUT", "outputs_tp2")
for d in ["runs", "weights", "tables", "figures"]:
    os.makedirs(f"{OUT}/{d}", exist_ok=True)
C.import_previous(OUT)
print(json.dumps(C.env_versions(), indent=1))'''

def nb(cells):
    out = []
    for kind, src in cells:
        c = {"cell_type": kind, "metadata": {}, "source": src.strip("\n").splitlines(True)}
        if kind == "code":
            c.update(execution_count=None, outputs=[])
        out.append(c)
    return {"cells": out, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}

def save(name, cells):
    with open(os.path.join(OUT, name), "w") as f:
        json.dump(nb(cells), f, ensure_ascii=False, indent=1)

M, K = "markdown", "code"

# ============================================================ 00
save("tp2_00_data_cache_split.ipynb", [
(M, """# TP2 · 00 — Cache de volumes canônicos (4 sequências) e partição congelada
Lê os DICOM **completos** do treino oficial, nas **4 sequências** (FLAIR, T1w, T1wCE, T2w), reorienta cada série para o espaço do paciente (LPS), reamostra para 1 mm,
guarda **todos** os cortes de cada paciente e sequência (nenhum paciente, exame ou corte é excluído; só arquivos corrompidos, listados em `falhas_cache_<SEQ>.csv`)
e salva em `outputs_tp2/cache_<SEQ>/`. Em seguida cria (ou **reutiliza**) a partição treino/validação/teste por paciente, estratificada por rótulo × plano de aquisição, e a salva em CSV (nunca recalculada).
`LIMIT` deve ficar `None` nos resultados reportados (amostra reduzida = resultado ausente, §2 do TP2).
**Reduções usadas (todas permitidas pelo enunciado):** resolução no plano (campo de visão inteiro redimensionado para `C.IMG_SIZE` × `C.IMG_SIZE`) e conversão de formato (DICOM → `.npz` uint8).
**Execução em partes:** se o tempo ou o espaço de saída do Kaggle não bastar, rode este notebook mais de uma vez mudando só `SEQS` (ex.: `["T1wCE","FLAIR"]` e depois `["T1w","T2w"]`); os caches de cada execução são encontrados juntos por `C.find_caches`."""),
(K, HEADER),
(K, """from tp2.data import build_cache, make_split, get_volume
LIMIT = None            # None = treino oficial completo. NÃO reportar resultados com LIMIT != None.
SEQS = list(C.SEQUENCES)   # ["FLAIR", "T1w", "T1wCE", "T2w"]; use 2 por execução se necessário
N_JOBS = os.cpu_count() or 2     # usa todos os núcleos disponíveis
DATA = C.find_data_dir(); assert DATA, "defina RSNA_DATA_DIR ou anexe a competição no Kaggle"
METAS = {}
for seq in SEQS:
    CACHE = f"{OUT}/cache_{seq}"; meta_p = f"{CACHE}/meta_cache.csv"
    if os.path.isfile(meta_p) and LIMIT is None:
        meta = pd.read_csv(meta_p, dtype={"patient_id": str}); print(seq, "cache já existe:", len(meta))
    else:
        meta = build_cache(DATA, CACHE, n_jobs=N_JOBS, limit=LIMIT, modality=seq)
    METAS[seq] = meta
    print(seq, "ok:", int(meta.ok.sum()), "falhas:", int((~meta.ok).sum()))
    meta[~meta.ok][["patient_id", "error"]].to_csv(f"{OUT}/tables/falhas_cache_{seq}.csv", index=False)   # falhas são documentadas, não escondidas
pd.concat(METAS.values()).groupby("seq").plane.value_counts().unstack(fill_value=0)"""),
(K, """split_p = C.find_file("particao_tp2_congelada.csv", required=False, extra_dirs=[OUT])
if split_p:                                           # reutiliza SEMPRE a partição publicada (a mesma já usada nos marcos anteriores)
    split = pd.read_csv(split_p, dtype={"patient_id": str}); print("partição existente reutilizada:", split_p)
else:
    assert "T1wCE" in METAS, "a partição é estratificada pelo plano da T1wCE: inclua T1wCE em SEQS ou forneça particao_tp2_congelada.csv"
    split = make_split(METAS["T1wCE"]); split.to_csv(f"{OUT}/particao_tp2_congelada.csv", index=False)
    print("partição nova salva (publicar no repositório!)")
tab = split.assign(axial=(split.plane == "axial")).groupby("split").agg(n=("label", "size"), pos=("label", "sum"), axiais=("axial", "sum"))
tab["prop_pos"] = tab.pos / tab.n; tab.to_csv(f"{OUT}/tables/tabela_particao.csv"); tab"""),
(K, """# Contagens para o artigo (§2: declarar pacientes, exames e imagens) e lista de arquivos excluídos
rows = []
for seq, meta in METAS.items():
    rows.append({"sequencia": seq, "pacientes": len(meta), "exames_validos": int(meta.ok.sum()), "exames_excluidos_corrompidos": int((~meta.ok).sum()),
                 "imagens_DICOM_originais": int(meta.n_dicom.sum()), "imagens_usadas_cache": int(meta.n_slices.fillna(0).sum()),
                 "ids_excluidos": " ".join(meta[~meta.ok].patient_id.tolist())})
cont = pd.DataFrame(rows); cont.to_csv(f"{OUT}/tables/contagens_dados.csv", index=False); print(cont.drop(columns="ids_excluidos").to_string(index=False))
cp = []
for seq, meta in METAS.items():
    m2 = meta.merge(split[["patient_id", "split"]], on="patient_id", how="left")
    cp.append(m2[m2.ok].groupby("split").agg(pacientes=("patient_id", "size"), imagens=("n_slices", "sum")).assign(sequencia=seq).reset_index())
pd.concat(cp).to_csv(f"{OUT}/tables/contagens_por_conjunto.csv", index=False)
print("excluídos por sequência (listar no artigo):", {s: m[~m.ok].patient_id.tolist() for s, m in METAS.items()})"""),
(K, """# Checagem visual da canonicalização: um paciente por plano de aquisição (corte central) — todos devem aparecer como cortes axiais comparáveis
S0 = "T1wCE" if "T1wCE" in METAS else list(METAS)[0]; meta0 = METAS[S0]
fig, ax = plt.subplots(1, 3, figsize=(9, 3.2))
for a, pl in zip(ax, ["axial", "coronal", "sagittal"]):
    r = meta0[(meta0.ok) & (meta0.plane == pl)]
    if len(r):
        v = get_volume(f"{OUT}/cache_{S0}", r.iloc[0].patient_id); a.imshow(v[len(v)//2], cmap="gray"); a.set_title(f"adquirido: {pl}")
    a.axis("off")
plt.tight_layout(); plt.savefig(f"{OUT}/figures/canonicalizacao.png", dpi=150); plt.show()
# as 4 sequências de um mesmo paciente (corte central)
pid = split.patient_id.iloc[0]
fig, ax = plt.subplots(1, len(METAS), figsize=(3 * len(METAS), 3))
for a, seq in zip(np.atleast_1d(ax), METAS):
    try: v = get_volume(f"{OUT}/cache_{seq}", pid); a.imshow(v[len(v)//2], cmap="gray")
    except Exception: pass
    a.set_title(seq); a.axis("off")
plt.tight_layout(); plt.savefig(f"{OUT}/figures/sequencias_exemplo.png", dpi=150); plt.show()"""),
(K, """# VERIFICAÇÃO impressa no log (não depende da pré-visualização do Kaggle): o que foi salvo e quanto pesa
tot = 0
for sub in [f"cache_{s}" for s in SEQS] + ["tables", "figures"]:
    fs = [f for f in os.listdir(f"{OUT}/{sub}")]; sz = sum(os.path.getsize(f"{OUT}/{sub}/{f}") for f in fs); tot += sz
    print(f"{OUT}/{sub}: {len(fs)} arquivos, {sz/1e6:.1f} MB")
print("raiz:", [f for f in os.listdir(OUT) if os.path.isfile(f"{OUT}/{f}")], f"| total ~{tot/1e9:.2f} GB (limite de saída do Kaggle ~20 GB)")"""),
])

# ============================================================ 01
save("tp2_01_tp1_baseline_retrain.ipynb", [
(M, """# TP2 · 01 — Baselines do TP1 retreinados no treino completo
Reaplica (i) o baseline trivial (`DummyClassifier(prior)`) e (ii) o melhor pipeline clássico do TP1 (**GLCM + Regressão Logística**)
ao **treino completo** e os avalia na **mesma partição** dos modelos profundos. O hiperparâmetro `C` é escolhido por CV interna
agrupada por paciente **dentro do treino**; o limiar vem da validação. *Adaptação:* o TP1 extraía GLCM do corte central do exame
original; aqui o descritor (mesma função, 12 atributos) é computado em todos os cortes canônicos e promediado por paciente."""),
(K, HEADER),
(K, """from skimage.feature import graycomatrix, graycoprops
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GridSearchCV, GroupKFold
from tp2.stats import choose_threshold, metrics
from tp2.data import load_volumes

GLCM_PROPS = ["contrast", "dissimilarity", "homogeneity", "energy", "correlation", "ASM"]
GLCM_ANGLES = [0, np.pi/4, np.pi/2, 3*np.pi/4]; N_GRAY = 32; DIST = 1
def extract_glcm_features(img01):                      # idêntica à do TP1 (Marco 3)
    u = (img01 * (N_GRAY - 1)).astype(np.uint8)
    g = graycomatrix(u, distances=[DIST], angles=GLCM_ANGLES, levels=N_GRAY, symmetric=True, normed=True)
    f = []
    for p in GLCM_PROPS:
        v = graycoprops(g, p)[0]; f += [np.mean(v), np.std(v)]
    return f
CACHES = C.find_caches(OUT)
split, splits = C.load_splits(C.find_file("particao_tp2_congelada.csv", extra_dirs=[OUT]))
vols = {k.split("|")[0]: v for k, v in load_volumes(CACHES, split.patient_id, seqs=["T1wCE"]).items()}   # baseline do TP1 = T1wCE
feat_p = f"{OUT}/tables/features_glcm_tp2.csv"
if os.path.isfile(feat_p):
    X = pd.read_csv(feat_p, dtype={"patient_id": str}).set_index("patient_id")
else:
    X = pd.DataFrame({p: np.mean([extract_glcm_features(s / 255.0) for s in v], axis=0) for p, v in vols.items()}).T
    X.columns = [f"glcm_{p}_{s}" for p in GLCM_PROPS for s in ("mean", "std")]
    X.index.name = "patient_id"; X.to_csv(feat_p)
X = X.loc[split.patient_id]; print(X.shape)"""),
(K, """def get(s): d = splits[s]; return X.loc[d.patient_id].values, d.label.values, d.patient_id.values
Xtr, ytr, gtr = get("train")
rows = []
# --- baseline trivial
dm = DummyClassifier(strategy="prior").fit(Xtr, ytr)
# --- GLCM + LogReg, C por CV interna agrupada no TREINO
pipe = Pipeline([("sc", StandardScaler()), ("lr", LogisticRegression(max_iter=2000, class_weight="balanced"))])
gs = GridSearchCV(pipe, {"lr__C": [0.01, 0.1, 1, 10]}, scoring="roc_auc", cv=GroupKFold(5)).fit(Xtr, ytr, groups=gtr)
print("C escolhido (CV interna, treino):", gs.best_params_)
for name, mdl in [("tp1_trivial", dm), ("tp1_glcm_logreg", gs.best_estimator_)]:
    P = {s: pd.DataFrame({"patient_id": get(s)[2], "prob": mdl.predict_proba(get(s)[0])[:, 1], "label": get(s)[1]}) for s in splits}
    thr = choose_threshold(P["val"].label.values, P["val"].prob.values)
    out = pd.concat([P[s].assign(split=s) for s in P]).assign(run_id=name + "__s42", thr_val=thr, best_epoch=-1, model=name,
                                                              regime="classical", strategy="-", aug="none", channels="-", seqs="T1wCE", seed=42)
    out.to_csv(f"{OUT}/runs/pred__{name}__s42.csv", index=False)
    rows.append({"modelo": name, **{f"val_{k}": v for k, v in metrics(P['val'].label, P['val'].prob, thr).items() if k in ('auc','bal_acc')}})
pd.DataFrame(rows)    # (teste só é lido no tp2_05)"""),
])

# ============================================================ 02
save("tp2_02_transfer_main.ipynb", [
(M, """# TP2 · 02 — Transferência: linear probe × fine-tuning, CNN × ViT × DINOv2
Para cada modelo (ResNet-50, ConvNeXt-T, ViT-S, DINOv2-S e o modelo médico RadImageNet-ResNet50): (a) **backbone congelado + camada linear** e (b) **fine-tuning completo** (cosseno + warmup, aug `geom`, 2,5D). Entrada: **todas as 4 sequências** (cada corte de cada sequência é uma amostra; a predição do paciente é a média de todos os cortes de todas as sequências).
3 sementes. Época e limiar são escolhidos **só na validação**; este notebook imprime **apenas AUC de validação**
(o teste só é aberto em `tp2_05`). Rode primeiro com `SMOKE=True` para checar o pipeline (saída separada, nunca reportar)."""),
(K, HEADER),
(K, """import torch
from tp2.models import RunCfg, run_experiment, MODEL_REGISTRY
from tp2.data import load_volumes
true, false = True, False      # tolera 'true'/'false' em minúsculas
SMOKE = False    # True = depuração (1 época, poucos pacientes, pasta separada; NUNCA reportar)
REGIMES = ["linear_probe"]     # marco de 25/11 (modelos congelados). Para a etapa completa: ["linear_probe", "finetune"]
MODELS = ["resnet50", "convnext_tiny", "vit_small", "dinov2_small"]
# --- Modelo médico (§3: obrigatório se compatível com a modalidade). RadImageNet (Mei et al., 2022; MIT): CT, RM e US, 11 anatomias.
# Pesos: (a) arquivo oficial do GitHub BMEII-AI/RadImageNet (Google Drive; anexe como Input) ou (b) espelho de terceiros no Hugging Face
# (Lab-Rasool/RadImageNet, ResNet50.pt). A origem usada é impressa no log e deve ser declarada no artigo.
USE_MEDICAL = True
MED = os.environ.get("RADIMAGENET_WEIGHTS") or C.find_file("ResNet50.pt", required=False) or C.find_file("RadImageNet-ResNet50_notop.pt", required=False)
if USE_MEDICAL and not MED:
    try:
        from huggingface_hub import hf_hub_download
        MED = hf_hub_download("Lab-Rasool/RadImageNet", "ResNet50.pt"); print("pesos: espelho de terceiros (Hugging Face Lab-Rasool/RadImageNet)")
    except Exception as e:
        print("RadImageNet indisponível:", type(e).__name__, e, "-> modelo médico NÃO será avaliado (declarar no artigo)")
if USE_MEDICAL and MED:
    os.environ["RADIMAGENET_WEIGHTS"] = MED; MODELS.append("radimagenet_resnet50"); print("pesos médicos:", MED)
BASE_LR = {"resnet50": 1e-4, "convnext_tiny": 1e-4, "vit_small": 5e-5, "dinov2_small": 2e-5, "radimagenet_resnet50": 1e-4}
CACHES = C.find_caches(OUT); print("sequências no cache:", sorted(CACHES))
split, splits = C.load_splits(C.find_file("particao_tp2_congelada.csv", extra_dirs=[OUT]))
assert set(CACHES) == set(C.SEQUENCES), "faltam sequências no cache: rode o tp2_00 para as 4 sequências (todos os dados)"
if SMOKE:
    splits = {s: d.groupby("label").head(12).reset_index(drop=True) for s, d in splits.items()}
    RUNS = f"{OUT}/runs_smoke"; EPOCHS = 1
else:
    RUNS = f"{OUT}/runs"; EPOCHS = C.EPOCHS     # protocolo único: 12 épocas máx., todos os cortes por paciente por época
vols = load_volumes(CACHES, pd.concat(splits.values()).patient_id)
print(len(vols), "séries (paciente x sequência) carregadas;", sum(v.shape[0] for v in vols.values()), "imagens; GPU:", torch.cuda.is_available())"""),
(K, """for m in MODELS:
    for seed in C.SEEDS:
        for regime in REGIMES:
            cfg = RunCfg(model=m, regime=regime, strategy="cosine", aug="geom" if regime == "finetune" else "none",
                         channels="25d", epochs=EPOCHS, slices_per_patient=C.SPP, base_lr=BASE_LR[m], seed=seed)
            run_experiment(cfg, vols, splits, RUNS, weights_dir=f"{OUT}/weights" if not SMOKE else None)"""),
(K, """from tp2.stats import safe_auc
R = C.load_runs(RUNS, seqs="all")
V = R[R.split == "val"]
tab = V.groupby(["model", "regime", "strategy", "aug", "channels", "seed"]).apply(lambda d: safe_auc(d.label, d.prob)).rename("val_auc").reset_index()
sel = tab.groupby(["model", "regime"]).val_auc.agg(["mean", "std"]).round(3); print(sel)
kinds = lambda ft_, k: [m for m in ft_.index if MODEL_REGISTRY[m][1] == k]
ft = sel.xs("finetune", level="regime") if (not SMOKE and "finetune" in sel.index.get_level_values("regime")) else None
if ft is None or not kinds(ft, "cnn") or not kinds(ft, "vit"):
    print("Seleção de modelos adiada: ainda faltam resultados de ajuste fino de pelo menos uma CNN e um ViT (ou é smoke). "
          "Normal nos notebooks parciais (A/B); a seleção é feita no tp2_02_FT_SEL com tudo anexado.")
else:
    best_cnn = ft.loc[kinds(ft, "cnn"), "mean"].idxmax()     # critério: AUC médio de VALIDAÇÃO
    best_vit = ft.loc[kinds(ft, "vit"), "mean"].idxmax()
    best_overall = ft.loc[kinds(ft, "cnn") + kinds(ft, "vit"), "mean"].idxmax()   # melhor modelo GERAL (não médico): base das ablações e do contraste com o médico
    json.dump({"best_cnn": best_cnn, "best_vit": best_vit, "best_overall": best_overall, "models": MODELS,
               "criterio": "maior AUC médio de validação (fine-tuning cosseno+geom, 3 sementes)"},
              open(f"{OUT}/selecao_modelos.json", "w"), indent=2); print("melhor CNN:", best_cnn, "| melhor ViT:", best_vit, "| melhor geral:", best_overall)
sel.to_csv(f"{OUT}/tables/val_auc_principal.csv")"""),
(K, """# VERIFICAÇÃO impressa no log (não depende da pré-visualização do Kaggle)
for sub in ["runs_smoke" if SMOKE else "runs", "weights", "tables"]:
    p = f"{OUT}/{sub}"
    fs = os.listdir(p) if os.path.isdir(p) else []
    print(f"{p}: {len(fs)} arquivos, {sum(os.path.getsize(f'{p}/{f}') for f in fs)/1e6:.1f} MB", fs[:4])"""),
])

# ============================================================ 03
save("tp2_03_ablations.ipynb", [
(M, """# TP2 · 03 — Ablações: estratégia de fine-tuning e data augmentation
**Fine-tuning** (sobre a melhor configuração, definida na validação — §3 do enunciado): `const` (LR constante), `cosine` (warmup+cosseno), `llrd` (LR por camada, decaimento 0,75),
`gradual` (descongelamento gradual). **Augmentation** (com a melhor estratégia por validação): `none`, `geom` (principal),
`geom_photo` (+ brilho/contraste/gama/ruído), `geom_mixup` (alternativa que altera o rótulo, ver justificativa).
Augmentation só no treino. Seleção apenas por AUC de validação."""),
(K, HEADER),
(K, """import torch
from tp2.models import RunCfg, run_experiment
from tp2.data import load_volumes
from tp2.stats import safe_auc, val_auc_by
RUN_STRATS = True                      # 03a: estratégias de ajuste fino
RUN_AUGS = False                       # 03b: data augmentation (usa a melhor estratégia segundo a validação)
STRATS_TO_RUN = ["const", "llrd"]      # + cosine (já treinada como ajuste fino principal) = 3 variantes exigidas (LR constante, scheduler, LR por camada). Opcional: "gradual"
AUGS_TO_RUN = ["none", "geom_photo"]   # + geom (principal): principal x nenhuma x alternativa que preserva rótulo. Opcional: "geom_mixup" (altera rótulo)
SEEDS_TO_RUN = list(C.SEEDS)               # para rodar em partes (cota de GPU): ex. [42] ou [42, 43]; as execuções prontas são puladas. O relatório final exige as 3 sementes completas.
CACHES = C.find_caches(OUT)
split, splits = C.load_splits(C.find_file("particao_tp2_congelada.csv", extra_dirs=[OUT]))
vols = load_volumes(CACHES, split.patient_id)
sel = json.load(open(C.find_file("selecao_modelos.json", extra_dirs=[OUT])))
BASE_LR = {"resnet50": 1e-4, "convnext_tiny": 1e-4, "vit_small": 5e-5, "dinov2_small": 2e-5, "radimagenet_resnet50": 1e-4}
TARGETS = [sel["best_overall"]]      # §3 do enunciado: ablações "sobre a melhor configuração" (melhor modelo geral pela validação)
RUNS = f"{OUT}/runs"
print("alvo das ablações:", TARGETS, "| estratégias:", STRATS_TO_RUN if RUN_STRATS else "-", "| augmentations:", AUGS_TO_RUN if RUN_AUGS else "-")
if RUN_STRATS:
    for m in TARGETS:
        for strat in STRATS_TO_RUN:
            for seed in SEEDS_TO_RUN:
                run_experiment(RunCfg(model=m, regime="finetune", strategy=strat, aug="geom", base_lr=BASE_LR[m], epochs=C.EPOCHS, slices_per_patient=C.SPP, seed=seed),
                               vols, splits, RUNS, weights_dir=f"{OUT}/weights")"""),
(K, """R = C.load_runs(RUNS, seqs="all")
t_ft = val_auc_by(R, lambda d: d.model.isin(TARGETS) & (d.regime == "finetune") & (d.aug == "geom"), ["model", "strategy"]); print(t_ft)
t_ft.to_csv(f"{OUT}/tables/ablacao_finetuning_val.csv")
best_strat = {m: t_ft.loc[m]["mean"].idxmax() for m in TARGETS if m in t_ft.index.get_level_values(0)}
print("melhor estratégia (validação, só entre as já treinadas):", best_strat)"""),
(K, """if RUN_AUGS:
    assert set(best_strat) == set(TARGETS), "treine antes as estratégias (03a) e anexe a saída dela"
    for m in TARGETS:
        for aug in AUGS_TO_RUN:
            for seed in SEEDS_TO_RUN:
                run_experiment(RunCfg(model=m, regime="finetune", strategy=best_strat[m], aug=aug, base_lr=BASE_LR[m], epochs=C.EPOCHS, slices_per_patient=C.SPP, seed=seed),
                               vols, splits, RUNS, weights_dir=f"{OUT}/weights")
R = C.load_runs(RUNS, seqs="all")
t_aug = val_auc_by(R, lambda d: d.model.isin(TARGETS) & (d.regime == "finetune") & d.apply(lambda r: r.strategy == best_strat.get(r.model), axis=1), ["model", "aug"]); print(t_aug)
t_aug.to_csv(f"{OUT}/tables/ablacao_augmentation_val.csv")
sel_abl = {"best_strategy": best_strat, "criterio": "AUC médio de validação"}
if len(t_aug) and all(m in t_aug.index.get_level_values(0) for m in TARGETS) and (t_aug.groupby(level=0).size() >= 2).all():
    sel_abl["best_aug"] = {m: t_aug.loc[m]["mean"].idxmax() for m in TARGETS}
else:
    print("augmentation: resultados ainda incompletos (rode o 03b); selecao_ablacao.json fica só com a estratégia")
json.dump(sel_abl, open(f"{OUT}/selecao_ablacao.json", "w"), indent=2); print(sel_abl)"""),
(K, """# Grade visual das augmentations (apenas treino; mesma lâmina, 4 amostras por política)
from tp2.models import augment_batch
from tp2.data import get_volume
v = get_volume(CACHES.get('T1wCE', next(iter(CACHES.values()))), splits['train'].patient_id[0]); v = v[len(v)//2] / 255.0
x = torch.tensor(v, dtype=torch.float32)[None, None].repeat(4, 3, 1, 1)
fig, ax = plt.subplots(4, 5, figsize=(10, 8)); torch.manual_seed(0)
for i, pol in enumerate(["none", "geom", "geom_photo", "geom_mixup"]):
    y = augment_batch(x.clone(), pol)
    for j in range(4): ax[i, j].imshow(y[j, 0], cmap="gray", vmin=0, vmax=1); ax[i, j].axis("off")
    ax[i, 4].axis("off"); ax[i, 4].text(0, .5, pol + ("\\n(+ mixup no lote)" if pol == "geom_mixup" else ""), fontsize=10)
plt.tight_layout(); plt.savefig(f"{OUT}/figures/grade_augmentations.png", dpi=150); plt.show()"""),
(M, """**Preservação de rótulo (justificativa para o artigo).** Rotação ±10°, escala ±10%, translação ±5% e flip esquerda–direita são
transformações de pequena magnitude que não removem a região tumoral nem mudam a metilação (MGMT não é lateralizado); não usamos
*random crop* agressivo (poderia excluir o tumor, a máscara não existe). Brilho/contraste/gama/ruído ficam na faixa de variação
de aquisição entre scanners. `geom_mixup` **altera o rótulo** (alvo suave λ·y₁+(1−λ)·y₂) e é tratada como alternativa, não como transformação
que preserva rótulo."""),
])

# ============================================================ 04
save("tp2_04_explainability.ipynb", [
(M, """# TP2 · 04 — Interpretabilidade
Métodos de natureza distinta: **Grad-CAM** (gradiente) e **oclusão** (perturbação). Modelos comparados: melhor CNN (fine-tuning),
DINOv2-ViT (fine-tuning) e um modelo **congelado** (linear probe). Corte analisado fixo a priori (o central de cada paciente). 
**Critério de seleção dos casos declarado e salvo antes de calcular qualquer mapa.** Métricas quantitativas: deleção/inserção,
teste de aleatorização de pesos (Adebayo et al., 2018) e massa do mapa fora do tecido (atalho). Sem anotações de tumor no MGMT → *pointing game* não aplicável."""),
(K, HEADER),
(K, """import torch, glob
from tp2.models import load_model_from_run, device
from tp2.data import get_volume
from tp2 import explain as E
dev = device()
CACHES = C.find_caches(OUT); CACHE = CACHES["T1wCE"]   # mapas: corte central da T1wCE (sequência fixada a priori; o modelo foi treinado nas 4)
split, splits = C.load_splits(C.find_file("particao_tp2_congelada.csv", extra_dirs=[OUT]))
sel = json.load(open(C.find_file("selecao_modelos.json", extra_dirs=[OUT])))
SEED_REF = 42   # corte analisado: o central de cada paciente (len//2), fixo a priori
def wpath(model, regime, strat, aug): return f"{OUT}/weights/{model}__{regime}__{strat}__{aug}__25d__all__s{SEED_REF}.pt"
MODELS = {   # melhor CNN, melhor ViT (ambos com fine-tuning, configuração principal) e um modelo CONGELADO (ViT, linear probe)
  "CNN_ft": wpath(sel["best_cnn"], "finetune", "cosine", "geom"),
  "ViT_ft": wpath(sel["best_vit"], "finetune", "cosine", "geom"),
  "ViT_lp": wpath(sel["best_vit"], "linear_probe", "cosine", "none"),
}
print({k: os.path.isfile(v) for k, v in MODELS.items()})"""),
(K, """# --- Critério de seleção DECLARADO ANTES de ver mapas (só predições do CNN_ft, semente 42, no TESTE; nenhum mapa foi calculado ainda)
K_ = 3
crit = {"regra": f"k={K_}: verdadeiros positivos, falsos positivos, falsos negativos e verdadeiros negativos de MAIOR confiança do CNN_ft, "
                 f"mais os k={K_} casos MAIS PRÓXIMOS do limiar (0.5); mesmos pacientes para todos os modelos",
        "confianca": "|prob - 0.5| do CNN_ft", "corte": "central (len//2) da sequência T1wCE", "semente": SEED_REF}
P = pd.read_csv(glob.glob(f"{OUT}/runs/pred__{sel['best_cnn']}__finetune__cosine__geom__25d__all__s{SEED_REF}.csv")[0], dtype={"patient_id": str})
P = P[P.split == "test"].assign(pred=lambda d: (d.prob >= 0.5).astype(int), conf=lambda d: (d.prob - 0.5).abs())
P["tipo"] = np.where(P.pred == 1, np.where(P.label == 1, "TP", "FP"), np.where(P.label == 0, "TN", "FN"))
cases = pd.concat([P[P.tipo == t].nlargest(K_, "conf") for t in ("TP", "FP", "FN", "TN")] + [P.nsmallest(K_, "conf").assign(tipo="limiar")]).drop_duplicates("patient_id")
crit["pacientes"] = cases.patient_id.astype(str).tolist(); json.dump(crit, open(f"{OUT}/tables/criterio_selecao_casos.json", "w"), indent=2)
cases[["patient_id", "label", "prob", "tipo"]]"""),
(K, """def load_mid(p):                                     # 3 canais (s-2, s, s+2) em torno do corte central, como no treino
    from tp2.data import get_volume
    v = get_volume(CACHE, p); s = len(v) // 2; o = C.CH_OFFSET
    return v[[max(s - o, 0), s, min(s + o, len(v) - 1)]].astype(np.float32) / 255.0
rows, maps = [], {}
for mk, path in MODELS.items():
    cfg, model = load_model_from_run(path, dev)
    for p in crit["pacientes"]:
        img = load_mid(p); x = torch.tensor(img)[None].to(dev)
        cam = E.gradcam(model, cfg.model, x.clone())
        occ, p0 = E.occlusion(model, x.clone())
        for name, h in [("gradcam", cam), ("occlusion", occ)]:
            dA, iA, _, _ = E.deletion_insertion(model, x, h)
            rows.append({"modelo": mk, "paciente": p, "metodo": name, "prob": p0, "del_auc": dA, "ins_auc": iA,
                         **E.brain_mass_ratio(h, (img[1] * 255).astype(np.uint8))})
            maps[(mk, p, name)] = h
        # referências triviais para a fidelidade (deleção/inserção): mapa gaussiano central e mapa aleatório (semente fixa)
        Hh = img.shape[-1]; yy, xx = np.mgrid[:Hh, :Hh]
        for name, h in [("baseline_centro", np.exp(-(((yy - Hh / 2) ** 2 + (xx - Hh / 2) ** 2) / (2 * (Hh / 6) ** 2)))),
                        ("baseline_aleatorio", np.random.default_rng(0).random((Hh, Hh)))]:
            dA, iA, _, _ = E.deletion_insertion(model, x, h)
            rows.append({"modelo": mk, "paciente": p, "metodo": name, "prob": p0, "del_auc": dA, "ins_auc": iA,
                         **E.brain_mass_ratio(h, (img[1] * 255).astype(np.uint8))})
    # teste de aleatorização (Adebayo et al., 2018) em TODOS os casos selecionados; rho indefinido (mapa constante) fica NaN
    # roda na CPU: as cópias do modelo com pesos aleatórios esgotaram a memória da GPU (OutOfMemoryError) na 4ª execução
    import gc; model.cpu(); gc.collect(); torch.cuda.empty_cache()
    for p in crit["pacientes"]:
        rr = E.randomization_test(model, cfg.model, torch.tensor(load_mid(p))[None], E.gradcam)
        rows.append({"modelo": mk, "paciente": p, "metodo": "gradcam_randomizacao_spearman", **{f"rho_{k}": v for k, v in rr.items()}})
    del model; torch.cuda.empty_cache()
R = pd.DataFrame(rows); R.to_csv(f"{OUT}/tables/explicabilidade_metricas.csv", index=False)
R.groupby(["modelo", "metodo"]).mean(numeric_only=True).round(3)"""),
(K, """# Figura: casos x (imagem | Grad-CAM e oclusão por modelo)
pats = crit["pacientes"]; cols = ["imagem"] + [f"{m}\\n{me}" for m in MODELS for me in ("gradcam", "occlusion")]
fig, ax = plt.subplots(len(pats), len(cols), figsize=(2.0 * len(cols), 2.0 * len(pats)))
for i, p in enumerate(pats):
    vv = get_volume(CACHE, p); img = vv[len(vv) // 2]
    ax[i, 0].imshow(img, cmap="gray"); ax[i, 0].set_ylabel(f"{p}\\ny={int(cases.set_index('patient_id').loc[p,'label'])}", fontsize=7)
    for j, (m, me) in enumerate([(m, me) for m in MODELS for me in ("gradcam", "occlusion")], start=1):
        ax[i, j].imshow(img, cmap="gray"); ax[i, j].imshow(maps[(m, p, me)], cmap="jet", alpha=0.45)
    for a in ax[i]: a.set_xticks([]); a.set_yticks([])
for j, c in enumerate(cols): ax[0, j].set_title(c, fontsize=7)
plt.tight_layout(); plt.savefig(f"{OUT}/figures/mapas_explicabilidade.png", dpi=150); plt.show()"""),
(M, """**Leitura obrigatória no artigo:** (i) se `rho` do teste de aleatorização não cai com a aleatorização dos pesos, o mapa não reflete o modelo
(Adebayo et al., 2018); (ii) `mass_outside_tissue`/`mass_border` altos indicam atalho (fundo/borda/crânio); (iii) comparar deleção×inserção entre
Grad-CAM e oclusão; (iv) relacionar os erros de alta confiança com o plano de aquisição (tabela de erros no `tp2_05`)."""),
])

# ============================================================ 05
save("tp2_05_stats_report.ipynb", [
(M, """# TP2 · 05 — Estatística e relatório (regenera tabelas/figuras **sem retreinar**)
Lê as predições salvas (ou, se faltarem, reconstrói a partir de `weights/` sem treinar). Reporta: média±dp (3 sementes), IC 95 %
por bootstrap de **pacientes**, limiar fixado na validação, comparações pareadas pré-declaradas (DeLong e bootstrap pareado, correção de Holm),
análise por subgrupo (plano de aquisição) e análise de erros. **Este é o único notebook que abre o teste.**"""),
(K, HEADER),
(K, """import glob
from tp2.stats import *
split, splits = C.load_splits(C.find_file("particao_tp2_congelada.csv", extra_dirs=[OUT]))
sel = json.load(open(C.find_file("selecao_modelos.json", extra_dirs=[OUT])))
abl = json.load(open(C.find_file("selecao_ablacao.json", extra_dirs=[OUT])))
R = C.load_runs(f"{OUT}/runs", seqs=None, dtype={"patient_id": str})      # inclui, se existirem, as execuções antigas só-T1wCE (ablação de sequências)
T = R[R.split == "test"].copy(); KEYS = ["model", "regime", "strategy", "aug", "channels", "seqs"]
print("configurações:", T.groupby(KEYS).seed.nunique().shape[0], "| pacientes no teste:", T.patient_id.nunique())"""),
(K, """def mat(key):
    d = T[(T[KEYS] == pd.Series(key, index=KEYS)).all(axis=1)]
    P = d.pivot(index="patient_id", columns="seed", values="prob").sort_index()
    y = d.drop_duplicates("patient_id").set_index("patient_id").label.loc[P.index].values
    thr = d.groupby("seed").thr_val.first().loc[P.columns].values
    return y, P.values, thr
def row(key):
    y, P, thr = mat(key)
    ms = [metrics(y, P[:, s], thr[s]) for s in range(P.shape[1])]; df = pd.DataFrame(ms)
    est, lo, hi = bootstrap_ci(y, P, n_boot=2000)
    r = {k: v for k, v in zip(KEYS, key)}; r.update(n_seeds=P.shape[1], AUC=f"{df.auc.mean():.3f}±{df.auc.std(ddof=1) if len(df)>1 else 0:.3f}",
        IC95=f"[{lo:.3f}, {hi:.3f}]", AUC_PR=f"{df.auc_pr.mean():.3f}", bal_acc=f"{df.bal_acc.mean():.3f}±{df.bal_acc.std(ddof=1) if len(df)>1 else 0:.3f}",
        sens=f"{df.sens.mean():.3f}", spec=f"{df.spec.mean():.3f}", F1=f"{df.f1.mean():.3f}"); return r
keys = [tuple(k) for k in T.drop_duplicates(KEYS)[KEYS].values]
tab = pd.DataFrame([row(k) for k in keys]).sort_values(KEYS); tab.to_csv(f"{OUT}/tables/tabela_resultados_teste.csv", index=False); tab"""),
(K, """# Comparações centrais PRÉ-DECLARADAS (§7 do enunciado; não escolhidas após ver o teste)
bc, bv, bo = sel["best_cnn"], sel["best_vit"], sel["best_overall"]; bs = abl["best_strategy"][bo]
K_ = lambda m, r, s, a, c="25d", q="all": (m, r, s, a, c, q)
FTm = lambda m: K_(m, "finetune", "cosine", "geom"); LPm = lambda m: K_(m, "linear_probe", "cosine", "none")
comps = {
 "C1 CNN-FT vs TP1 GLCM+LogReg":       (FTm(bc), ("tp1_glcm_logreg", "classical", "-", "none", "-", "all")),
 "C2 CNN: ajuste fino vs congelado":   (FTm(bc), LPm(bc)),
 "C3 ViT: ajuste fino vs congelado":   (FTm(bv), LPm(bv)),
 "C4 ViT-FT vs CNN-FT":                (FTm(bv), FTm(bc)),
 "C6 melhor: aug principal vs sem aug": (K_(bo, "finetune", bs, "geom"), K_(bo, "finetune", bs, "none")),
 "C7 pré-treino médico vs geral (melhor)": (FTm("radimagenet_resnet50"), FTm(bo)),
}
for s_ in ("const", "cosine", "llrd"):        # C5: estratégia vencedora (validação) contra cada uma das outras estratégias treinadas
    if s_ != bs: comps[f"C5 {bo}: estratégia {bs} vs {s_}"] = (K_(bo, "finetune", bs, "geom"), K_(bo, "finetune", s_, "geom"))
res = []
for name, (a, b) in comps.items():
    try:
        ya, Pa, _ = mat(a); yb, Pb, _ = mat(b); assert (ya == yb).all()
        _, _, z, pd_ = delong_test(ya, Pa.mean(1), Pb.mean(1))
        d, lo, hi, pb_ = paired_bootstrap(ya, Pa, Pb, n_boot=5000)
        res.append({"comparação": name, "ΔAUC": d, "IC95_Δ": f"[{lo:.3f}, {hi:.3f}]", "p_DeLong(média sementes)": pd_, "p_bootstrap": pb_,
                    "leitura": "dentro do ruído" if lo <= 0 <= hi else "diferença com IC excluindo 0"})
    except Exception as e:
        res.append({"comparação": name, "erro": f"{type(e).__name__}: {e}"})
C_ = pd.DataFrame(res)
if "p_DeLong(média sementes)" in C_:
    ok = C_["p_DeLong(média sementes)"].notna(); C_.loc[ok, "p_DeLong_Holm"] = holm(C_.loc[ok, "p_DeLong(média sementes)"]); C_.loc[ok, "p_boot_Holm"] = holm(C_.loc[ok, "p_bootstrap"])
C_.to_csv(f"{OUT}/tables/comparacoes_pareadas.csv", index=False); C_.round(4)"""),
(K, """# Subgrupo: plano de aquisição (axial x não axial) — melhor configuração; e análise de erros
bkey = K_(bo, "finetune", bs, "geom"); y, P, thr = mat(bkey)
ids = T[(T[KEYS] == pd.Series(bkey, index=KEYS)).all(axis=1)].pivot(index="patient_id", columns="seed", values="prob").sort_index().index
D = pd.DataFrame({"patient_id": ids, "label": y, "prob": P.mean(1)}).merge(split[["patient_id", "plane"]], on="patient_id")
D["grupo"] = np.where(D.plane == "axial", "axial", "não axial")
sg = subgroup_auc(D, "grupo"); sg.to_csv(f"{OUT}/tables/subgrupo_plano.csv", index=False); print(sg.round(3))
D["pred"] = (D.prob >= thr.mean()).astype(int); D["erro"] = np.where(D.pred == D.label, "-", np.where(D.label == 1, "FN", "FP"))
err = D[D.erro != "-"].sort_values("prob"); err.to_csv(f"{OUT}/tables/analise_erros.csv", index=False)   # cruzar com os mapas do nb 04 (mesmos pacientes)
print(D.groupby(["grupo", "erro"]).size().unstack(fill_value=0))"""),
(K, """# Figura ROC (média das sementes) — modelos principais
from sklearn.metrics import roc_curve
fig, ax = plt.subplots(figsize=(4.5, 4))
for lab, key in [("CNN-FT", FTm(bc)), ("ViT-FT", FTm(bv)), ("ViT congelado", LPm(bv)), ("TP1 GLCM+LogReg", comps["C1 CNN-FT vs TP1 GLCM+LogReg"][1])]:
    try:
        yy, PP, _ = mat(key); f, t, _ = roc_curve(yy, PP.mean(1)); ax.plot(f, t, label=f"{lab} (AUC {safe_auc(yy, PP.mean(1)):.2f})")
    except Exception as e: print(lab, "indisponível:", e)
ax.plot([0, 1], [0, 1], "k:"); ax.set_xlabel("1 - especificidade"); ax.set_ylabel("sensibilidade"); ax.legend(fontsize=7)
plt.tight_layout(); plt.savefig(f"{OUT}/figures/roc_teste.png", dpi=200); plt.show()"""),
(K, """# Custo computacional declarado (§7): parâmetros treináveis, tempo e hardware por execução
costs = pd.DataFrame([json.load(open(f)) for f in glob.glob(f"{OUT}/runs/cost__*.json")])
if len(costs): costs.to_csv(f"{OUT}/tables/custo_computacional.csv", index=False); print(costs.groupby(costs.run_id.str.rsplit("__s", n=1).str[0])[["params_treinaveis", "segundos"]].mean().round(0))"""),
(K, """# Reprodutibilidade: reconstruir predições a partir dos pesos (sem retreinar), se um CSV de predição estiver ausente
REGEN = False
if REGEN:
    import torch
    from tp2.models import load_model_from_run, eval_split, device
    from tp2.data import load_volumes
    vols = load_volumes(C.find_caches(OUT), split.patient_id); dev = device()
    for w in sorted(glob.glob(f"{OUT}/weights/*.pt")):
        cfg, m = load_model_from_run(w, dev); p = f"{OUT}/runs_regen/pred__{cfg.run_id}.csv"; os.makedirs(os.path.dirname(p), exist_ok=True)
        pd.concat([eval_split(m, vols, d.patient_id.tolist(), d.label.tolist(), cfg, dev).assign(split=s) for s, d in splits.items()]).to_csv(p, index=False)
C.save_json(C.env_versions(), f"{OUT}/tables/versoes_ambiente.json")"""),
])

# ============================================================ 05a (marco 25/11)
save("tp2_05a_marco_congelados.ipynb", [
(M, """# TP2 · 05a — Marco de 25/11: modelos congelados avaliados
Avalia, no **conjunto de teste** (partição fixa publicada), os modelos pré-treinados **congelados** (linear probe) contra os baselines do TP1
(trivial e GLCM+LogReg), com média±dp de 3 sementes, IC 95 % por bootstrap de pacientes, testes pareados (DeLong e bootstrap pareado, Holm),
subgrupo por plano e ROC. A escolha do "melhor congelado" usa **só a validação** (regra declarada abaixo, antes de abrir o teste).
Nota: no linear probe as 3 sementes só mudam a inicialização/ordem da cabeça linear (as características são determinísticas), então o dp entre sementes
**subestima** a incerteza; o IC por bootstrap de pacientes é a medida de incerteza principal."""),
(K, HEADER),
(K, """import glob
from tp2.stats import *
split, splits = C.load_splits(C.find_file("particao_tp2_congelada.csv", extra_dirs=[OUT]))
R = C.load_runs(f"{OUT}/runs", seqs=None, dtype={"patient_id": str})   # execuções só-T1wCE (marco anterior) entram como ablação de sequências
KEYS = ["model", "regime", "strategy", "aug", "channels", "seqs"]
LP = R[(R.regime == "linear_probe") & (R.seqs == "all")]      # modelos principais: 4 sequências
print("modelos congelados:", sorted(LP.model.unique()), "| baselines:", sorted(R[R.regime == "classical"].model.unique()))"""),
(K, """# --- Regra de seleção (declarada ANTES de abrir o teste): melhor congelado GERAL = maior AUC médio de VALIDAÇÃO entre os modelos não médicos
rows = []
for (m, s), d in LP[LP.split == "val"].groupby(["model", "seed"]):
    rows.append({"model": m, "seed": s, "val_auc": safe_auc(d.label, d.prob)})
val = pd.DataFrame(rows).groupby("model").val_auc.agg(["mean", "std"]).round(3).sort_values("mean", ascending=False); print(val)
GENERAL = [m for m in val.index if m != "radimagenet_resnet50"]
best_lp = val.loc[GENERAL, "mean"].idxmax(); print("melhor congelado (validação):", best_lp)
val.to_csv(f"{OUT}/tables/marco_val_auc_congelados.csv")"""),
(K, """# --- A partir daqui, o TESTE é aberto (somente para reportar)
T = R[R.split == "test"].copy()
def mat(key):
    d = T[(T[KEYS] == pd.Series(key, index=KEYS)).all(axis=1)]
    P = d.pivot(index="patient_id", columns="seed", values="prob").sort_index()
    y = d.drop_duplicates("patient_id").set_index("patient_id").label.loc[P.index].values
    thr = d.groupby("seed").thr_val.first().loc[P.columns].values
    return y, P.values, thr, P.index
def row(key):
    y, P, thr, _ = mat(key); df = pd.DataFrame([metrics(y, P[:, s], thr[s]) for s in range(P.shape[1])])
    est, lo, hi = bootstrap_ci(y, P, n_boot=2000); sd = df.auc.std(ddof=1) if len(df) > 1 else 0.0
    r = dict(zip(KEYS, key)); r.update(n_seeds=P.shape[1], AUC=f"{df.auc.mean():.3f}±{sd:.3f}", IC95=f"[{lo:.3f}, {hi:.3f}]", AUC_PR=f"{df.auc_pr.mean():.3f}",
        bal_acc=f"{df.bal_acc.mean():.3f}", sens=f"{df.sens.mean():.3f}", spec=f"{df.spec.mean():.3f}", F1=f"{df.f1.mean():.3f}"); return r
keys = [tuple(k) for k in T.drop_duplicates(KEYS)[KEYS].values]
tab = pd.DataFrame([row(k) for k in keys]).sort_values(["regime", "seqs", "model"]); tab.to_csv(f"{OUT}/tables/marco_tabela_teste.csv", index=False); tab"""),
(K, """# Comparações pareadas PRÉ-DECLARADAS (família única; Holm)
LPk = lambda m, q="all": (m, "linear_probe", "cosine", "none", "25d", q); TP1 = ("tp1_glcm_logreg", "classical", "-", "none", "-", "all")
comps = {f"{m} congelado vs TP1 GLCM+LogReg": (LPk(m), TP1) for m in sorted(LP.model.unique())}
if "dinov2_small" in LP.model.values and "resnet50" in LP.model.values: comps["DINOv2 (ViT) vs ResNet-50 (CNN), congelados"] = (LPk("dinov2_small"), LPk("resnet50"))
if "radimagenet_resnet50" in LP.model.values: comps["RadImageNet (médico) vs melhor geral congelado"] = (LPk("radimagenet_resnet50"), LPk(best_lp))
if (R.seqs == "T1wCE").any() and ((R.seqs == "T1wCE") & (R.model == best_lp) & (R.regime == "linear_probe")).any():
    comps["Ablação de sequências: 4 sequências vs só T1wCE (melhor congelado)"] = (LPk(best_lp), LPk(best_lp, "T1wCE"))
res = []
for name, (a, b) in comps.items():
    try:
        ya, Pa, _, _ = mat(a); yb, Pb, _, _ = mat(b); assert (ya == yb).all()
        _, _, z, pd_ = delong_test(ya, Pa.mean(1), Pb.mean(1)); d, lo, hi, pb_ = paired_bootstrap(ya, Pa, Pb, n_boot=5000)
        res.append({"comparação": name, "ΔAUC": d, "IC95_Δ": f"[{lo:.3f}, {hi:.3f}]", "p_DeLong": pd_, "p_bootstrap": pb_,
                    "leitura": "dentro do ruído" if lo <= 0 <= hi else "IC exclui 0"})
    except Exception as e:
        res.append({"comparação": name, "erro": f"{type(e).__name__}: {e}"})
C_ = pd.DataFrame(res); ok = C_["p_DeLong"].notna()
C_.loc[ok, "p_DeLong_Holm"] = holm(C_.loc[ok, "p_DeLong"]); C_.loc[ok, "p_boot_Holm"] = holm(C_.loc[ok, "p_bootstrap"])
C_.to_csv(f"{OUT}/tables/marco_comparacoes_pareadas.csv", index=False); C_.round(4)"""),
(K, """# Subgrupo por plano de aquisição e erros — melhor congelado
y, P, thr, ids = mat(LPk(best_lp))
D = pd.DataFrame({"patient_id": ids, "label": y, "prob": P.mean(1)}).merge(split[["patient_id", "plane"]], on="patient_id")
D["grupo"] = np.where(D.plane == "axial", "axial", "não axial")
sg = subgroup_auc(D, "grupo"); sg.to_csv(f"{OUT}/tables/marco_subgrupo_plano.csv", index=False); print(sg.round(3))
D["pred"] = (D.prob >= thr.mean()).astype(int); D["erro"] = np.where(D.pred == D.label, "-", np.where(D.label == 1, "FN", "FP"))
D[D.erro != "-"].sort_values("prob").to_csv(f"{OUT}/tables/marco_erros.csv", index=False); print(D.groupby(["grupo", "erro"]).size().unstack(fill_value=0))"""),
(K, """from sklearn.metrics import roc_curve
fig, ax = plt.subplots(figsize=(5, 4.2))
for m in sorted(LP.model.unique()) + ["tp1"]:
    key = TP1 if m == "tp1" else LPk(m)
    try:
        yy, PP, _, _ = mat(key); f, t, _ = roc_curve(yy, PP.mean(1)); ax.plot(f, t, ls="--" if m == "tp1" else "-", label=f"{'TP1 GLCM' if m=='tp1' else m} ({safe_auc(yy, PP.mean(1)):.2f})")
    except Exception as e: print(m, "indisponível:", e)
ax.plot([0, 1], [0, 1], "k:"); ax.set_xlabel("1 - especificidade"); ax.set_ylabel("sensibilidade"); ax.legend(fontsize=7)
plt.tight_layout(); plt.savefig(f"{OUT}/figures/marco_roc_teste.png", dpi=200); plt.show()
costs = pd.DataFrame([json.load(open(f)) for f in glob.glob(f"{OUT}/runs/cost__*.json")])
if len(costs): costs.to_csv(f"{OUT}/tables/marco_custo.csv", index=False); print(costs.groupby("run_id")[["params_total", "params_treinaveis", "segundos"]].first().round(0).head(20))
C.save_json(C.env_versions(), f"{OUT}/tables/versoes_ambiente.json")"""),
])

# ============================================================ 02b (benchmark de custo)
save("tp2_02b_benchmark_custo.ipynb", [
(M, """# TP2 · 02b — Benchmark de custo do ajuste fino (não treina nada que seja reportado)
Mede a vazão (imagens/s) de um passo de treino real (AMP, AdamW, lote 32, cache em `C.IMG_SIZE`, rede em `C.NET_SIZE`) para cada modelo e extrapola o tempo por época e por execução,
usando as contagens reais de imagens (todas as sequências) do treino e da validação, lidas do cache. Serve para decidir, **com número medido**, quais reduções permitidas
(épocas, resolução, tamanho do modelo) são necessárias. Não grava predições nem pesos."""),
(K, HEADER),
(K, """import time, torch, torch.nn.functional as F
from tp2.models import build_model, MODEL_REGISTRY, normalize, device
dev = device()
split, splits = C.load_splits(C.find_file("particao_tp2_congelada.csv", extra_dirs=[OUT]))
_n = {}
for seq, d in C.find_caches(OUT).items():
    mm = pd.read_csv(f"{d}/meta_cache.csv", dtype={"patient_id": str}).merge(split[["patient_id", "split"]], on="patient_id")
    for sp_, g in mm.groupby("split"): _n[sp_] = _n.get(sp_, 0) + int(g.n_slices.fillna(0).sum())
N_TRAIN, N_VAL = _n.get("train", 0), _n.get("val", 0); print("imagens de treino / validação (todas as sequências):", N_TRAIN, N_VAL)
MODELS = ["resnet50", "convnext_tiny", "vit_small", "dinov2_small"]
if os.environ.get("RADIMAGENET_WEIGHTS"): MODELS.append("radimagenet_resnet50")
rows = []
for m in MODELS:
    model = build_model(m, pretrained=False).to(dev).train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4); scaler = torch.amp.GradScaler(enabled=dev.type == "cuda")
    x = torch.rand(32, 3, C.IMG_SIZE, C.IMG_SIZE, device=dev); y = torch.rand(32, device=dev)   # x em resolução do cache; normalize() reduz para C.NET_SIZE (inclui o custo real)
    def step():
        with torch.autocast(device_type=dev.type, enabled=dev.type == "cuda"):
            lo = model(normalize(x)).squeeze(-1)
        loss = F.binary_cross_entropy_with_logits(lo.float(), y); opt.zero_grad(); scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
    for _ in range(5): step()
    torch.cuda.synchronize(); t0 = time.time()
    for _ in range(30): step()
    torch.cuda.synchronize(); tr = 32 * 30 / (time.time() - t0)
    model.eval(); t0 = time.time()
    with torch.no_grad():
        for _ in range(30):
            with torch.autocast(device_type=dev.type, enabled=dev.type == "cuda"): model(normalize(x))
    torch.cuda.synchronize(); ev = 32 * 30 / (time.time() - t0)
    ep_min = (N_TRAIN / tr + N_VAL / ev) / 60
    rows.append({"modelo": m, "treino_img_s": round(tr), "infer_img_s": round(ev), "min_por_epoca": round(ep_min, 1),
                 "h_por_execucao_12ep": round(12 * ep_min / 60, 2), "h_3_sementes_12ep": round(36 * ep_min / 60, 1),
                 "h_3_sementes_6ep": round(18 * ep_min / 60, 1), "h_3_sementes_EPOCAS_atuais": round(3 * C.EPOCHS * ep_min / 60, 1)})
    del model, opt; torch.cuda.empty_cache()
B = pd.DataFrame(rows); B.to_csv(f"{OUT}/tables/benchmark_custo.csv", index=False); print(B.to_string(index=False))
print("rede em", C.NET_SIZE, "px | tabela principal (3 sementes) com", C.EPOCHS, "épocas ~", round(B.h_3_sementes_EPOCAS_atuais.sum(), 1), "h (4 modelos)")"""),
])

# ============================================================ 06
save("tp2_06_kaggle_late_submission.ipynb", [
(M, """# TP2 · 06 — (Opcional) Late submission no Kaggle
Segundo o enunciado, se o teste oficial não tem rótulos públicos, a avaliação preferencial é o **score privado** de uma *late submission*.
**Status: viabilidade NÃO verificada** (a competição é de código e pode não aceitar late submission de CSV; confirmar na aba *Submit predictions* da competição).
Se for aceita: rode este notebook no Kaggle com a competição anexada, gere `submission.csv`, envie e **guarde print do score privado no repositório**.
Se não for aceita, a avaliação segue a regra 3 do enunciado (partição fixa publicada, tp2_00) e isso deve ser declarado no artigo."""),
(K, HEADER),
(K, """import torch
from tp2.data import process_patient
from tp2.models import load_model_from_run, eval_split, device
DATA = C.find_data_dir(); assert DATA
sel = json.load(open(C.find_file("selecao_modelos.json", extra_dirs=[OUT]))); abl = json.load(open(C.find_file("selecao_ablacao.json", extra_dirs=[OUT])))
m = sel["best_overall"]; strat = abl["best_strategy"][m]; aug = abl["best_aug"][m]    # configuração final escolhida na validação (nb 03)
test_ids = sorted(d for d in os.listdir(f"{DATA}/test") if os.path.isdir(f"{DATA}/test/{d}"))
vols, ok = {}, set()
for p in test_ids:                                          # as 4 sequências de cada paciente do teste oficial
    for seq in C.SEQUENCES:
        rec, arr = process_patient(p, DATA, None, seq, "test", True)
        if arr is not None: vols[f"{p}|{seq}"] = arr; ok.add(p)
ok = sorted(ok); print(len(ok), "pacientes de", len(test_ids), "|", len(vols), "séries")"""),
(K, """dev = device(); probs = []
for seed in C.SEEDS:                                       # conjunto das 3 sementes
    cfg, model = load_model_from_run(f"{OUT}/weights/{m}__finetune__{strat}__{aug}__25d__all__s{seed}.pt", dev)
    probs.append(eval_split(model, vols, ok, [0] * len(ok), cfg, dev).set_index("patient_id").prob)
sub = pd.concat(probs, axis=1).mean(axis=1).rename("MGMT_value").reset_index().rename(columns={"patient_id": "BraTS21ID"})
sub["BraTS21ID"] = sub["BraTS21ID"].astype(int)
ss = pd.read_csv(f"{DATA}/sample_submission.csv"); ss = ss[["BraTS21ID"]].merge(sub, on="BraTS21ID", how="left").fillna({"MGMT_value": 0.5})
ss.to_csv("submission.csv", index=False); ss.head()"""),
])

print("ok", sorted(os.listdir(OUT)))
