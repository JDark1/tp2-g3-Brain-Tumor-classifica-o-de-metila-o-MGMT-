"""Modelos pré-treinados, regimes (linear probe / fine-tuning), augmentations e laço de treino.
NÃO executado no ambiente de desenvolvimento (sem torch/timm): validar na primeira execução (smoke test no nb 02)."""
import math, os, re, time
from dataclasses import dataclass, asdict, field
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from . import common as C
from .stats import safe_auc, choose_threshold, metrics

MODEL_REGISTRY = {   # nome curto -> (tag timm, tipo)
    "resnet50":      ("resnet50.tv_in1k", "cnn"),                                   # CNN supervisionada ImageNet
    "convnext_tiny": ("convnext_tiny.fb_in1k", "cnn"),                              # CNN moderna
    "vit_small":     ("vit_small_patch16_224.augreg_in21k_ft_in1k", "vit"),         # ViT supervisionado
    "dinov2_small":  ("vit_small_patch14_dinov2.lvd142m", "vit"),                   # DINOv2 (auto-supervisionado)
    "radimagenet_resnet50": ("radimagenet", "medical"),                             # pré-treino médico (Mei et al., 2022)
}
MEAN = (0.485, 0.456, 0.406); STD = (0.229, 0.224, 0.225)


@dataclass
class RunCfg:
    model: str = "resnet50"
    regime: str = "finetune"          # linear_probe | finetune
    strategy: str = "cosine"          # const | cosine | llrd | gradual | lpft
    aug: str = "geom"                 # none | geom | geom_photo | geom_mixup
    channels: str = "25d"             # rep | 25d
    epochs: int = 12
    base_lr: float = 1e-4
    head_lr: float = 1e-3
    wd: float = 0.01
    batch_size: int = 32
    slices_per_patient: object = None   # None = todos os cortes
    llrd: float = 0.75
    warmup_epochs: int = 1
    seed: int = 42
    seqs: str = "all"                 # "all" = FLAIR+T1w+T1wCE+T2w (todos os dados) | "T1wCE" etc. (ablação de sequência)

    @property
    def run_id(self):
        return f"{self.model}__{self.regime}__{self.strategy}__{self.aug}__{self.channels}__{self.seqs}__s{self.seed}"


def device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ----------------------------------------------------------------------------- modelos
def build_model(name, pretrained=True, radimagenet_weights=None):
    import timm
    tag, kind = MODEL_REGISTRY[name]
    if name == "radimagenet_resnet50":
        import torchvision
        m = torchvision.models.resnet50(weights=None)
        path = radimagenet_weights or os.environ.get("RADIMAGENET_WEIGHTS")
        if not path or not os.path.isfile(path):
            raise FileNotFoundError("Pesos do RadImageNet-ResNet50 não informados (variável RADIMAGENET_WEIGHTS).")
        if pretrained:
            load_radimagenet_resnet50(m, path)
        m.fc = nn.Linear(m.fc.in_features, 1)
        return m
    kw = {"img_size": C.NET_SIZE} if kind == "vit" else {}
    return timm.create_model(tag, pretrained=pretrained, num_classes=1, **kw)


def load_radimagenet_resnet50(model, path):
    """Carrega os pesos RadImageNet-ResNet50 em um torchvision resnet50. FALHA se algum peso do backbone não casar
    (evita treinar sem perceber com pesos aleatórios). Os arquivos .pt podem ser um modelo inteiro (pickle: só use fontes
    confiáveis) ou um state_dict, com chaves de nn.Sequential (0,1,4..7) e/ou prefixo 'backbone.'."""
    obj = torch.load(path, map_location="cpu", weights_only=False)
    sd = obj.state_dict() if hasattr(obj, "state_dict") else obj
    if isinstance(sd, dict) and "state_dict" in sd:
        sd = sd["state_dict"]
    seq = {"0": "conv1", "1": "bn1", "4": "layer1", "5": "layer2", "6": "layer3", "7": "layer4"}
    out = {}
    for k, v in sd.items():
        k = k.replace("module.", "").replace("backbone.", "")
        h = k.split(".")[0]
        if h in seq:
            k = seq[h] + k[len(h):]
        out[k] = v
    res = model.load_state_dict(out, strict=False)
    miss = [k for k in res.missing_keys if not k.startswith("fc.")]
    if miss:
        raise RuntimeError(f"RadImageNet: {len(miss)} pesos do backbone não casaram (ex.: {miss[:3]}). Verifique o formato do arquivo.")
    print(f"RadImageNet carregado: {len(out)} tensores; chaves inesperadas ignoradas: {res.unexpected_keys[:4]}")
    return model


def head_params(model):
    names = ("head", "fc.", "classifier")
    return [p for n, p in model.named_parameters() if n.startswith(names) or ".head." in n]


def layer_id(name, max_id):
    """Profundidade (0=entrada) para LLRD/descongelamento; head = max_id."""
    if re.match(r"(head|fc\.|classifier)", name) or name.startswith(("fc_norm", "norm.", "head_drop")):
        return max_id
    m = re.match(r"blocks\.(\d+)", name) or re.match(r"stages\.(\d+)", name) or re.match(r"layer(\d)", name)
    if m:
        i = int(m.group(1)); return i + 1 if not name.startswith("layer") else i
    return 0


def n_layers(model):
    ids = []
    for n, _ in model.named_parameters():
        m = re.match(r"blocks\.(\d+)", n) or re.match(r"stages\.(\d+)", n)
        if m: ids.append(int(m.group(1)) + 1)
        m = re.match(r"layer(\d)", n)
        if m: ids.append(int(m.group(1)))
    return max(ids) + 1


def param_groups(model, cfg):
    mx = n_layers(model); groups = {}
    for n, p in model.named_parameters():
        lid = layer_id(n, mx)
        if lid == mx:
            lr = cfg.head_lr
        elif cfg.strategy == "llrd":
            lr = cfg.base_lr * (cfg.llrd ** (mx - 1 - lid))
        else:
            lr = cfg.base_lr
        wd = 0.0 if (p.ndim == 1 or n.endswith(".bias")) else cfg.wd
        groups.setdefault((lid, lr, wd), []).append(p)
    return [{"params": ps, "lr": lr, "base_lr": lr, "weight_decay": wd, "lid": lid}
            for (lid, lr, wd), ps in groups.items()], mx


def set_trainable(model, mx, min_id):
    for n, p in model.named_parameters():
        p.requires_grad = layer_id(n, mx) >= min_id


def lr_factor(epoch_f, cfg):
    """Fator multiplicativo por época (fracionária). const: 1; demais: warmup linear + cosseno."""
    if cfg.strategy == "const":
        return 1.0
    if epoch_f < cfg.warmup_epochs:
        return max(epoch_f / cfg.warmup_epochs, 0.01)
    t = (epoch_f - cfg.warmup_epochs) / max(cfg.epochs - cfg.warmup_epochs, 1)
    return 0.5 * (1 + math.cos(math.pi * min(t, 1.0)))


# ----------------------------------------------------------------------------- dados
class SliceData(torch.utils.data.Dataset):
    """vols: {"<paciente>|<sequência>": uint8 (cortes,H,W)}. Cada corte de cada sequência disponível do paciente é uma amostra;
    o rótulo é o do paciente e a predição final é a média de TODOS os cortes de TODAS as sequências (nível de paciente)."""
    def __init__(self, vols, ids, labels, train, cfg):
        self.vols, self.ids, self.y = vols, list(ids), dict(zip(ids, labels))
        self.train, self.cfg = train, cfg
        want = None if cfg.seqs == "all" else set(cfg.seqs.split(","))
        self.keys = {p: [f"{p}|{s}" for s in C.SEQUENCES if f"{p}|{s}" in vols and (want is None or s in want)] for p in self.ids}
        self.set_epoch(0)

    def set_epoch(self, ep):
        rng = np.random.default_rng(self.cfg.seed * 1000 + ep)
        self.items = []
        for p in self.ids:
            for k in self.keys[p]:
                n = self.vols[k].shape[0]
                spp = self.cfg.slices_per_patient
                sl = rng.choice(n, min(spp, n), replace=False) if (self.train and spp) else range(n)
                self.items += [(k, int(s), p) for s in sl]

    def __len__(self): return len(self.items)

    def __getitem__(self, i):
        k, s, p = self.items[i]; v = self.vols[k]; n = v.shape[0]
        o = C.CH_OFFSET
        idx = [s, s, s] if self.cfg.channels == "rep" else [max(s - o, 0), s, min(s + o, n - 1)]
        x = torch.from_numpy(v[idx].astype(np.float32) / 255.0)
        return x, torch.tensor(float(self.y[p])), p


def normalize(x):
    if x.shape[-1] != C.NET_SIZE:        # redução de resolução permitida: cache em IMG_SIZE -> entrada da rede em NET_SIZE (na GPU)
        x = F.interpolate(x, size=(C.NET_SIZE, C.NET_SIZE), mode="bilinear", antialias=True, align_corners=False)
    m = torch.tensor(MEAN, device=x.device).view(1, 3, 1, 1); s = torch.tensor(STD, device=x.device).view(1, 3, 1, 1)
    return (x - m) / s


def augment_batch(x, policy, gen=None):
    """x em [0,1], (B,3,H,W), na GPU. Preserva rótulo: transformações de pequena magnitude, sem recorte agressivo
    (um recorte poderia excluir a região tumoral); flip esquerda-direita não altera MGMT (não é lateralizado)."""
    if policy == "none":
        return x
    B = x.shape[0]; dev = x.device
    ang = (torch.rand(B, device=dev) * 2 - 1) * math.radians(10)
    sc = 1 + (torch.rand(B, device=dev) * 2 - 1) * 0.10
    tx = (torch.rand(B, device=dev) * 2 - 1) * 0.05; ty = (torch.rand(B, device=dev) * 2 - 1) * 0.05
    flip = (torch.rand(B, device=dev) < 0.5).float() * 2 - 1
    cos, sin = torch.cos(ang) / sc, torch.sin(ang) / sc
    theta = torch.stack([torch.stack([cos * flip, -sin, tx], 1), torch.stack([sin * flip, cos, ty], 1)], 1)
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    x = F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    if policy in ("geom_photo",):
        c = 1 + (torch.rand(B, 1, 1, 1, device=dev) * 2 - 1) * 0.15
        b = (torch.rand(B, 1, 1, 1, device=dev) * 2 - 1) * 0.05
        g = torch.exp((torch.rand(B, 1, 1, 1, device=dev) * 2 - 1) * 0.15)
        x = ((x.clamp(0, 1) ** g) * c + b + torch.randn_like(x) * 0.01).clamp(0, 1)
    return x


def mixup(x, y, alpha=0.2):
    lam = float(np.random.beta(alpha, alpha)); i = torch.randperm(x.shape[0], device=x.device)
    return lam * x + (1 - lam) * x[i], lam * y + (1 - lam) * y[i]


# ----------------------------------------------------------------------------- predição / agregação
@torch.no_grad()
def predict_slices(model, loader, dev):
    model.eval(); rows = []
    for x, y, pid in loader:
        with torch.autocast(device_type=dev.type, enabled=dev.type == "cuda"):
            lo = model(normalize(x.to(dev))).squeeze(-1).float()
        pr = torch.sigmoid(lo).cpu().numpy()
        rows += [(p, float(q), float(t)) for p, q, t in zip(pid, pr, y.numpy())]
    return pd.DataFrame(rows, columns=["patient_id", "prob", "label"])


def aggregate_patient(df):
    g = df.groupby("patient_id").agg(prob=("prob", "mean"), label=("label", "first")).reset_index()
    return g


def eval_split(model, vols, ids, labels, cfg, dev):
    ds = SliceData(vols, ids, labels, False, cfg)
    dl = torch.utils.data.DataLoader(ds, batch_size=64, shuffle=False, num_workers=2)
    return aggregate_patient(predict_slices(model, dl, dev))


# ----------------------------------------------------------------------------- features / linear probe
@torch.no_grad()
def extract_features(model, vols, ids, labels, cfg, dev):
    model.eval(); ds = SliceData(vols, ids, labels, False, cfg)
    dl = torch.utils.data.DataLoader(ds, batch_size=64, shuffle=False, num_workers=2)
    if not hasattr(model, "forward_head"):          # torchvision (RadImageNet): remove a camada final
        model.fc = nn.Identity()
    F_, P, Y = [], [], []
    for x, y, pid in dl:
        f = model.forward_head(model.forward_features(normalize(x.to(dev))), pre_logits=True) \
            if hasattr(model, "forward_head") else model(normalize(x.to(dev)))
        F_.append(f.float().cpu()); P += list(pid); Y.append(y)
    return torch.cat(F_), np.array(P), torch.cat(Y)


_FEAT_CACHE = {}


def train_linear_probe(model, vols, splits, cfg, dev):
    """Backbone CONGELADO: extrai características 1x e treina só uma camada linear (sementes variam init/ordem).
    As características (determinísticas) são reaproveitadas entre sementes do mesmo modelo, na mesma sessão."""
    key = (cfg.model, cfg.channels, cfg.seqs, tuple(len(splits[s]) for s in ("train", "val", "test")))
    if key not in _FEAT_CACHE:
        _FEAT_CACHE.clear()                                   # guarda só o modelo atual (memória)
        _FEAT_CACHE[key] = {s: extract_features(model, vols, splits[s]["patient_id"].tolist(), splits[s]["label"].tolist(), cfg, dev)
                            for s in ("train", "val", "test")}
    feats = _FEAT_CACHE[key]
    Xtr, _, ytr = feats["train"]; mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    head = nn.Linear(Xtr.shape[1], 1).to(dev)
    opt = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=1e-2)
    best = (-1, None, None)
    ztr = ((Xtr - mu) / sd).to(dev); ytr = ytr.to(dev)
    def pat_pred(s):
        X, P, Y = feats[s]
        with torch.no_grad():
            pr = torch.sigmoid(head(((X - mu) / sd).to(dev))).squeeze(-1).cpu().numpy()
        d = pd.DataFrame({"patient_id": P, "prob": pr, "label": Y.numpy()}); return aggregate_patient(d)
    for ep in range(cfg.epochs * 8):
        head.train(); perm = torch.randperm(len(ztr), device=dev)
        for i in range(0, len(perm), cfg.batch_size * 4):
            b = perm[i:i + cfg.batch_size * 4]
            loss = F.binary_cross_entropy_with_logits(head(ztr[b]).squeeze(-1), ytr[b])
            opt.zero_grad(); loss.backward(); opt.step()
        v = pat_pred("val"); a = safe_auc(v["label"], v["prob"])
        if a > best[0]:
            best = (a, {k: t.clone() for k, t in head.state_dict().items()}, ep)
    head.load_state_dict(best[1])
    return {s: pat_pred(s) for s in ("train", "val", "test")}, best[2], {"head": best[1], "mu": mu, "sd": sd}


# ----------------------------------------------------------------------------- fine-tuning
def run_finetune(cfg, vols, splits, dev, weights_dir=None, init_head=None):
    set_seed_all(cfg.seed)
    model = build_model(cfg.model).to(dev)
    groups, mx = param_groups(model, cfg)
    opt = torch.optim.AdamW(groups)
    tr = splits["train"]
    ds = SliceData(vols, tr["patient_id"].tolist(), tr["label"].tolist(), True, cfg)
    g = torch.Generator(); g.manual_seed(cfg.seed)
    scaler = torch.amp.GradScaler(enabled=dev.type == "cuda")
    best = {"auc": -1, "ep": -1, "state": None}; hist = []
    for ep in range(cfg.epochs):
        if cfg.strategy == "gradual":
            set_trainable(model, mx, max(mx - ep, 0))      # ep0: só cabeça; depois descongela um grupo por época
        ds.set_epoch(ep)
        dl = torch.utils.data.DataLoader(ds, batch_size=cfg.batch_size, shuffle=True, num_workers=2,
                                         drop_last=True, generator=g)
        model.train(); tl = 0; nb = 0
        for bi, (x, y, _) in enumerate(dl):
            f = lr_factor(ep + bi / len(dl), cfg)
            for gp in opt.param_groups:
                gp["lr"] = gp["base_lr"] * f
            x, y = x.to(dev), y.to(dev)
            x = augment_batch(x, cfg.aug)
            if cfg.aug == "geom_mixup":
                x, y = mixup(x, y)
            with torch.autocast(device_type=dev.type, enabled=dev.type == "cuda"):
                lo = model(normalize(x)).squeeze(-1)
            loss = F.binary_cross_entropy_with_logits(lo.float(), y)
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward()
            scaler.unscale_(opt); nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); tl += loss.item(); nb += 1
        v = eval_split(model, vols, splits["val"]["patient_id"].tolist(), splits["val"]["label"].tolist(), cfg, dev)
        a = safe_auc(v["label"], v["prob"]); hist.append({"epoch": ep, "train_loss": tl / max(nb, 1), "val_auc": a})
        if a > best["auc"]:       # época escolhida SOMENTE na validação
            best = {"auc": a, "ep": ep, "state": {k: t.detach().cpu().clone() for k, t in model.state_dict().items()}}
    model.load_state_dict(best["state"])
    preds = {s: eval_split(model, vols, splits[s]["patient_id"].tolist(), splits[s]["label"].tolist(), cfg, dev)
             for s in ("train", "val", "test")}
    if weights_dir:
        os.makedirs(weights_dir, exist_ok=True)
        torch.save({"cfg": asdict(cfg), "state": best["state"]}, os.path.join(weights_dir, cfg.run_id + ".pt"))
    return preds, best["ep"], pd.DataFrame(hist), model


def set_seed_all(seed):
    C.set_seed(seed)


# ----------------------------------------------------------------------------- orquestração
def run_experiment(cfg, vols, splits, out_dir, weights_dir=None, force=False):
    """Roda 1 configuração/semente; salva predições por paciente e resumo. Retoma se já existir."""
    os.makedirs(out_dir, exist_ok=True)
    pred_path = os.path.join(out_dir, f"pred__{cfg.run_id}.csv")
    if os.path.isfile(pred_path) and not force:
        return pd.read_csv(pred_path)
    dev = device(); t0 = time.time()
    if cfg.regime == "linear_probe":
        set_seed_all(cfg.seed); model = build_model(cfg.model).to(dev)
        preds, ep, state = train_linear_probe(model, vols, splits, cfg, dev); hist = None
        n_tot = sum(p.numel() for p in model.parameters()); n_tr = state["head"]["weight"].numel() + 1
        if weights_dir:
            os.makedirs(weights_dir, exist_ok=True)
            torch.save({"cfg": asdict(cfg), **state}, os.path.join(weights_dir, cfg.run_id + ".pt"))
    else:
        preds, ep, hist, mdl = run_finetune(cfg, vols, splits, dev, weights_dir)
        n_tot = sum(p.numel() for p in mdl.parameters()); n_tr = n_tot
    thr = choose_threshold(preds["val"]["label"].values, preds["val"]["prob"].values)   # limiar só na validação
    rows = []
    for s, d in preds.items():
        rows.append(d.assign(split=s, run_id=cfg.run_id, thr_val=thr, best_epoch=ep, **{k: v for k, v in asdict(cfg).items()}))
    out = pd.concat(rows); out.to_csv(pred_path, index=False)
    import json
    json.dump({"run_id": cfg.run_id, "params_total": int(n_tot), "params_treinaveis": int(n_tr), "segundos": round(time.time() - t0, 1),
               "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu", "epochs": cfg.epochs,
               "batch_size": cfg.batch_size, "base_lr": cfg.base_lr}, open(os.path.join(out_dir, f"cost__{cfg.run_id}.json"), "w"))
    if hist is not None:
        hist.to_csv(os.path.join(out_dir, f"hist__{cfg.run_id}.csv"), index=False)
    print(f"{cfg.run_id}: val AUC={safe_auc(preds['val']['label'], preds['val']['prob']):.3f} "
          f"({time.time() - t0:.0f}s, melhor época {ep})")
    return out


class LinearProbeModel(nn.Module):
    """Backbone congelado + cabeça linear (para explicabilidade do regime linear probe)."""
    def __init__(self, backbone, head, mu, sd):
        super().__init__()
        self.backbone, self.head = backbone, head
        self.register_buffer("mu", mu); self.register_buffer("sd", sd)
        self.tv = not hasattr(backbone, "forward_head")
        if self.tv: backbone.fc = nn.Identity()
    def forward(self, x):
        f = self.backbone(x) if self.tv else self.backbone.forward_head(self.backbone.forward_features(x), pre_logits=True)
        return self.head((f - self.mu) / self.sd)
    def __getattr__(self, name):
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self.__dict__["_modules"]["backbone"], name)


def load_model_from_run(path, dev=None, radimagenet_weights=None):
    """Reconstrói (cfg, modelo em eval com saída = logit) a partir de weights/<run_id>.pt, sem retreinar."""
    dev = dev or device(); ck = torch.load(path, map_location="cpu"); cfg = RunCfg(**ck["cfg"])
    # linear probe: o backbone é o PRÉ-TREINADO (congelado) — só a cabeça/mu/sd estão no arquivo; fine-tuning: pesos completos no arquivo
    bb = build_model(cfg.model, pretrained=(cfg.regime == "linear_probe"), radimagenet_weights=radimagenet_weights)
    if cfg.regime == "linear_probe":
        head = nn.Linear(ck["head"]["weight"].shape[1], 1); head.load_state_dict(ck["head"])
        m = LinearProbeModel(bb, head, ck["mu"], ck["sd"])
    else:
        bb.load_state_dict(ck["state"]); m = bb
    return cfg, m.to(dev).eval()
