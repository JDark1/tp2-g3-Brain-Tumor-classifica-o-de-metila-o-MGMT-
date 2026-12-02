"""Explicabilidade: Grad-CAM (gradiente), oclusão (perturbação), deleção/inserção, teste de aleatorização.
NÃO executado no ambiente de desenvolvimento (sem torch): validar no nb 04."""
import copy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import spearmanr
from .models import normalize


def target_layer(model, name):
    """Camada-alvo do Grad-CAM + função que converte a ativação em (B,C,h,w)."""
    if name in ("resnet50", "radimagenet_resnet50"):
        return model.layer4, lambda a: a
    if name == "convnext_tiny":
        return model.stages[-1], lambda a: a
    def vit_reshape(a):                                  # (B, N, C) -> (B, C, h, w), descarta tokens de prefixo
        B, N, Cc = a.shape; g = int(np.sqrt(N)); n_pre = N - g * g
        return a[:, n_pre:, :].transpose(1, 2).reshape(B, Cc, g, g)
    return model.blocks[-1].norm1, vit_reshape


def gradcam(model, name, x, sign=None):
    """x: (1,3,H,W) em [0,1]. Retorna mapa (H,W) em [0,1] para a classe PREVISTA (logit se p>=0,5; -logit se p<0,5).
    `sign` (+1/-1) fixa a classe-alvo (usado no teste de aleatorização, para não trocar de alvo)."""
    layer, reshape = target_layer(model, name); store = {}
    h1 = layer.register_forward_hook(lambda m, i, o: store.__setitem__("a", o))
    h2 = layer.register_full_backward_hook(lambda m, gi, go: store.__setitem__("g", go[0]))
    model.eval(); model.zero_grad()
    out = model(normalize(x)).squeeze()
    s = sign if sign is not None else (1 if out.item() >= 0 else -1)
    (s * out).backward()
    h1.remove(); h2.remove()
    a, g = reshape(store["a"].detach()), reshape(store["g"].detach())
    w = g.mean(dim=(2, 3), keepdim=True)
    cam = F.relu((w * a).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
    cam = cam - cam.min(); cam = cam / (cam.max() + 1e-8)
    return cam.cpu().numpy()


@torch.no_grad()
def occlusion(model, x, patch=32, stride=16, baseline=0.0):
    """Mapa de sensibilidade por oclusão: queda da probabilidade da classe PREVISTA ao ocultar cada janela
    (p se p>=0,5; 1-p caso contrário). Retorna (mapa em [0,1], p0 = probabilidade positiva original)."""
    model.eval(); H, W = x.shape[-2:]
    p0 = torch.sigmoid(model(normalize(x))).item(); sg = 1 if p0 >= 0.5 else -1
    sc = (lambda p: p) if sg == 1 else (lambda p: 1 - p)
    acc = np.zeros((H, W)); cnt = np.zeros((H, W)); xs = []; pos = []
    for i in range(0, H - patch + 1, stride):
        for j in range(0, W - patch + 1, stride):
            xo = x.clone(); xo[..., i:i + patch, j:j + patch] = baseline; xs.append(xo); pos.append((i, j))
    probs = []
    for k in range(0, len(xs), 64):
        probs += torch.sigmoid(model(normalize(torch.cat(xs[k:k + 64])))).squeeze(-1).cpu().tolist()
    for (i, j), p in zip(pos, probs):
        acc[i:i + patch, j:j + patch] += (sc(p0) - sc(p)); cnt[i:i + patch, j:j + patch] += 1
    m = acc / np.maximum(cnt, 1)
    return np.clip(m, 0, None) / (np.clip(m, 0, None).max() + 1e-8), p0


@torch.no_grad()
def deletion_insertion(model, x, heat, steps=20, baseline=0.0):
    """Curvas de deleção/inserção (Petsiuk et al., 2018). Retorna (auc_del, auc_ins, curva_del, curva_ins).
    Menor AUC de deleção e maior de inserção = mapa mais fiel ao modelo. Probabilidade da classe prevista originalmente."""
    model.eval(); H, W = heat.shape
    order = np.argsort(-heat.ravel()); n = len(order)
    p0 = torch.sigmoid(model(normalize(x))).item(); sign = 1 if p0 >= 0.5 else -1
    def score(img):
        p = torch.sigmoid(model(normalize(img))).item(); return p if sign == 1 else 1 - p
    ds, ins = [], []
    base_img = torch.full_like(x, baseline)
    for k in range(steps + 1):
        m = torch.zeros(H * W, device=x.device); m[order[:int(n * k / steps)]] = 1; m = m.view(1, 1, H, W)
        ds.append(score(x * (1 - m) + base_img * m)); ins.append(score(base_img * (1 - m) + x * m))
    t = np.linspace(0, 1, steps + 1)
    return float(np.trapz(ds, t)), float(np.trapz(ins, t)), ds, ins


def randomization_test(model, name, x, cam_fn, stages=("head", "last", "all"), n_rep=3, seed=1234):
    """Sanity check de Adebayo et al. (2018): aleatoriza pesos em cascata (topo -> base) e mede a correlação de Spearman
    entre o mapa original e o mapa do modelo aleatorizado (média de `n_rep` sorteios com sementes fixas => reprodutível).
    Mapa confiável => correlação cai. Mapa constante (correlação indefinida) conta como NaN, não como 0."""
    with torch.no_grad():
        s0 = 1 if model(normalize(x)).item() >= 0 else -1          # classe-alvo do modelo original (fixa em todo o teste)
    base = cam_fn(model, name, x, sign=s0).ravel()
    acc = {st: [] for st in stages}
    for rep in range(n_rep):
        torch.manual_seed(seed + rep)
        mdl = copy.deepcopy(model)
        mods = [m for m in mdl.modules() if isinstance(m, (nn.Linear, nn.Conv2d)) and len(list(m.children())) == 0]
        n = len(mods); cuts = {"head": max(n - 1, 0), "last": n // 2, "all": 0}
        for st in stages:                                  # cascata cumulativa
            for m in mods[cuts[st]:]:
                if hasattr(m, "reset_parameters"):
                    m.reset_parameters()
            r = cam_fn(mdl, name, x, sign=s0).ravel()
            acc[st].append(float(spearmanr(base, r).correlation) if (np.std(r) > 0 and np.std(base) > 0) else float("nan"))
        del mdl
    return {st: (float(np.nanmean(v)) if not np.all(np.isnan(v)) else float("nan")) for st, v in acc.items()}


def brain_mass_ratio(heat, img_uint8, thr=10):
    """Fração da massa do mapa que cai FORA do tecido (fundo/borda): indicador de atalho (shortcut)."""
    heat = heat / (heat.sum() + 1e-8); fg = img_uint8 > thr
    border = np.zeros_like(fg); b = 16; border[:b] = border[-b:] = True; border[:, :b] = border[:, -b:] = True
    return {"mass_outside_tissue": float(heat[~fg].sum()), "mass_border": float(heat[border].sum())}
