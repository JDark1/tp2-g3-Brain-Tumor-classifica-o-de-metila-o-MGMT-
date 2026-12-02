"""DICOM -> volume canônico (LPS, 1 mm) -> cache uint8 (cortes, IMG_SIZE, IMG_SIZE) por sequência + partição por paciente."""
import glob, os
import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from scipy.optimize import linear_sum_assignment
from . import common as C


# ----------------------------------------------------------------------------- geometria
def canonicalize_volume(arrs, iop, ipps, pixel_spacing, slice_thickness=None):
    """Reorienta uma série (lista de cortes 2D) para o espaço do paciente LPS.

    Entradas: arrs  lista de arrays (r, c), em qualquer ordem
              iop   ImageOrientationPatient (6); iop[:3] = direção do índice de coluna c,
                    iop[3:] = direção do índice de linha r
              ipps  ImagePositionPatient de cada corte (mesma ordem de arrs)
              pixel_spacing  DICOM (espaço entre linhas, espaço entre colunas)
    Saída: vol (z, y, x) com z crescendo para superior, y para posterior, x para esquerda;
           spacing (sz, sy, sx) em mm; plane in {"axial","coronal","sagittal"} (plano de aquisição).
    """
    iop = np.asarray(iop, float)
    rowdir, coldir = iop[:3], iop[3:]          # rowdir: direção em que c cresce; coldir: em que r cresce
    normal = np.cross(rowdir, coldir)
    ipps = np.asarray(ipps, float)
    pos = ipps @ normal
    order = np.argsort(pos)
    vol = np.stack([np.asarray(arrs[i], np.float32) for i in order], axis=0)   # (k, r, c)
    pos = pos[order]
    dk = float(np.median(np.diff(pos))) if len(pos) > 1 else float(slice_thickness or 1.0)
    dk = abs(dk) if abs(dk) > 1e-6 else float(slice_thickness or 1.0)
    sp = np.array([dk, float(pixel_spacing[0]), float(pixel_spacing[1])])      # espaçamento por eixo do array
    # direções (em LPS) dos eixos do array (k, r, c); k cresce com 'normal' (ordenado por pos crescente)
    dirs = np.stack([normal, coldir, rowdir])                                  # (3 eixos do array, 3 eixos LPS)
    ri, ci = linear_sum_assignment(-np.abs(dirs))                              # eixo do array -> eixo LPS
    assign = dict(zip(ri, ci))
    perm = [None] * 3
    for a, t in assign.items():
        perm[t] = a
    vol = np.transpose(vol, perm)                                              # eixos (x, y, z)
    spx = sp[perm]
    for t in range(3):
        a = perm[t]
        if dirs[a, t] < 0:
            vol = np.flip(vol, axis=t)
    vol = np.ascontiguousarray(np.transpose(vol, (2, 1, 0)))                   # (z, y, x)
    spacing = (spx[2], spx[1], spx[0])
    plane = ["sagittal", "coronal", "axial"][assign[0]]                        # eixo LPS ao longo do qual os cortes variam
    return vol, spacing, plane


def resample_isotropic(vol, spacing, target=C.TARGET_SPACING, order=1):
    zf = [s / target for s in spacing]
    return ndi.zoom(vol, zf, order=order, mode="nearest")


def _square_resize(img, size):
    """Pad central para quadrado + redimensiona para size x size (campo de visão inteiro preservado; só a resolução cai)."""
    from skimage.transform import resize
    h, w = img.shape; s = max(h, w); sq = np.zeros((s, s), img.dtype)
    sq[(s - h) // 2:(s - h) // 2 + h, (s - w) // 2:(s - w) // 2 + w] = img
    return resize(sq, (size, size), order=1, anti_aliasing=True, preserve_range=True).astype(np.float32)


def volume_to_slices(vol, n_slices=C.N_SLICES, size=C.IMG_SIZE):
    """vol (z,y,x) isotrópico -> uint8 (todos os cortes, size, size). Nenhum corte é excluído (n_slices=None);
    intensidade normalizada por p1-p99 do tecido; a única redução é a de resolução no plano (para size x size)."""
    fg = vol > np.percentile(vol, 40)
    vals = vol[fg] if fg.any() else vol.ravel()
    p1, p99 = np.percentile(vals, [1, 99])
    if n_slices is None:
        idx = np.arange(vol.shape[0])
    else:
        idx = np.clip(np.round(np.linspace(0, vol.shape[0] - 1, n_slices)).astype(int), 0, vol.shape[0] - 1)
    out = np.zeros((len(idx), size, size), np.uint8)
    for i, z in enumerate(idx):
        s = np.clip((vol[z] - p1) / (p99 - p1 + 1e-6), 0, 1)
        out[i] = (np.clip(_square_resize(s, size), 0, 1) * 255).astype(np.uint8)
    return out


# ----------------------------------------------------------------------------- DICOM
def load_series(series_dir):
    import pydicom
    files = sorted(glob.glob(os.path.join(series_dir, "*.dcm")))
    dss = [pydicom.dcmread(f) for f in files]
    dss = [d for d in dss if hasattr(d, "ImageOrientationPatient") and hasattr(d, "ImagePositionPatient")]
    if len(dss) < 8:
        raise ValueError(f"série com poucos cortes válidos ({len(dss)})")
    # mantém a orientação majoritária
    key = lambda d: tuple(np.round(np.array(d.ImageOrientationPatient, float), 2))
    keys = [key(d) for d in dss]
    major = max(set(keys), key=keys.count)
    dss = [d for d, k in zip(dss, keys) if k == major]
    shp = max(set(d.pixel_array.shape for d in dss), key=[d.pixel_array.shape for d in dss].count)
    dss = [d for d in dss if d.pixel_array.shape == shp]
    d0 = dss[0]
    arrs = [d.pixel_array.astype(np.float32) * float(getattr(d, "RescaleSlope", 1)) +
            float(getattr(d, "RescaleIntercept", 0)) for d in dss]
    return canonicalize_volume(arrs, d0.ImageOrientationPatient,
                               [d.ImagePositionPatient for d in dss], d0.PixelSpacing,
                               getattr(d0, "SliceThickness", None))


def process_patient(pid, data_dir, cache_dir=None, modality=C.MODALITY, split_name="train", return_array=False):
    """Processa um paciente. Se cache_dir for dado, grava {pid}.npy (usado só no teste do nb 06); senão devolve o array."""
    sdir = os.path.join(data_dir, split_name, pid, modality)
    rec = {"patient_id": pid, "ok": False, "plane": None, "error": None, "n_dicom": len(glob.glob(os.path.join(sdir, "*.dcm")))}
    arr = None
    try:
        vol, spacing, plane = load_series(sdir)
        iso = resample_isotropic(vol, spacing)
        arr = volume_to_slices(iso)
        if cache_dir:
            np.save(os.path.join(cache_dir, f"{pid}.npy"), arr)
        rec.update(ok=True, plane=plane, n_slices=int(arr.shape[0]), sz=spacing[0], sy=spacing[1], sx=spacing[2], n_raw=vol.shape[0])
    except Exception as e:   # registra falhas em vez de esconder
        rec["error"] = f"{type(e).__name__}: {e}"
    return (rec, arr) if return_array else rec


def build_cache(data_dir, cache_dir, n_jobs=2, limit=None, shard_size=25, modality=C.MODALITY):
    """Cache de UMA sequência em POUCOS arquivos (shards .npz com ~25 pacientes): o Kaggle limita o nº de arquivos de saída."""
    from joblib import Parallel, delayed
    os.makedirs(cache_dir, exist_ok=True)
    labels = pd.read_csv(os.path.join(data_dir, "train_labels.csv"))
    labels["patient_id"] = labels["BraTS21ID"].astype(str).str.zfill(5)
    pids = labels["patient_id"].tolist()[:limit]
    recs = []
    for k in range(0, len(pids), shard_size):
        out = Parallel(n_jobs=n_jobs)(delayed(process_patient)(p, data_dir, None, modality, "train", True) for p in pids[k:k + shard_size])
        arrs = {r["patient_id"]: a for r, a in out if a is not None}
        shard = f"shard_{k // shard_size:03d}.npz"
        if arrs:
            np.savez(os.path.join(cache_dir, shard), **arrs)
        for r, a in out:
            r["shard"] = shard if a is not None else None; r["seq"] = modality; recs.append(r)
        print(f"[{modality}] {min(k + shard_size, len(pids))}/{len(pids)} pacientes", flush=True)
    meta = pd.DataFrame(recs).merge(labels[["patient_id", "MGMT_value"]], on="patient_id").rename(columns={"MGMT_value": "label"})
    meta.to_csv(os.path.join(cache_dir, "meta_cache.csv"), index=False)
    return meta


# ----------------------------------------------------------------------------- partição
def make_split(meta, seed=C.SPLIT_SEED, fracs=C.SPLIT_FRACS):
    """Partição estratificada por (rótulo x plano axial/não-axial), nível de paciente. Salvar em CSV e reutilizar."""
    from sklearn.model_selection import train_test_split
    m = meta[meta["ok"]].copy()
    m["strat"] = m["label"].astype(str) + "_" + (m["plane"] == "axial").astype(str)
    vc = m["strat"].value_counts()
    m.loc[m["strat"].map(vc) < 4, "strat"] = m["label"].astype(str)      # estratos raros -> só rótulo
    tr, rest = train_test_split(m, train_size=fracs[0], stratify=m["strat"], random_state=seed)
    v_frac = fracs[1] / (fracs[1] + fracs[2])
    rest_s = rest["strat"].where(rest["strat"].map(rest["strat"].value_counts()) >= 2, rest["label"].astype(str))
    va, te = train_test_split(rest, train_size=v_frac, stratify=rest_s, random_state=seed)
    out = pd.concat([tr.assign(split="train"), va.assign(split="val"), te.assign(split="test")])
    return out[["patient_id", "label", "plane", "split"]].sort_values("patient_id").reset_index(drop=True)


def _shard_map(cache_dir):
    m = pd.read_csv(os.path.join(cache_dir, "meta_cache.csv"), dtype={"patient_id": str})
    m = m[m["shard"].notna()] if "shard" in m else m.iloc[0:0]
    return dict(zip(m.patient_id, m["shard"]))


def get_volume(cache_dir, pid):
    """uint8 (cortes, H, W) de um paciente de UMA sequência (shard indicado em meta_cache.csv)."""
    f = os.path.join(cache_dir, f"{pid}.npy")
    if os.path.isfile(f):
        return np.load(f)
    with np.load(os.path.join(cache_dir, _shard_map(cache_dir)[pid])) as z:
        return z[pid]


def load_volumes(caches, ids, seqs=None):
    """{ "<paciente>|<sequência>": uint8 (cortes, H, W) }. `caches` = {sequência: pasta} (C.find_caches) ou uma pasta (T1wCE).
    Sequência ausente/corrompida de um paciente simplesmente não entra (fica registrada em falhas_cache_<SEQ>.csv)."""
    if isinstance(caches, str):
        caches = {C.MODALITY: caches}
    seqs = list(seqs) if seqs else [s for s in C.SEQUENCES if s in caches]
    ids = set(ids); out = {}
    for s in seqs:
        smap = _shard_map(caches[s]); by = {}
        for p in ids:
            if p in smap: by.setdefault(smap[p], []).append(p)
        for shard, ps in by.items():                      # abre cada shard 1x
            with np.load(os.path.join(caches[s], shard)) as z:
                for p in ps:
                    out[f"{p}|{s}"] = z[p]
    return out
