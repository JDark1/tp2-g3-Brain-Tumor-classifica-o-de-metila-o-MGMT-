"""Deriva os notebooks de ajuste fino (SMOKE, A, B, SEL) a partir do tp2_02_transfer_main.ipynb."""
import json, re, ast, os
os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "notebooks"))
def make(name, models, medical, regimes, title, smoke=False):
    nb = json.load(open('tp2_02_transfer_main.ipynb')); n = 0
    for c in nb['cells']:
        if c['cell_type'] != 'code': continue
        s = ''.join(c['source'])
        if 'REGIMES =' in s and 'SMOKE =' in s:
            s = re.sub(r'^SMOKE = \w+', f'SMOKE = {smoke}', s, flags=re.M)
            s = re.sub(r'^REGIMES = \[.*?\]', f'REGIMES = {json.dumps(regimes)}', s, flags=re.M)
            if models is not None: s = re.sub(r'^MODELS = \[.*?\]', f'MODELS = {json.dumps(models)}', s, flags=re.M)
            if medical is not None: s = re.sub(r'^USE_MEDICAL = \w+', f'USE_MEDICAL = {medical}', s, flags=re.M)
            c['source'] = s.splitlines(True); n += 1
    assert n == 1
    nb['cells'][0]['source'] = [f"# TP2 · 02 — {title}\n", "Mesmo código do `tp2_02_transfer_main`, com modelos e regimes já configurados. Reduções (permitidas): 6 épocas, rede em 112 px; ConvNeXt-T fica só nos resultados congelados (corte de custo, não é obrigatório pelo enunciado)."]
    for c in nb['cells']:
        if c['cell_type'] == 'code': ast.parse(''.join(c['source']))
    json.dump(nb, open(name, 'w'), ensure_ascii=False, indent=1)
make('tp2_02_SMOKE_finetune.ipynb', None, None, ["finetune"], "Teste rápido (SMOKE) do ajuste fino", smoke=True)
make('tp2_02_FT_A.ipynb', ["resnet50", "vit_small"], False, ["finetune"], "Ajuste fino A: ResNet-50 e ViT-S")
make('tp2_02_FT_B.ipynb', ["dinov2_small"], True, ["finetune"], "Ajuste fino B: DINOv2-S e RadImageNet")
make('tp2_02_FT_SEL.ipynb', ["resnet50", "vit_small", "dinov2_small"], True, ["linear_probe", "finetune"], "Seleção dos modelos (sem treinar; reaproveita A e B)")

def make03(name, run_strats, run_augs, title):
    nb = json.load(open('tp2_03_ablations.ipynb')); n = 0
    for c in nb['cells']:
        if c['cell_type'] != 'code': continue
        s = ''.join(c['source'])
        if s.startswith('import torch') and 'RUN_STRATS =' in s:
            s = re.sub(r'^RUN_STRATS = \w+', f'RUN_STRATS = {run_strats}', s, flags=re.M)
            s = re.sub(r'^RUN_AUGS = \w+', f'RUN_AUGS = {run_augs}', s, flags=re.M)
            c['source'] = s.splitlines(True); n += 1
    assert n == 1
    nb['cells'][0]['source'] = [f"# TP2 · 03 — {title}\n", "Mesmo código do `tp2_03_ablations`, com a parte a executar já escolhida."]
    for c in nb['cells']:
        if c['cell_type'] == 'code': ast.parse(''.join(c['source']))
    json.dump(nb, open(name, 'w'), ensure_ascii=False, indent=1)
make03('tp2_03a_ablacao_finetuning.ipynb', True, False, "Ablação A: estratégias de ajuste fino (LR constante, LR por camada)")
make03('tp2_03b_ablacao_augmentation.ipynb', False, True, "Ablação B: data augmentation (nenhuma, geom_photo)")
