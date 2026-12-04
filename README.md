# Classificação da metilação do MGMT em RM de glioma — TP2 (transferência, aumento de dados e explicabilidade)

**Disciplina:** Tópicos Especiais em Sistemas de Informação — Prof. Me. Décio Gonçalves de Aguiar Neto
**Grupo G3:** Alex Oliveira Silva · Kaike Ferreira Alves · João Pedro Pereira Rabelo
**Desafio:** RSNA-MICCAI 2021 Brain Tumor Radiogenomic Classification (MGMT)

- Repositório: https://github.com/JDark1/tp2-g3-Brain-Tumor-classifica-o-de-metila-o-MGMT-
- Pesos treinados (Kaggle Dataset): https://www.kaggle.com/datasets/jppr12/tp2-g3-pesos
- Artigo do TP2: `artigo/TP2_G3_artigo.tex` (IEEEtran, modo conference)

## Resumo do TP2

Comparação, sob protocolo controlado, de modelos pré-treinados (ResNet-50, ConvNeXt-T, ViT-S, DINOv2-S e RadImageNet ResNet-50) nos regimes congelado (sondagem linear) e ajuste fino, com ablações de estratégia de ajuste fino e de aumento de dados, análise por subgrupo (plano de aquisição) e explicabilidade (Grad-CAM e oclusão). Os baselines do TP1 (trivial e GLCM + regressão logística; código e relatório do TP1 em repositório separado) foram retreinados nos mesmos pacientes.

- **Dados:** 585 pacientes do treino oficial, 4 sequências (FLAIR, T1w, T1wCE, T2w), todos os cortes. Nenhum dado foi subamostrado. Reduções (permitidas): resolução (cache 168 px, entrada 112 px), épocas (6), tamanho do modelo e formato (DICOM → `.npz` uint8).
- **Partição fixa por paciente:** 409 treino / 88 validação / 88 teste, estratificada por rótulo e plano de aquisição (semente 2026), em `results/data/particao_tp2_congelada.csv`. Época, limiar, estratégia e aumento foram escolhidos apenas na validação.
- **Avaliação:** o teste oficial não tem rótulos públicos. A avaliação principal é o *score* privado de submissão tardia no Kaggle (notebooks 06 e 06b); a partição interna fornece a análise estatística (IC por bootstrap de pacientes, DeLong, bootstrap pareado, correção de Holm).
- **Sementes:** 42, 43, 44 (treino); 2026 (partição).

### Resultados principais (AUC)

| Configuração | Partição (teste, n=88) | Kaggle privado |
|---|---|---|
| Baseline trivial | 0,50 | 0,50 |
| GLCM + reg. logística (TP1) | 0,48 | 0,52 |
| ResNet-50 congelada | 0,60 ± 0,01 | — |
| ResNet-50 ajuste fino (`geom`) | 0,66 ± 0,03 | — |
| Modelo final (ResNet-50, taxa constante, `geom_photo`, 3 sementes) | 0,64 ± 0,03 | 0,53 |

Tabelas completas, ICs e comparações pareadas: `results/05_estatistica/`. Nenhuma superioridade é afirmada: após a correção de Holm, nenhuma comparação pareada é significativa. A discrepância entre a partição e o teste oficial é discutida como limitação no artigo.

## Estrutura do repositório

```
.
├── README.md
├── requirements.txt            # dependências com versões
├── .gitignore
├── artigo/                     # fonte LaTeX do artigo do TP2 e figura de explicabilidade
├── tp2/
│   ├── src/tp2/                # módulos: data, models, explain, stats, common
│   ├── tests/                  # testes de estatística e de canonicalização (dados sintéticos)
│   ├── tools/                  # geradores dos notebooks
│   └── notebooks/              # notebooks 00 a 06c e 99
└── results/                    # tabelas, figuras e predições leves (sem pesos)
    ├── data/                   # partição congelada
    ├── 00_dados/  01_baseline_tp1/  02_congelados/  02_ajuste_fino/  02b_custo/
    ├── 03a_ablacao_ajuste_fino/  03b_ablacao_aumento/
    ├── 04_explicabilidade/  05_estatistica/  06_late_submission/
    └── runs/                   # predições por paciente (pred__*), custo e histórico por execução
```

## Como reproduzir

Os notebooks foram executados no Kaggle (GPU Tesla T4, Python 3.13). Cada saída vira *Input* do notebook seguinte. Os dados do desafio não estão no repositório: é preciso aceitar as regras da competição e anexá-la ao notebook.

| # | Notebook | Função |
|---|---|---|
| 00 | `tp2_00_data_cache_split` | DICOM das 4 sequências → LPS/1 mm → cortes; partição por paciente |
| 01 | `tp2_01_tp1_baseline_retrain` | retreina trivial e GLCM + reg. logística |
| 02 | `tp2_05a_marco_congelados`, `tp2_02_FT_A/B/SEL`, `tp2_02_transfer_main` | modelos congelados e ajuste fino, 3 sementes |
| 02b | `tp2_02b_benchmark_custo` | custo computacional |
| 03 | `tp2_03a_ablacao_finetuning`, `tp2_03b_ablacao_augmentation` | ablações de ajuste fino e de aumento |
| 04 | `tp2_04_explainability` | Grad-CAM, oclusão, deleção/inserção, aleatorização de pesos |
| 05 | `tp2_05_stats_report` | tabelas, ICs, DeLong, bootstrap pareado, Holm, subgrupo, erros |
| 06 | `tp2_06_kaggle_late_submission` | submissão tardia do modelo final |
| 06b | `tp2_06b_late_submission_baselines_tp1` | submissão tardia dos baselines |
| 06c | `tp2_06c_verificacao_pipeline` | confere o caminho de inferência na partição |
| 99 | `tp2_99_empacotar_github` | empacota os resultados leves |

**Regenerar tabelas e figuras sem retreinar:** execute `tp2_05_stats_report` com as predições de `results/runs/` (arquivos `pred__*`) como entrada; para recalcular as predições a partir dos pesos, baixe o Dataset de pesos (link acima) e use `REGEN=True` no mesmo notebook.

**Ambiente local (testes):**
```
pip install -r requirements.txt
python tp2/tests/test_stats.py
python tp2/tests/test_canonicalize_synthetic.py
```

## Mapa enunciado → código
| Exigência | Onde |
|---|---|
| Baselines TP1 retreinados no treino completo, mesma avaliação | nb 01 |
| ≥1 CNN, ≥1 ViT, ≥1 DINOv2, modelo médico se compatível; congelado × ajuste fino | nb 02 e 05a (RadImageNet: pesos de espelho de terceiros) |
| ≥3 variantes de ajuste fino (constante, agendador, LLRD/gradual) | nb 03a/03b |
| Aumento: principal × nenhum × alternativa, só no treino, grade visual | nb 03a/03b |
| ≥2 métodos de explicabilidade, critério de casos declarado antes, aleatorização de pesos, deleção/inserção, atalhos | nb 04 |
| ≥3 sementes, média±dp, IC95% bootstrap de pacientes, DeLong/bootstrap pareado, subgrupo, análise de erro, custo | nb 05 |
| Pesos + notebook que regenera tabelas sem retreinar | Dataset de pesos + nb 05 (`REGEN`) |

## Decisões a declarar no artigo
- **Conjunto de avaliação:** teste oficial sem rótulo público → **score privado da submissão tardia** (nb 06 e 06b; comprovante em `results/06_late_submission/`); métricas complementares na validação e na partição fixa 409/88/88 (`particao_tp2_congelada.csv`).
- **Atenuação do confundidor de plano:** todas as séries são reorientadas para o espaço LPS e reformatadas em cortes axiais; a diferença de resolução entre planos permanece (análise por subgrupo no nb 05).
- **Teste pequeno (~88 pacientes):** ICs largos; as comparações usam IC e testes pareados, não apenas a diferença de médias.
- **Baseline TP1:** mesma função GLCM (12 atributos), aplicada em todos os cortes canônicos e promediada por paciente (adaptação declarada).

## Arquivos que não estão no repositório
- Dados do desafio (DICOM) e caches `.npz`/`.npy` (~12 GB), por licença e tamanho.
- Pesos treinados: disponíveis no Dataset do Kaggle acima (licença registrada na página do Dataset). Os pesos pré-treinados originais seguem as licenças de `timm`, DINOv2 e RadImageNet (este último, por espelho de terceiros: `Lab-Rasool/RadImageNet`).

## Limitações conhecidas
- Teste de 88 pacientes: ICs largos; diferenças dentro do ruído são descritas como tais.
- Diferença entre o desempenho na partição (≈0,64–0,66) e no teste oficial (0,53) não explicada; pode refletir variância, seleção em conjunto pequeno ou diferença de distribuição.
- O RadImageNet não foi verificado quanto à inclusão de RM cerebral nem de dados do RSNA-MICCAI.
- Resolução, épocas e tamanho dos modelos reduzidos conforme permitido pelo enunciado.

## Itens não verificados (declarados como limitação)
1. RadImageNet (modelo médico, MIT; Mei et al., 2022, Radiology: AI 4(5):e210315): o repositório oficial (GitHub BMEII-AI/RadImageNet) distribui os pesos PyTorch por Google Drive; o espelho do Hugging Face (`Lab-Rasool/RadImageNet`, `ResNet50.pt`) é de **terceiros**. A base cobre CT, RM e US, 11 anatomias, 165 rótulos; não foi possível confirmar se inclui RM cerebral nem se viu dados do RSNA-MICCAI (declarar como limitação). A normalização usada (média/dp do ImageNet) vem do espelho, não do repositório oficial. O carregador (`load_radimagenet_resnet50`) aborta se qualquer peso do backbone não casar; o formato das chaves é suposição validada em tempo de execução. Transferência dupla (alternativa do enunciado) **não está implementada**.
2. Tag timm `vit_small_patch14_dinov2.lvd142m` existe (confirmado em busca); `img_size=168` (ViT-S/16 também com 168; o corte final de 8 px no patch é suposição a validar no smoke test).

## Uso de IA generativa
Os assistentes de IA Claude (Anthropic) e ChatGPT (OpenAI) foram usados como apoio. O Claude auxiliou no rascunho e na depuração do código dos notebooks e na organização das análises estatísticas. O ChatGPT auxiliou na redação do artigo e na conferência de resultados e referências. Todo o conteúdo técnico, as decisões metodológicas, os números e as referências foram revisados e validados pelos autores.

## Licença
Código sob licença MIT (ver `LICENSE`, se incluído). Os dados do desafio pertencem aos organizadores da competição e não são redistribuídos.
