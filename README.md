# Fidelidade e robustez de IG e Occlusion na triagem de Chagas por ECG

Código, execução e resultados do protocolo descrito no artigo
*"Avaliação da Fidelidade e Robustez de Métodos de Inteligência Artificial Explicável na Triagem da
Doença de Chagas por Eletrocardiogramas"* (PPGEE/UFAM). Integrated Gradients (IG) e Occlusion são
comparados de forma pareada sobre o conjunto congelado de 15 ResNet1d de Jidling et al. (2023),
em ECGs de 12 derivações do CODE-15% com rótulos de Chagas do desafio PhysioNet 2025.

> Resultados: ver [`RESULTS.md`](RESULTS.md) (gerado a partir de `results/summary.json`).

## Estrutura

```
src/xaichagas/     data.py (WFDB, preenchimento, região útil) · model.py (ensemble congelado)
                   xai.py (Captum IG/Occlusion, janelas, degradação, perturbações) · stats.py (bootstrap)
scripts/           01_select_sample.py → 02_verify_model.py → 03_run_xai.py → 04_analyze.py
tests/             testes de infraestrutura + caso analítico (s = 0,2 + 0,1u + 0,3uv − 0,1w)
results/           selection/ · verification/ · xai/per_exam/ (JSON + NPZ por exame) · tables/ · figures/
run_all.sh         reprodução completa
```

## Reprodução

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh && source ~/.local/bin/env
uv venv --python 3.10 .venv
uv pip install --python .venv/bin/python --index-strategy unsafe-best-match -r requirements.txt
bash run_all.sh       # baixa código/pesos originais, testa, seleciona, verifica, explica e analisa
```

Dados esperados (caminhos ajustáveis por argumento):
`~/mateus-de-paula/Dataset/Dataset-Chagas/code15_output/exams_part*/<exam_id>.{hea,dat}` (CODE-15% convertido pelo
`prepare_code15_data.py` do desafio PhysioNet 2025), `code15_chagas_labels.csv` (rótulos do desafio) e
`exams.csv` do CODE-15% (`code15_exams_raw.csv`).

Modelo: pesos de Jidling et al. — Zenodo [10.5281/zenodo.7371624](https://zenodo.org/record/7371624)
(`models.zip`, MD5 `1d934b5aac62895b8ba89e6acb2fd80c`), arquitetura original de
[carji475/ecg-chagas](https://github.com/carji475/ecg-chagas) sem modificações. Usa-se a variante `all`
(treinada com todos os positivos; `ccc_train=False` em `run_code.py`). Os hashes SHA-256 de cada membro ficam em
`results/verification/verification.json`.

## Protocolo implementado (conforme o artigo)

| Item | Implementação |
|---|---|
| Seleção | 1 exame por paciente sorteado (semente 42), antes de qualquer explicação; 40 por rótulo (amostra ampliada, 80) com piloto aninhado de 10 por rótulo (20). Exclusões registradas em `results/selection/selection_log.json` |
| Entrada | 12 × 4096, 400 Hz, float32, escala nativa, sem normalização por exame |
| Linha de base | p(x) = média das sigmoides dos 15 membros; τ = 0,71 (principal) e 0,60 (sensibilidade); s_c(x) = c·p + (1−c)(1−p), c fixo pelo ECG original |
| IG | Captum, Gauss–Legendre, 64 passos, referência nula; erro de completude registrado; reexecução com 128 passos se > 1e‑3 |
| Occlusion | Captum, janela 1 derivação × 64 amostras (160 ms), passo 64, referência nula; valor da janela = média (recupera s(x) − s(x∖W)) |
| Granularidade | 12 × 64 = 768 janelas; só janelas que interceptam a região útil estimada são elegíveis |
| Fidelidade | Mascaramento cumulativo de q ∈ {0; 0,05; 0,10; 0,20; 0,30} das janelas (⌈q·N⌉), ordenação assinada (principal) e por |·|; área normalizada por trapézios; F = A_m − média de 20 permutações aleatórias compartilhadas; referência zero e mediana por derivação |
| Robustez | Ruído gaussiano e deriva senoidal 0,3 Hz (fase aleatória), 1/3/5 % do RMS útil por derivação, 5 realizações com sementes registradas, nulas no preenchimento; Spearman (postos médios) na grade elegível; mapas constantes = indefinidos; taxa de troca de classe reportada à parte |
| Custo | tempo por mapa após aquecimento, com `cuda.synchronize`, ordem dos métodos alternada entre pacientes |
| Estatística | diferenças pareadas por paciente; IC 95 % por bootstrap percentil (2.000 reamostragens de pacientes) |

### Desvios e decisões de implementação (relatar no artigo)

1. **Formato dos dados.** Os sinais vêm dos registros WFDB gerados pelo `prepare_code15_data.py` do desafio
   PhysioNet 2025 (e não diretamente do HDF5). Esse script **remove as linhas nulas em todas as derivações nas
   bordas** e quantiza os valores a 1/1000 da unidade (16 bits, ganho 1000). Como o CODE-15% original centraliza
   os traçados curtos com zeros dos dois lados (ex.: 2800 → 648 + 2800 + 648), a entrada de 4096 amostras é
   reconstruída por **preenchimento centralizado** (`left = (4096 − L) // 2`). A região útil estimada coincide,
   por construção, com o trecho não nulo.
2. **Verificação do modelo.** Não há HDF5 original disponível localmente; a equivalência foi verificada entre o
   wrapper do ensemble e o caminho de inferência do `evaluate.py` original (`model(traces)` → `Sigmoid`), membro
   a membro (|Δ| ≤ 1e‑6), e a escala da entrada foi validada pela AUROC em 2000 pacientes não usados nas
   explicações.
3. **Limiar 0,60.** Como s_{1−c} = 1 − s_c, as atribuições para a classe alternativa são exatamente o negativo das
   principais; os mapas não são recalculados, apenas a degradação (com as mesmas permutações).
4. **Robustez.** Os mapas sob perturbação são calculados para todas as 30 entradas perturbadas por ECG; a
   estimativa principal usa apenas as comparações sem troca de classe (τ = 0,71), e a estimativa com todas as
   entradas é reportada como secundária.

## Licenças e dados

Código deste repositório: MIT. Pesos e código originais: CC-BY-4.0 / licença do repositório de origem (não
redistribuídos aqui; baixados por `run_all.sh`). CODE-15%: CC-BY-4.0 (os NPZ em `results/xai/per_exam` contêm os
80 sinais analisados para permitir refazer as figuras).
