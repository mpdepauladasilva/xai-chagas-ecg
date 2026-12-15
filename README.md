# Fidelidade e robustez de IG e Occlusion na triagem de Chagas por ECG

Código, execução e resultados do protocolo descrito no artigo
*"Avaliação da Fidelidade e Robustez de Métodos de Inteligência Artificial Explicável na Triagem da
Doença de Chagas por Eletrocardiogramas"* (PPGEE/UFAM). Integrated Gradients (IG) e Occlusion são
comparados de forma pareada sobre o conjunto congelado de 15 ResNet1d de Jidling et al. (2023),
em ECGs de 12 derivações do CODE-15% com rótulos de Chagas do desafio PhysioNet 2025.

> Resultados: ver [`RESULTS.md`](RESULTS.md) (gerado a partir de `results/summary.json`).

## Descrição

Um classificador de ECG pode indicar quem deve fazer o exame sorológico para Chagas, mas não diz **em que parte do
sinal** baseou sua decisão. Métodos de explicabilidade (XAI) produzem esse mapa de relevância — porém cada método pode
gerar um mapa diferente, e um mapa bonito não é garantia de que reflete o que o modelo realmente usa.

Este projeto mede, de forma quantitativa e pareada (mesmo modelo, mesmos pacientes, mesmas perturbações), três
propriedades de dois explicadores de famílias distintas:

- **Integrated Gradients (IG)** — família de *gradientes*: integra o gradiente da saída ao longo do caminho entre um
  sinal nulo e o ECG;
- **Occlusion** — família de *perturbação*: apaga uma janela de 160 ms de uma derivação e mede quanto a saída cai.

| Propriedade | Pergunta | Como é medida |
|---|---|---|
| **Fidelidade** | As regiões apontadas são mesmo as que sustentam a decisão? | Apagar as janelas mais relevantes deve derrubar a saída mais do que apagar janelas ao acaso (ganho F sobre 20 ordens aleatórias) |
| **Robustez** | O mapa muda se o ECG tiver um pouco de ruído? | Correlação de Spearman entre o mapa original e o mapa com ruído gaussiano ou deriva de linha de base (1–5 % do RMS) |
| **Custo** | Quanto custa gerar uma explicação? | Tempo por mapa na GPU |

O modelo não é treinado nem alterado: usa-se o ensemble público de 15 ResNet1d de Jidling et al. (2023).

**Principais achados (n = 80):** IG e Occlusion são praticamente equivalentes em fidelidade (F ≈ 0,22, muito acima
do acaso); IG é ~4,4× mais rápido e numericamente consistente; Occlusion é um pouco mais estável sob ruído gaussiano;
os mapas concordam de forma moderada a alta (Spearman 0,76). Detalhes e intervalos de confiança em
[`RESULTS.md`](RESULTS.md).

## Esquema do método

![Esquema do método](paper/figuras/esquema_metodo.png)

*Figura do artigo. Abaixo, a mesma sequência em diagrama detalhado.*

```mermaid
flowchart TB
    subgraph D["1 · Dados e amostra"]
        D1["CODE-15% (WFDB, PhysioNet 2025)<br/>342.755 exames · 233.220 pacientes"]
        D2["1 exame por paciente<br/>sorteio com semente 42"]
        D3["Amostra: 80 pacientes (40 Chagas / 40 não)<br/>piloto aninhado: 20"]
        D4["Entrada 12 × 4096 · 400 Hz<br/>preenchimento centralizado · região útil"]
        D1 --> D2 --> D3 --> D4
    end

    subgraph M["2 · Classificador congelado"]
        M1["Ensemble de 15 ResNet1d<br/>(Jidling et al., pesos Zenodo)"]
        M2["p(x) = média das sigmoides"]
        M3["classe c = 1[p > 0,71]<br/>(0,60 = sensibilidade)"]
        M4["função explicada<br/>s_c(x) = c·p + (1−c)(1−p)"]
        M1 --> M2 --> M3 --> M4
    end

    subgraph X["3 · Explicadores (Captum)"]
        X1["Integrated Gradients<br/>64 passos Gauss–Legendre<br/>referência nula"]
        X2["Occlusion<br/>1 derivação × 64 amostras (160 ms)<br/>referência nula"]
        X3["Mapa por janela<br/>12 derivações × 64 janelas = 768"]
        X1 --> X3
        X2 --> X3
    end

    subgraph A["4 · Avaliação pareada"]
        A1["Fidelidade<br/>mascarar 5–30% das janelas mais relevantes<br/>vs 20 ordens aleatórias → ganho F<br/>(referência zero e mediana)"]
        A2["Robustez<br/>ruído gaussiano e deriva 0,3 Hz<br/>1/3/5% do RMS · 5 realizações<br/>→ Spearman original × perturbado"]
        A3["Custo<br/>tempo por mapa na GPU"]
        A4["Completude do IG<br/>Σ atribuições = s_c(x) − s_c(0)"]
    end

    S["5 · Estatística<br/>diferença IG − Occlusion por paciente<br/>bootstrap pareado (2.000) · IC 95%"]

    D4 --> M1
    M4 --> X1
    M4 --> X2
    X3 --> A1
    X3 --> A2
    X3 --> A3
    X1 --> A4
    A1 --> S
    A2 --> S
    A3 --> S
    A4 --> S
```

### Como ler a fidelidade

```mermaid
flowchart LR
    E["ECG original<br/>s_c(x) = 0,80"] --> R["ordenar as janelas<br/>pela relevância do mapa"]
    R --> Q1["apagar as 5% mais relevantes<br/>s_c = 0,57 → queda 0,23"]
    R --> Q2["apagar 5% ao acaso<br/>s_c = 0,78 → queda 0,02"]
    Q1 --> F["Fidelidade = área da queda do explicador<br/>menos a área da queda aleatória"]
    Q2 --> F
```

Um explicador fiel aponta janelas cuja remoção derruba a saída muito mais rápido do que remover janelas ao acaso
(valores ilustrativos, próximos das médias observadas). Como o próprio Occlusion já usa mascaramento, a avaliação é
repetida com uma segunda referência (mediana de cada derivação) para não favorecê-lo.

## Resultados

80 pacientes distintos do CODE-15% (40 com Chagas autodeclarada, 40 sem). Valores entre colchetes são intervalos de
confiança de 95% (bootstrap pareado por paciente). Tabelas completas em [`RESULTS.md`](RESULTS.md).

### O modelo funciona como esperado

Antes de explicar o modelo, foi verificado que ele foi carregado corretamente: em 2.000 pacientes que não entraram no
estudo das explicações, a AUROC foi **0,74**, com especificidade de **93%** no limiar de triagem (0,71) — compatível
com o artigo original (0,80 na validação interna, com rótulos sorológicos). Nenhum resultado abaixo depende de o modelo
ser bom; ele apenas precisa ser o modelo publicado.

### 1. Fidelidade — os dois métodos apontam regiões que o modelo realmente usa

![Curvas de degradação](results/figures/degradation_full80.png)

*Queda da saída do modelo à medida que se apagam as janelas consideradas mais relevantes (azul: IG; vermelho:
Occlusion) ou janelas ao acaso (cinza). À esquerda, janelas apagadas com zeros; à direita, com a mediana de cada derivação.*

- Apagar só **5%** das janelas apontadas pelos explicadores derruba a saída em **≈ 0,23**; apagar 5% ao acaso, em
  apenas **≈ 0,02** — os mapas são **cerca de 10 vezes mais informativos que o acaso**.
- Ganho de fidelidade: **IG 0,226** [0,197; 0,255] e **Occlusion 0,219** [0,191; 0,248]; positivo em 95–99% dos pacientes.
- **Empate técnico.** Esperava-se que o Occlusion levasse vantagem, porque a avaliação apaga janelas do mesmo jeito que
  ele. Isso **não aconteceu**: a diferença (−0,007) é pequena e, quando significativa, favorece o IG. Trocar o zero
  pela mediana não muda a conclusão.
- Ordenar as janelas **pelo sinal** (evidência a favor da decisão) funciona melhor que pelo valor absoluto
  (0,226 vs 0,180): misturar regiões que aumentam e que diminuem a saída piora a explicação.

### 2. Robustez — o Occlusion é um pouco mais estável ao ruído

![Robustez](results/figures/robustness_full80.png)

*Semelhança (Spearman) entre o mapa do ECG original e o mapa do mesmo ECG com ruído. 1,00 = mapa idêntico.*

- Os dois métodos são **muito estáveis**: correlação ≥ 0,94 em todas as condições.
- Com **ruído gaussiano** (chiado de alta frequência), o IG oscila mais: a 5% do sinal, **0,942 (IG) vs 0,965
  (Occlusion)**. O Occlusion avalia janelas inteiras de 160 ms, o que "amortece" o ruído; o IG soma gradientes amostra
  a amostra, que reagem mais a ele.
- Com **deriva de linha de base** (oscilação lenta, como respiração), os dois ficam praticamente inalterados (≥ 0,986).
- O ruído quase nunca mudou a decisão do modelo (no máximo 1,2% dos casos, no nível mais alto).

### 3. Custo — o IG é cerca de 4 vezes mais rápido

| Método | Tempo por mapa (mediana, GPU RTX 8000) |
|---|---|
| Integrated Gradients | **0,78 s** |
| Occlusion | **3,42 s** (4,4× mais lento) |

O IG também traz uma checagem matemática embutida (*completude*: as atribuições somam a variação da saída). O erro foi
menor que 0,001 em **todos** os 80 exames, ou seja, as explicações do IG são numericamente confiáveis com 64 passos.

### 4. Os dois métodos concordam, mas não são intercambiáveis

- Correlação entre os mapas de IG e Occlusion: **0,76**; das 10% janelas mais relevantes, **71%** coincidem.
- Ambos concentram ≈ 40% da evidência nas derivações **I, II e aVR** e quase nada na **III** (≈ 3%).
- Divergências aparecem quando regiões do ECG **interagem** entre si: o IG divide o efeito da interação, o Occlusion o
  conta em cada janela (ver o teste analítico em `tests/`). Exemplo do paciente com maior divergência:

![Exemplo discordante](results/figures/example_discordante_full80.png)

*Cada derivação com dois mapas embaixo: IG (faixa superior; vermelho = favorece a decisão) e Occlusion (faixa inferior;
laranja = favorece a decisão), por janela de 160 ms.*

### 5. ECGs com e sem Chagas

![Casos com e sem Chagas](paper/figuras/casos_com_sem_chagas.png)

*Dois ECGs classificados corretamente. Faixas azuis: 5% das janelas mais relevantes pelo IG; marcas vermelhas na base:
pelo Occlusion. As setas mostram a janela que mais favorece e a que mais desfavorece a decisão. Embaixo, a queda da
saída deste ECG ao apagar as janelas indicadas.*

- **Com Chagas** (p = 0,90): a janela mais relevante está em **V6**, sobre o complexo QRS, e os dois métodos concordam;
  apagar 5% das janelas indicadas derruba a saída em 0,09 (acaso: 0,00).
- **Sem Chagas** (p = 0,07): a evidência se espalha de forma regular pelos batimentos de **I, II, aVR e V3**; apagar 5%
  das janelas derruba a saída em 0,28 (acaso: 0,02).

![Grupos com e sem Chagas](paper/figuras/grupos_com_sem_chagas.png)

*(a) Em quais derivações o modelo se apoia; (b) fidelidade por paciente; (c) estabilidade sob ruído gaussiano.*

- Nos ECGs **com Chagas**, a decisão se apoia mais nas **precordiais**: V6 (13,8% vs 5,3%), V1 e V4. Nos **sem
  Chagas**, em **I, II e aVR** (II: 16,0% vs 11,1%). Isso mostra o que sustenta cada decisão do modelo — não é um
  padrão diagnóstico validado.
- A fidelidade é parecida nos dois grupos e entre os métodos (0,21–0,24).
- A menor estabilidade do IG aparece sobretudo nos ECGs **sem Chagas** (0,914 vs 0,958 do Occlusion com 5% de ruído).

### Hipóteses avaliadas

| Hipótese | Resultado |
|---|---|
| Os dois explicadores são melhores que o acaso | ✅ Confirmada |
| O Occlusion é favorecido pela forma de avaliar | ❌ Refutada — empate, leve vantagem do IG |
| Ordenar pelo sinal é melhor que pelo valor absoluto | ✅ Confirmada |
| O IG converge com 64 passos | ✅ Confirmada |
| O Occlusion é mais estável que o IG | ✅ Confirmada (efeito pequeno, só com ruído gaussiano) |
| A estabilidade cai com mais ruído | ✅ Confirmada |
| O IG é mais barato | ✅ Confirmada (4,4×) |
| Os métodos concordam apenas parcialmente | ✅ Confirmada |

## Conclusões

1. **Os dois métodos explicam bem o modelo.** IG e Occlusion identificam regiões do ECG das quais o classificador de
   Chagas realmente depende, com fidelidade praticamente igual.
2. **Na prática, o IG é a melhor escolha padrão:** é ~4 vezes mais rápido, tem checagem de consistência embutida e não
   perde em fidelidade — vantajoso para auditar muitos exames.
3. **O Occlusion vale quando o sinal é ruidoso** ou quando se quer uma leitura direta ("o que acontece se eu apagar
   este trecho?"), pois seus mapas variam menos com ruído de alta frequência.
4. **Usar os dois juntos é informativo:** quando concordam, a explicação é mais confiável; quando divergem, há indício
   de interação entre regiões do sinal que merece inspeção.
5. **Limites:** estes resultados medem fidelidade **ao modelo**, não relevância **clínica**. Não há marcação de
   cardiologistas, os rótulos são autodeclarados, parte do CODE foi usada no treino do modelo e apagar uma derivação
   isolada pode gerar sinais pouco realistas. Os mapas servem para **auditar** o classificador, não para diagnosticar.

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
