# Resultados — IG × Occlusion no ensemble de Chagas (CODE-15%)

Execução concluída em 2026-12-14: 80 pacientes distintos (40 com rótulo positivo, 40 negativo), 1 exame por paciente,
piloto aninhado de 20 (10/10). GPU Quadro RTX 8000, torch 2.5.1+cu124, Captum 0.9.0. IC 95 % = bootstrap percentil
pareado com 2.000 reamostragens de pacientes. Números do piloto em `results/tables/*_pilot20.csv`; abaixo, amostra
ampliada (n = 80). Dados brutos: `results/summary.json` e `results/xai/per_exam/`.

## 1. Verificação do classificador

| Conjunto | n | AUROC ensemble | AUROC membros | τ = 0,71: sens / esp | τ = 0,60: sens / esp |
|---|---|---|---|---|---|
| Checagem independente (pacientes fora da amostra XAI) | 2000 (1000/1000) | 0,743 | 0,708–0,757 | 0,344 / 0,926 | 0,512 / 0,824 |
| Amostra XAI | 80 (40/40) | 0,783 | 0,734–0,804 | 0,525 / 0,850 | 0,575 / 0,800 |

Classe operacional na amostra: τ = 0,71 → 53 explicados como c = 0 e 27 como c = 1; τ = 0,60 → 49 / 31.
Wrapper ≡ caminho do `evaluate.py` original (|Δ| ≤ 1e‑6). Rótulos autodeclarados e parte do CODE no treino do modelo:
a AUROC não é validação externa.

## 2. Completude do IG (64 passos, Gauss–Legendre)

Erro |Σa − [s_c(x) − s_c(0)]|: mediana 7,2e‑5, máximo 9,9e‑4; **0/80 acima de 1e‑3** (nenhuma reexecução com 128 passos
foi necessária). Erro relativo mediano 1,7e‑4.

## 3. Fidelidade por degradação (F = A_m − Ā_aleatório; maior = melhor)

| τ | Referência | Ordenação | F_IG | F_Occ | Occ − IG (pareado) | % F>0 IG / Occ |
|---|---|---|---|---|---|---|
| 0,71 | zero | assinada | 0,226 [0,197; 0,255] | 0,219 [0,191; 0,248] | −0,007 [−0,017; 0,002] | 96 / 95 |
| 0,71 | zero | \|·\| | 0,180 [0,134; 0,225] | 0,172 [0,128; 0,215] | −0,008 [−0,016; −0,001] | 69 / 65 |
| 0,71 | mediana | assinada | 0,238 [0,211; 0,267] | 0,231 [0,205; 0,259] | −0,007 [−0,012; −0,001] | 99 / 98 |
| 0,71 | mediana | \|·\| | 0,195 [0,148; 0,241] | 0,186 [0,141; 0,229] | −0,009 [−0,015; −0,003] | 66 / 66 |
| 0,60 | zero | assinada | 0,233 [0,206; 0,260] | 0,226 [0,198; 0,254] | −0,007 [−0,017; 0,001] | 98 / 96 |
| 0,60 | mediana | assinada | 0,243 [0,216; 0,271] | 0,236 [0,209; 0,263] | −0,007 [−0,013; −0,001] | 99 / 98 |

Área do controle aleatório (τ = 0,71, zero): 0,047 [0,033; 0,066]. Curvas: `results/figures/degradation_full80.png`
— remover 5 % das janelas priorizadas reduz s_c em ≈ 0,23 (aleatório: ≈ 0,02); o efeito satura perto de 0,32 a 30 %.
Por classe explicada (descritivo, τ = 0,71, zero, assinada): c = 0 (n = 53) F_IG = 0,263, F_Occ = 0,263;
c = 1 (n = 27) F_IG = 0,154, F_Occ = 0,133.

## 4. Robustez (Spearman original × perturbado; comparações sem troca de classe; média por paciente primeiro)

| Perturbação | Nível | Troca de classe | Válidas | ρ_IG | ρ_Occ | Occ − IG |
|---|---|---|---|---|---|---|
| Gaussiano | 1 % | 0,0 % | 400/400 | 0,985 [0,975; 0,993] | 0,997 [0,996; 0,997] | 0,011 [0,004; 0,021] |
| Gaussiano | 3 % | 0,2 % | 399/400 | 0,959 [0,941; 0,974] | 0,982 [0,979; 0,985] | 0,023 [0,010; 0,041] |
| Gaussiano | 5 % | 1,2 % | 395/400 | 0,942 [0,919; 0,958] | 0,965 [0,960; 0,970] | 0,024 [0,010; 0,044] |
| Deriva 0,3 Hz | 1 % | 0,0 % | 400/400 | 0,999 [0,998; 0,999] | 0,999 [0,999; 0,999] | 0,001 [0,000; 0,001] |
| Deriva 0,3 Hz | 3 % | 0,0 % | 400/400 | 0,993 [0,992; 0,995] | 0,995 [0,995; 0,996] | 0,002 [0,001; 0,004] |
| Deriva 0,3 Hz | 5 % | 0,0 % | 400/400 | 0,986 [0,983; 0,988] | 0,989 [0,988; 0,991] | 0,003 [0,001; 0,006] |

Nenhum mapa constante (0 comparações indefinidas). Usando todas as entradas (inclusive com troca de classe) as
diferenças são praticamente iguais (gaussiano 5 %: 0,028 [0,012; 0,050]). Figura: `results/figures/robustness_full80.png`.
Com ruído gaussiano o IG tem também maior dispersão entre pacientes (IC mais largo), indicando poucos ECGs com queda
acentuada de estabilidade.

## 5. Custo computacional (por mapa, ensemble de 15 membros, após aquecimento)

IG: mediana 0,78 s (IIQ 0,77–0,81). Occlusion (768 janelas): mediana 3,42 s (IIQ 3,42–3,45).
Razão Occ/IG (mediana por paciente): **4,41 [4,37; 4,43]**. Valores semelhantes nos 2.400 pares de mapas sob perturbação (80 ECGs × 30 entradas).

## 6. Concordância IG × Occlusion (ECG original)

Spearman entre mapas: 0,763 [0,730; 0,794]; Jaccard das 10 % janelas mais relevantes: 0,710 [0,672; 0,746].
Exemplos mais concordante e mais discordante: `results/figures/example_{concordante,discordante}_full80.png`.
Fração da evidência positiva por derivação (média): os dois métodos concentram ≈ 40 % em I, II e aVR
(IG 14,0 / 13,5 / 12,9 %; Occ 14,3 / 14,7 / 13,2 %) e atribuem pouco a III (≈ 3 %).

## 7. Hipóteses

| # | Hipótese | Resultado (n = 80) | Veredito |
|---|---|---|---|
| H1 | Ambos superam o controle aleatório (F > 0) | F_IG = 0,226 e F_Occ = 0,219, IC longe de 0; F > 0 em 95–99 % dos pacientes | **Confirmada** |
| H2 | Occlusion é favorecido pela avaliação com a mesma referência (zero) | Occ − IG = −0,007 [−0,017; 0,002] com zero; com mediana −0,007 [−0,012; −0,001] (IG ligeiramente melhor) | **Refutada** — nenhuma vantagem do Occlusion; diferença pequena (≈ 3 % de F) e, quando significativa, a favor do IG |
| H3 | Ordenação assinada é mais fiel que por \|·\| | 0,226 vs 0,180 (IG); 0,219 vs 0,172 (Occ) | **Confirmada** — regiões de sinal negativo misturadas reduzem a degradação |
| H4 | IG converge com 64 passos (erro < 1e‑3) | 0/80 acima do limiar; mediana 7e‑5 | **Confirmada** |
| H5 | Occlusion é mais estável que IG sob perturbação | Diferença > 0 em todas as 6 condições; maior no ruído gaussiano (até +0,024) | **Confirmada**, efeito pequeno (ρ ≥ 0,94 nos dois) |
| H6 | Estabilidade diminui com o nível de perturbação | ρ_IG gaussiano 0,985 → 0,959 → 0,942; deriva 0,999 → 0,986 | **Confirmada** |
| H7 | IG é mais barato que Occlusion | 0,78 s vs 3,42 s (4,4×) | **Confirmada** |
| H8 | Os métodos concordam apenas parcialmente | ρ = 0,76, Jaccard top‑10 % = 0,71 | **Confirmada** — concordância moderada/alta, não intercambiáveis |

## 8. Leitura

Para este classificador e esta granularidade (janelas de 160 ms por derivação), **IG e Occlusion são praticamente
equivalentes em fidelidade**; a preocupação de que a degradação com referência zero favoreça o Occlusion não se
confirmou. O IG é ~4,4× mais barato e numericamente consistente (completude), enquanto o Occlusion é um pouco mais
estável a ruído de alta frequência — coerente com a média em janelas de 64 amostras feita pelo próprio mascaramento,
contra a soma de gradientes amostra a amostra do IG. Sob deriva de linha de base, os dois são quase invariantes.
A fidelidade é menor quando a classe explicada é a positiva (c = 1), o que sugere evidência mais distribuída nesses
ECGs. Esses resultados dizem respeito à fidelidade ao modelo, não à relevância clínica; não há anotação de especialista,
os rótulos são autodeclarados, e o mascaramento por derivação pode gerar entradas fora da distribuição.
