# Experimentos finais

Este diretório reúne os resultados finais da integração entre representações
tradicionais e o MOVE. Até esta versão foram produzidas **tabelas, não gráficos**.

No Covers80, o MOVE isolado alcançou MAP 0,914992. O maior valor observado foi
MAP 0,932686 com MFCC-SSM + MOVE e média ponderada predefinida. A comparação
principal, regressão logística nas três representações contra MOVE isolado, não
mostrou diferença estatisticamente significativa: ΔMAP +0,005660, IC95%
[−0,005729; +0,018045], p de Wilcoxon corrigido por Holm 0,297952.

## Condições no Covers80

Cada condição possui 160 queries, em cinco folds externos agrupados por obra.
Como existe uma versão relevante por query, MAP e MRR coincidem.

| Representações | Estratégia | MAP/MRR | Recall@1 | Recall@5 | Recall@10 |
|---|---|---:|---:|---:|---:|
| MFCC-SSM | Individual | 0,589202 | 0,506250 | 0,650000 | 0,787500 |
| Chroma temporal | Individual | 0,638840 | 0,575000 | 0,725000 | 0,768750 |
| MOVE | Individual | 0,914992 | 0,887500 | 0,956250 | 0,968750 |
| MFCC-SSM + Chroma temporal | Média | 0,716362 | 0,650000 | 0,762500 | 0,862500 |
| MFCC-SSM + Chroma temporal | Média ponderada | 0,716362 | 0,650000 | 0,762500 | 0,862500 |
| MFCC-SSM + Chroma temporal | Regressão logística | 0,703009 | 0,637500 | 0,762500 | 0,862500 |
| MFCC-SSM + MOVE | Média | 0,911580 | 0,868750 | 0,968750 | 0,975000 |
| **MFCC-SSM + MOVE** | **Média ponderada** | **0,932686** | **0,900000** | **0,975000** | **0,981250** |
| MFCC-SSM + MOVE | Regressão logística | 0,920794 | 0,887500 | 0,968750 | 0,981250 |
| Chroma temporal + MOVE | Média | 0,887404 | 0,837500 | 0,937500 | 0,981250 |
| Chroma temporal + MOVE | Média ponderada | 0,904111 | 0,868750 | 0,962500 | 0,975000 |
| Chroma temporal + MOVE | Regressão logística | 0,917629 | 0,893750 | 0,962500 | 0,968750 |
| MFCC-SSM + Chroma temporal + MOVE | Média | 0,899751 | 0,856250 | 0,968750 | 0,987500 |
| MFCC-SSM + Chroma temporal + MOVE | Média ponderada | 0,920942 | 0,881250 | 0,968750 | 0,981250 |
| MFCC-SSM + Chroma temporal + MOVE | Regressão logística | 0,920652 | 0,893750 | 0,968750 | 0,981250 |

Fontes: [CSV](covers80_conditions.csv) e [LaTeX](covers80_conditions.tex).

## Resultados por fold selecionados

| Condição | Fold | MAP | Recall@1 | Recall@5 | Recall@10 |
|---|---:|---:|---:|---:|---:|
| MOVE | 0 | 0,782252 | 0,718750 | 0,875000 | 0,875000 |
| MOVE | 1 | 1,000000 | 1,000000 | 1,000000 | 1,000000 |
| MOVE | 2 | 0,891369 | 0,843750 | 0,937500 | 0,968750 |
| MOVE | 3 | 0,951562 | 0,937500 | 1,000000 | 1,000000 |
| MOVE | 4 | 0,949777 | 0,937500 | 0,968750 | 1,000000 |
| MFCC-SSM + MOVE / ponderada | 0 | 0,864383 | 0,812500 | 0,937500 | 0,937500 |
| MFCC-SSM + MOVE / ponderada | 1 | 0,968750 | 0,937500 | 1,000000 | 1,000000 |
| MFCC-SSM + MOVE / ponderada | 2 | 0,911024 | 0,875000 | 0,937500 | 0,968750 |
| MFCC-SSM + MOVE / ponderada | 3 | 0,958333 | 0,937500 | 1,000000 | 1,000000 |
| MFCC-SSM + MOVE / ponderada | 4 | 0,960938 | 0,937500 | 1,000000 | 1,000000 |
| Três representações / regressão | 0 | 0,804434 | 0,750000 | 0,906250 | 0,937500 |
| Três representações / regressão | 1 | 1,000000 | 1,000000 | 1,000000 | 1,000000 |
| Três representações / regressão | 2 | 0,887370 | 0,843750 | 0,937500 | 0,968750 |
| Três representações / regressão | 3 | 0,955729 | 0,937500 | 1,000000 | 1,000000 |
| Três representações / regressão | 4 | 0,955729 | 0,937500 | 1,000000 | 1,000000 |

Os 75 agregados por fold estão no [CSV completo](covers80_fold_metrics.csv) e
na [tabela LaTeX completa](covers80_fold_metrics.tex).

## Comparações pareadas contra MOVE

Os intervalos usam bootstrap pareado por obra. Os p-valores de Wilcoxon foram
corrigidos por Holm entre as três comparações.

| Fusão com três representações | Principal | ΔMAP | IC95% do ΔMAP | p Holm | ΔRecall@1 | IC95% do ΔRecall@1 | p Holm |
|---|:---:|---:|---:|---:|---:|---:|---:|
| Média | Não | −0,015241 | [−0,052135; +0,024268] | 0,844846 | −0,031250 | [−0,081250; +0,018750] | 0,351531 |
| Média ponderada | Não | +0,005950 | [−0,018366; +0,031645] | 0,844846 | −0,006250 | [−0,043750; +0,031250] | 1,000000 |
| Regressão logística | **Sim** | +0,005660 | [−0,005729; +0,018045] | 0,297952 | +0,006250 | [−0,012500; +0,031250] | 1,000000 |

Fontes: [CSV](covers80_paired_comparisons.csv) e
[LaTeX](covers80_paired_comparisons.tex).

## Evidência externa no Da-TACOS

### Reprodução do MOVE com features oficiais

| Resultado | Queries | Candidatos | MAP | MR1 |
|---|---:|---:|---:|---:|
| Reprodução local | 13.000 | 15.000 | 0,506664 | 46,148154 |
| Referência publicada | — | — | 0,507000 | 40 |

O MAP publicado foi reproduzido. A diferença no MR1 decorre da convenção de
agregação documentada no relatório principal. Fontes:
[CSV](move_reproduction.csv) e [LaTeX](move_reproduction.tex).

### Estudo complementar de fusão

| Representações | Estratégia | MAP | MRR | MR1 | Recall@1 |
|---|---|---:|---:|---:|---:|
| MFCC-HTK | Individual | 0,012202 | 0,053479 | 175,276231 | 0,001615 |
| Chroma-CENS | Individual | 0,019519 | 0,093940 | 179,041308 | 0,004038 |
| **MOVE** | **Individual** | **0,614079** | **0,846947** | 10,020923 | 0,067404 |
| MFCC-HTK + Chroma-CENS | Média | 0,021657 | 0,110757 | 152,519538 | 0,005032 |
| MFCC-HTK + Chroma-CENS | Média ponderada | 0,021657 | 0,110757 | 152,519538 | 0,005032 |
| MFCC-HTK + Chroma-CENS | Regressão logística | 0,021176 | 0,108580 | 151,780769 | 0,004827 |
| MFCC-HTK + MOVE | Média | 0,511406 | 0,808595 | 10,897846 | 0,063250 |
| MFCC-HTK + MOVE | Média ponderada | 0,570957 | 0,833868 | 9,940615 | 0,065885 |
| MFCC-HTK + MOVE | Regressão logística | 0,613939 | 0,847181 | 10,040000 | 0,067442 |
| Chroma-CENS + MOVE | Média | 0,431956 | 0,784484 | 13,170308 | 0,060814 |
| Chroma-CENS + MOVE | Média ponderada | 0,536690 | 0,822211 | 11,019000 | 0,064660 |
| Chroma-CENS + MOVE | Regressão logística | 0,612230 | 0,846286 | 9,996615 | 0,067308 |
| MFCC-HTK + Chroma-CENS + MOVE | Média | 0,375798 | 0,746158 | 14,425462 | 0,056904 |
| MFCC-HTK + Chroma-CENS + MOVE | Média ponderada | 0,503039 | 0,810559 | 11,067154 | 0,063513 |
| MFCC-HTK + Chroma-CENS + MOVE | Regressão logística | 0,612221 | 0,846249 | 9,995692 | 0,067308 |

Nenhuma fusão superou o MAP do MOVE isolado nesse protocolo complementar.
Fontes: [CSV](datacos_conditions.csv) e [LaTeX](datacos_conditions.tex).

## Protocolos

| Experimento | Faixas | Queries | Galeria | Relevantes por query | Folds externos |
|---|---:|---:|---:|---:|---:|
| Covers80 final | 160 | 160 | 31 por fold | 1 | 5 |
| Da-TACOS fusão | 15.000 | 13.000 | 2.951–3.107 por fold | 12 | 5 |
| Da-TACOS reprodução MOVE | 15.000 | 13.000 | 14.999 | 12 | — |

Fontes: [CSV](protocols.csv) e [LaTeX](protocols.tex).

## Auditoria e arquivos

- [Relatório textual](report.md)
- [Resumo estruturado](summary.json)
- [Auditoria independente](audit.json)

A auditoria recalculou as 2.400 linhas por query e 75 linhas por fold sem
divergência, verificando separação por obra, modelos, normalizadores, ordem das
features e o hash dos 258.720 scores de origem.

## Custo computacional

O estudo de tempo de processamento, memória, armazenamento, cache e matching
está no [README do benchmark de recursos](../resource-benchmark-2026-11-13/README.md).
Ele inclui tabelas CSV/LaTeX, JSONs brutos e figura em PNG/PDF.
