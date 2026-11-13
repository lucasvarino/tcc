# Benchmark de tempo e recursos

Hardware: **Apple M1, 8 núcleos (4 desempenho + 4 eficiência), 8 GB RAM**. Execuções em CPU, com limites de um thread para BLAS/OpenMP/Accelerate.

A amostra contém as duas gravações de três obras selecionadas pelos quantis 10%, 50% e 90% da duração média: 6 faixas e 1.523,556 segundos de áudio por passagem. Cada extração e matching foi repetido três vezes no mesmo processo; a primeira passagem é reportada separadamente das duas passagens aquecidas.

![Resumo do benchmark](resource_benchmark.png)

## Extração

| Representação | 1ª passagem (s) | Aquecida (s) | RTF aquecido | Mediana/faixa (s) | Pico RSS (MiB) |
|---|---:|---:|---:|---:|---:|
| MFCC-SSM | 111.83 | 126.52 | 0.0830 | 19.21 | 1148.00 |
| Chroma temporal | 3.76 | 2.28 | 0.0015 | 0.37 | 1513.08 |
| MOVE | 5.48 | 3.76 | 0.0025 | 0.60 | 1326.45 |

O RTF é tempo de processamento dividido pela duração do áudio. Todos os valores ficaram abaixo de 1, portanto mais rápidos que tempo real. O MFCC-SSM foi substancialmente mais lento e ficou mais lento nas passagens sucessivas, comportamento compatível com pressão térmica em um MacBook Air sem ventoinha. Isso deve ser tratado como medição desta máquina, não constante universal.

Arquivos: [CSV](extraction_resources.csv) e [LaTeX](extraction_resources.tex).

## Matching e leitura do cache

| Representação | Mediana/par (ms) | P95/par (ms) | Pares/s | Cache/faixa (ms) | Pico RSS (MiB) |
|---|---:|---:|---:|---:|---:|
| MFCC-SSM | 45.088 | 126.493 | 17.796 | 23.978 | 598.109 |
| Chroma temporal | 26.781 | 82.843 | 32.642 | 3.754 | 448.656 |
| MOVE | 0.021 | 0.021 | 47732.659 | 1.439 | 302.953 |

O matching do MOVE opera sobre vetores fixos de 16.000 dimensões e foi ordens de grandeza mais rápido que os alinhamentos temporais. Os valores de cache medem a leitura de um artefato já persistido; não incluem extração.

Arquivos: [CSV](matching_resources.csv) e [LaTeX](matching_resources.tex).

## Armazenamento

| Representação | MiB/faixa | Cache 160 faixas (MiB) |
|---|---:|---:|
| MFCC-SSM | 23.87 | 3736.06 |
| Chroma temporal | 2.24 | 351.90 |
| MOVE | 0.06 | 10.12 |

O valor por faixa vem da amostra; o cache de 160 faixas é a soma exata dos artefatos referenciados pelos manifestos finais.

Arquivos: [CSV](artifact_storage.csv) e [LaTeX](artifact_storage.tex).

## Ablação completa

As 15 condições, cinco folds externos e seleções internas foram reexecutadas em **106.72 s**, com pico de **1572.09 MiB** e **120.03 MiB** de saída. A cópia temporária dessa medição foi removida.

Arquivos: [CSV](pipeline_resources.csv) e [LaTeX](pipeline_resources.tex).

## Limitações

- Uma única máquina e uma amostra determinística de seis faixas.
- As repetições compartilham caches do sistema operacional e o mesmo processo.
- Pico de RSS inclui runtime Python e bibliotecas nativas; não é apenas o array da representação.
- Matching cresce com o número de pares; alinhamentos temporais também dependem da duração.
- Tempos não devem ser extrapolados linearmente para outro hardware ou dataset.
