# MIRFusion

## Instalação

Use Python 3.12 ou superior. Execute os comandos a partir da raiz do repositório.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

## Preparar o Covers80

Baixe e extraia o arquivo `covers80.tgz` da [página oficial do Covers80](https://www.ee.columbia.edu/~dpwe/LabROSA/projects/coversongs/covers80/). Coloque a pasta extraída `covers32k` em `data/covers80/`. A pasta `data/covers80/covers32k/` deve conter as pastas das obras com seus MP3s e as duas listas oficiais de pares, `list1.list` e `list2.list`. O loader também aceita a extensão `.txt`. Mantenha apenas uma versão de cada lista, na ordem original.

## Executar um experimento

Rode primeiro a configuração pequena para conferir a instalação e os dados. Ela usa oito obras e recortes de 10 segundos.

```bash
mirfusion experiment run configs/experiment_smoke.yaml --output results/smoke
```

Use `mirfusion experiment run experiment_config.yaml` para rodar o exemplo de MFCC e Chroma com áudio completo. Para testar também a extração neural MOVE, instale as dependências opcionais e baixe os modelos antes de rodar a ablação pequena.

```bash
python -m pip install -e '.[neural]'
python scripts/download_move_models.py
mirfusion ablation run configs/ablation_move_smoke.yaml --output results/move-smoke
```

Os caminhos dentro dos YAMLs são relativos ao arquivo de configuração. Se omitir `--output` de um experimento ou ablação, a CLI cria um diretório em `storage.results_dir`. Para definir a saída manualmente, use um caminho novo. Consulte as opções com `mirfusion --help` ou `mirfusion experiment run --help`.

## Reproduzir o estudo completo no Covers80

Prepare os áudios e os modelos MOVE conforme as etapas anteriores. Os caminhos de saída abaixo correspondem às entradas dos YAMLs e dos scripts de benchmark. Partindo de um checkout novo, execute em ordem.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

python scripts/run_mfcc_ssm.py \
  --experiment-id mfcc-ssm-tralie2015 \
  --output results/mfcc-ssm-tralie2015-2026-11-04-resume \
  --workers 3 --max-cells 32000000
python scripts/run_chroma_alignment.py \
  --experiment-id chroma-alignment \
  --output results/chroma-alignment-full-2026-11-04 \
  --workers 3
python scripts/build_cached_scores.py configs/cached_traditional_scores.yaml \
  --workers 3 --output results/covers80-traditional-grouped
mirfusion experiment run configs/experiment_move_full.yaml \
  --output results/covers80-move-full-2026-11-12
python scripts/merge_score_tables.py \
  results/covers80-traditional-grouped/scores.parquet \
  results/covers80-move-full-2026-11-12/scores.parquet \
  --output results/covers80-final-source-scores.parquet
mirfusion ablation run configs/ablation_final_covers80.yaml \
  --output results/covers80-final-ablation
python scripts/audit_final_ablation.py results/covers80-final-ablation \
  --output results/covers80-final-ablation/audit.json
```

Os dois primeiros scripts preenchem os caches de MFCC-SSM e Chroma temporal. O terceiro usa esses caches para calcular os scores nos mesmos cinco folds por obra que a configuração do MOVE. A ablação avalia 15 condições sobre a tabela combinada. Reserve alguns gigabytes para o cache em `artifacts/`. Se já tiver `results/covers80-final-source-scores.parquet`, comece no comando de ablação.

## Medir tempo e uso de recursos no Covers80

Depois de gerar os caches e a tabela combinada do Covers80, execute três passagens de extração e de comparação por representação. O último comando mede uma nova execução da ablação a partir dos scores já calculados.

```bash
for branch in mfcc_ssm beat_chroma neural; do
  python scripts/benchmark_resources.py extract "$branch" --passes 3 \
    --output "results/benchmark-recursos/extract_$branch.json"
  python scripts/benchmark_resources.py match "$branch" --passes 3 \
    --output "results/benchmark-recursos/match_$branch.json"
done
python scripts/benchmark_ablation_resources.py configs/ablation_final_covers80.yaml \
  --run-output results/benchmark-ablacao \
  --output results/benchmark-recursos/ablation.json
```

## Reproduzir os experimentos no Da-TACOS

Este fluxo usa as features oficiais pré-extraídas. Baixe primeiro os modelos MOVE conforme a etapa de instalação neural. O benchmark do MOVE baixa cerca de 1,46 GB de metadados e features crema.

```bash
python -m pip install -e '.[neural,datacos]'
python scripts/download_datacos.py
python scripts/benchmark_move_datacos.py --output results/move-datacos-official-2026-11-04
python scripts/audit_datacos_benchmark.py results/move-datacos-official-2026-11-04
```

Para retomar o benchmark, repita o comando de execução com `--resume` e a mesma saída. A configuração de fusão usa os embeddings desse diretório. A preparação de MFCC e Chroma lê cerca de 20,4 GB de dados comprimidos pela rede.

```bash
python scripts/prepare_datacos_fusion_features.py mfcc --workers 8
python scripts/prepare_datacos_fusion_features.py cens --workers 8
python scripts/run_datacos_fusion.py configs/datacos_fusion.yaml --output results/datacos-fusion
python scripts/audit_datacos_fusion.py results/datacos-fusion
python scripts/report_datacos_fusion.py results/datacos-fusion
```

## Reutilizar scores e consultar resultados

Para testar outra fusão sem reprocessar áudio, passe uma tabela de scores brutos e escolha um YAML em `configs/fusion_*.yaml`. Em experimentos com fusão, a tabela bruta é `raw_scores.parquet`. Em experimentos individuais, ela é `scores.parquet`. O comando de avaliação usa a partição de teste por padrão.

```bash
mirfusion fusion run results/smoke/raw_scores.parquet \
  configs/fusion_baseline_mean.yaml --output results/smoke-mean
mirfusion evaluate results/smoke-mean/scores.parquet --output results/smoke-evaluation
```

Nos experimentos individuais, consulte `evaluation/metrics.json` e `evaluation/rankings.parquet`. Na ablação Covers80, use `summary.csv` para comparar condições e `fold_metrics.csv` e `query_metrics.csv` para consultar os resultados por fold e por faixa. Use o [relatório dos experimentos finais](reports/final-experiments-2026-11-12/README.md) como referência para comparar a reprodução.

Após executar os dois estudos, gere as tabelas consolidadas.

```bash
python scripts/report_final_experiments.py results/covers80-final-ablation \
  --datacos results/datacos-fusion \
  --reproduction results/move-datacos-official-2026-11-04 \
  --output results/relatorio-final
```
