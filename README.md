# MIRFusion

Projeto de TCC sobre avaliação de estratégias de fusão de representações
tradicionais e neurais para identificação de versões musicais
(Cover Song Identification / Version Identification).

A implementação será incremental, em uma aplicação Python modular.
O fluxo planejado é:

```text
Dataset → Preprocessing → Representações → Scores → Fusão → Ranking → Avaliação
```

## Estado atual

O projeto contém os modelos de domínio `Track` e `GroundTruth`, o contrato
`Dataset` e um loader de manifesto JSON local (`ManifestDataset`), com testes.
O `Covers80Dataset` lê os pares oficiais e gera manifestos com checksums SHA-256.
`AudioLoader` decodifica áudio em `AudioArtifact`, com PCM float32, duração,
taxa de amostragem, caminho e checksum do arquivo de origem.
Cada gravação possui um `track_id`, um caminho de áudio, um `work_id`
que agrupa versões da mesma obra e metadados opcionais.

`RepresentationArtifact` padroniza a saída dos extratores, e o contrato
`RepresentationExtractor` define a interface de extração. `MFCCExtractor`
implementa manualmente espectro de potência, banco Mel, logaritmo e DCT-II.
`ChromaExtractor` gera classes de altura a partir da magnitude Constant-Q usando
librosa 0.11.0. O contrato `Matcher` e os matchers de cosseno e DTW retornam
`SimilarityScore` com direção explícita e proveniência. A geração de tabela
de scores usa validação cruzada por obra e persiste scores brutos, labels e
protocolo em Parquet. Rankings e avaliação individual por branch produzem MAP,
MRR e Recall@1/5/10 por query e fold. Normalização de scores ajustada no treino
de cada fold, média e média ponderada estão disponíveis sobre Parquet existente,
com configuração YAML, persistência dos modelos por fold e recarga validada.
Regressão logística com seleção interna agrupada por obra também está disponível.
`PipelineBuilder` compõe o experimento completo por YAML; `ExperimentRunner`
executa preprocessing, extração com cache, matching, fusão opcional, ranking e
avaliação com persistência e snapshots. Datasets e componentes são registrados
fora do runner.

## Desenvolvimento

Requer Python 3.12 ou superior.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -m unittest discover -s tests -v
```

librosa 0.11.0 faz parte das dependências de runtime do Chroma e também é usado
na comparação científica do MFCC manual. Para incluir os controles adicionais
com python_speech_features e SpeechPy:

```bash
python -m pip install -e '.[test]'
python -m unittest discover -s tests -v
```

Para executar os testes diretamente a partir do código, sem instalar o pacote:

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

## CLI unificada

A instalação do pacote registra o comando `mirfusion`. Para atualizar uma
instalação editável após mudanças nos entry points:

```bash
python -m pip install -e .
mirfusion --help
mirfusion --version
```

Comandos principais:

```bash
# Pipeline completo, com saída automática identificada por execução.
mirfusion experiment run experiment_config.yaml

# Estudo de ablação, com uma única fonte compartilhada de scores.
mirfusion ablation run configs/ablation_smoke.yaml

# Nova fusão sobre scores brutos já calculados.
mirfusion fusion run results/meu-experimento/raw_scores.parquet \
  configs/fusion_baseline_mean.yaml --output results/nova-fusao

# Rankings e métricas a partir de uma tabela de scores existente.
mirfusion evaluate results/meu-experimento/scores.parquet --output results/nova-avaliacao
```

`python -m mirfusion` aceita os mesmos subcomandos e opções. Cada nível oferece
`--help`, por exemplo `mirfusion fusion run --help`. Experimentos e ablações
aceitam `--output` opcional e geram um ID único em `storage.results_dir` por
padrão. Fusão e avaliação exigem `--output`. Diretórios existentes são recusados.
Os caminhos dos argumentos são relativos ao diretório do comando; caminhos
internos do YAML continuam relativos ao próprio arquivo.

`evaluate` usa somente o teste por padrão. A opção explícita `--split train`
avalia os rankings de treino separadamente. O comando preserva protocolos
cross-list quando presentes na tabela e registra hash e leitura sobre o mesmo
snapshot do Parquet. `fusion run` também grava uma cópia YAML que pode ser
reutilizada como configuração, além do `config.json` anterior.

Erros de sintaxe, configuração ou acesso a arquivos retornam código 2; outras
falhas de execução retornam 1 e interrupções pelo teclado retornam 130. Para
obter logs de debug e o traceback de uma falha de execução, use a opção global
antes do subcomando:

```bash
mirfusion --debug experiment run experiment_config.yaml
```

Os scripts `run_experiment.py`, `run_fusion.py`, `run_ablation.py` e
`evaluate_scores.py` em `scripts/` permanecem como atalhos para a mesma CLI e
preservam seus argumentos anteriores. Os algoritmos científicos e serviços de
aplicação continuam nos módulos do pacote. Os comandos instalados também
funcionam fora do checkout; os snapshots se adaptam ao layout do pacote instalado.
O argparse da biblioteca padrão atende a CLI sem dependências adicionais.

## Estrutura

```text
src/mirfusion/
├── domain/
│   ├── models/
│   │   ├── track.py
│   │   ├── ground_truth.py
│   │   ├── audio.py
│   │   ├── representation.py
│   │   └── score.py
│   └── protocols/
│       ├── extractor.py
│       └── matcher.py
├── datasets/
├── experiments/
├── matching/
├── storage/
├── preprocessing/
└── representations/
    ├── mfcc/
    └── chroma/
```

Loaders e contratos ficam em `src/mirfusion/datasets/`, e os testes em `tests/`.

## Leitura de áudio

NumPy e SoundFile são instalados com o pacote. O suporte a formatos depende
da versão de libsndfile usada por SoundFile.

```python
from pathlib import Path
from mirfusion.datasets import Covers80Dataset
from mirfusion.preprocessing import AudioLoader

dataset = Covers80Dataset(Path("data/covers80/covers32k"))
audio = AudioLoader().load(dataset.tracks()[0])
print(audio.samples.shape)  # (frames, channels), inclusive para mono
print(audio.sample_rate, audio.duration_seconds)
```

A leitura preserva canais e taxa originais. O artefato mantém uma cópia do
sinal protegida contra escritas acidentais e rejeita áudio vazio ou não finito.
O preprocessing canônico pode converter para mono pela média dos canais e
normalizar a amplitude por pico (opcional, desativado por padrão):

```python
from mirfusion.preprocessing import CanonicalPreprocessingConfig, CanonicalPreprocessor

config = CanonicalPreprocessingConfig(mono=True, normalize_amplitude=True)
prepared_audio = CanonicalPreprocessor(config).process(audio)
```

A conversão para mono precede a normalização; silêncio permanece silêncio.
As operações preservam a duração, a taxa e o áudio de entrada. O checksum
continua identificando o arquivo original. O runner inclui a configuração de
preprocessing nas chaves de cache. `ExperimentPreprocessor` permite recorte
explícito, reamostragem polifásica com SciPy, conversão mono e normalização por
pico; `sample_rate: null` preserva a taxa nativa. Reamostrar não recupera
informação ausente no áudio original.

## Manifesto local

Crie um JSON com caminhos relativos à pasta que contém os áudios:

```json
{
  "tracks": [
    {"track_id": "a", "work_id": "work_001", "path": "a.mp3"},
    {"track_id": "b", "work_id": "work_001", "path": "b.mp3"}
  ]
}
```

Após instalar o pacote:

```python
from pathlib import Path
from mirfusion.datasets import ManifestDataset

dataset = ManifestDataset(Path("data/manifest.json"), root=Path("data/audio"))
print(dataset.groups())  # {"work_001": ["a", "b"]}
print(dataset.ground_truth().relevant_for("a"))  # ("b",)
```

O loader valida registros e a existência dos arquivos, mas não decodifica áudio.
Grupos com uma única gravação são aceitos e têm referências vazias; o futuro
protocolo de avaliação deverá decidir como tratar queries sem positivos.
Checksums SHA-256 são verificados quando presentes nos registros. O método
`save_manifest(path)` salva o documento para reutilização com a mesma raiz
de áudio ou uma nova localização dos mesmos arquivos. O runner geral persiste os
splits agrupados efetivamente usados em seu próprio `manifest.json`.

## Dataset planejado

O primeiro dataset será o [Covers80](https://www.ee.columbia.edu/~dpwe/LabROSA/projects/coversongs/covers80/),
com 80 obras e duas gravações por obra. Um loader próprio faz a associação
dos pares ao mesmo `work_id`, sem dependência do mirdata.

Os áudios devem permanecer em `data/`, fora do versionamento.
O pacote local está em `data/covers80/`; os áudios e as listas de pares
`list1.list` e `list2.list` ficam em `data/covers80/covers32k/`.
O loader usa as faixas dessas listas, sem incluir automaticamente
arquivos adicionais encontrados na pasta.
Os experimentos deverão separar as obras entre treino e teste para evitar
vazamento entre versões da mesma composição.

Para carregar os dados locais e salvar um manifesto:

```python
from pathlib import Path
from mirfusion.datasets import Covers80Dataset

dataset = Covers80Dataset(Path("data/covers80/covers32k"))
dataset.save_manifest(Path("data/covers80/manifest.json"))
print(len(dataset.tracks()))  # 160
print(len(dataset.groups()))  # 80
```

O manifesto registra a fonte do dataset, checksums das listas e dos áudios,
IDs estáveis derivados dos caminhos relativos e arquivos adicionais excluídos.
O loader também aceita listas com extensão `.txt`; se ambas as extensões
existirem para uma lista, exige remover a ambiguidade. As duas listas devem
conter exatamente 80 entradas, com pares na mesma pasta de obra.

O histórico de implementação está em [CHANGELOG.md](CHANGELOG.md).

## Contrato de representações

`RepresentationArtifact` contém `track_id`, `representation_name`,
`representation_version`, `values`, `extractor_config_hash`, `audio_checksum`
e `metadata` opcional. O array preserva shape e dtype, permitindo MFCC
`(n_mfcc, frames)`, Chroma `(12, frames)`, embeddings `(dimensions,)` ou
sequências `(frames, dimensions)`. A interpretação dos eixos cabe ao matcher.

Valores devem ser números reais finitos em um array não vazio, com pelo menos
um eixo. O artefato copia os valores e os protege contra escritas acidentais.
Metadados também são copiados, inclusive estruturas aninhadas, mas permanecem
editáveis. Os campos de identidade e proveniência exigem strings não vazias.

O contrato está disponível em:

```python
from mirfusion.domain.models import AudioArtifact, RepresentationArtifact
from mirfusion.domain.protocols import RepresentationExtractor
```

Cada extractor implementa as propriedades `name` e `version` e o método
`extract(audio: AudioArtifact) -> RepresentationArtifact`, sem precisar herdar
do protocolo. Configuração e preprocessing específico pertencem à implementação;
o extractor não calcula similaridade nem fusão.

O produtor do artefato deve preservar o `track_id` e checksum do áudio de origem
e calcular `extractor_config_hash` a partir da configuração completa, incluindo
preprocessing canônico e específico. O modelo não calcula nem verifica os hashes;
o cache NumPy e o runner preservam esses hashes e a identidade do áudio.

## Estado experimental

A integração MOVE pré-treinada e congelada e a rodada principal no Covers80
estão concluídas. A avaliação usa áudio completo, 160 gravações, cinco folds
agrupados por obra e 15 condições entre baselines e fusões. O estado, os limites
e as ameaças à validade estão em [MOVE_PLAN.md](MOVE_PLAN.md); o relatório compacto
e suas tabelas LaTeX estão em
[`reports/final-experiments-2026-11-12/`](reports/final-experiments-2026-11-12/).
Os YAMLs de `configs/fusion_*.yaml` continuam disponíveis para novos experimentos
sobre scores prontos, sem processamento de áudio.

## Representação neural MOVE experimental

`NeuralEmbeddingExtractor` depende de `NeuralEmbeddingBackend`; o primeiro
adaptador é `MOVEBackend`. Produz vetores de 16.000 dimensões a partir do head
`chord_pitch` do crema 0.1.0 e do MOVE oficial. As duas redes permanecem
congeladas, em CPU, sem gradientes; somente a fusão é treinada. O runtime não
depende de TensorFlow nem Keras. As dependências neurais são opcionais e não
são importadas pelos experimentos tradicionais.

```bash
python -m pip install -e '.[neural]'
python scripts/download_move_models.py
mirfusion experiment run configs/experiment_move_smoke.yaml
# Três baselines e oito fusões, compartilhando features/scores/folds.
mirfusion ablation run configs/ablation_move_smoke.yaml
```

O download explícito fixa revisões oficiais e SHA-256 de código e pesos. Recursos
ausentes/corrompidos falham no build, antes da extração. A inferência não faz
downloads. `model_dir` é relativo ao YAML e salvo como caminho absoluto para
replay. Proveniência dos recursos e versões de torch/h5py/librosa/soxr entram
na assinatura do cache. Uma troca de frontend/pesos/versões exige novos
artefatos. Código e pesos ficam fora do Git; os avisos de atribuição estão em
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

O backend usa o PCM fornecido pelo runner, converte para mono e reamostra
especificamente para 44,1 kHz. Não exige mudar a taxa das outras branches. CQT:
216 bins, 36 por oitava, C1, hop 4096, magnitude em dB relativa ao máximo, 80 dB
de faixa, número de frames truncado como no pumpp original. O port do crema
mantém os GRUs reset-before e hard_sigmoid antigo, sem desserializar pickles.
O PCP é reorganizado para 23 classes sobrepostas antes de entrar no MOVE.

**Esta variante usa librosa 0.11 e soxr_hq, com frontend modernizado.** A
comparação numérica das redes nos mesmos inputs não demonstra equivalência
ao frontend histórico librosa 0.5. Os artefatos registram
`validation_status: experimental_modern_frontend`; não descrever a execução
como reprodução exata do artigo. Reamostrar o Covers80 de 16 kHz não recupera
a informação ausente. O congelamento também não comprova ausência de obras
do Covers80 no pré-treinamento dos checkpoints publicados.

MOVE exige ao menos 320 frames, aproximadamente 29,73 segundos. O padrão
`short_audio: reject` recusa entradas menores; `zero_pad` habilita padding
explicitamente. O YAML de integração usa oito obras e recortes de 40 segundos,
dois folds externos e seleção interna agrupada da regressão. O matcher
`squared_euclidean` calcula distância quadrática dividida pela dimensão,
`higher_is_better=false`. A normalização existente orienta os scores antes da
fusão. Para avaliar apenas o neural, desative as outras branches e use
`fusion: null`.

Auditoria opcional com Keras independente e chamada direta ao MOVE oficial:

```bash
python -m pip install 'keras>=3.12,<4'
python scripts/validate_move.py --output results/move-validation.json
# --audio caminho/para/gravacao.mp3 inclui os primeiros 40 segundos reais.
```

O script compara o port do crema com um grafo Keras reconstruído com os pesos
oficiais, os embeddings do adaptador com a chamada direta ao código MOVE e a
distância com a fórmula oficial. A distância usa float64 e diferenças diretas;
diferenças pequenas da fórmula original float32 são esperadas. Vetores
idênticos recebem distância zero, em vez do epsilon da referência.

Validação inicial em 2026-11-04: 228 testes aprovados; smoke real de oito
obras/16 faixas de 40 segundos e repetição com 48 hits de cache, scores brutos
e métricas idênticos. Ablação genérica de 11 condições concluída. As redes
foram conferidas numericamente, incluindo 430 frames reais no crema, além
de 224 distâncias neurais calculadas separadamente dos artefatos salvos.
Evidências e limites estão em [MOVE_PLAN.md](MOVE_PLAN.md).

### Resultado final no Covers80

A execução final usa as mesmas queries, galerias e partições para MFCC-SSM,
Chroma temporal e MOVE. Normalizadores e fusões são ajustados exclusivamente no
treino externo; a regressão logística seleciona `C` em três folds internos
agrupados por obra. As 15 condições são reproduzidas por:

```bash
mirfusion experiment run configs/experiment_move_full.yaml
python scripts/merge_score_tables.py \
  results/combinations-full-temporal-scores-2026-11-04/scores.parquet \
  results/covers80-move-full-2026-11-12/scores.parquet \
  --output results/covers80-final-source-scores.parquet
mirfusion ablation run configs/ablation_final_covers80.yaml
python scripts/audit_final_ablation.py \
  results/covers80-final-ablation-2026-11-12 \
  --output reports/final-experiments-2026-11-12/audit.json
```

MOVE isolado obteve MAP/MRR 0,914992 e Recall@1 0,8875. A melhor condição
observada foi MFCC-SSM + MOVE com média ponderada predefinida, MAP 0,932686 e
Recall@1 0,9000. A comparação principal predefinida, regressão logística nas
três representações contra MOVE, teve diferença de MAP +0,005660, IC95%
[−0,005729; +0,018045] e p de Wilcoxon corrigido por Holm 0,297952. Portanto,
não há evidência estatística de melhora sobre MOVE isolado neste protocolo.

A auditoria independente recalculou sem erro as 2.400 linhas por query e as 75
linhas por fold, verificou isolamento externo e interno por obra, 60 modelos JSON,
20 modelos joblib, `feature_order`, normalizadores e o SHA-256 dos 258.720 scores
de origem. Todas as tabelas consolidadas possuem uma versão `.tex` homônima.

### Tempo de processamento e recursos

O benchmark computacional usa as duas gravações de três obras nos quantis 10%,
50% e 90% de duração: seis faixas, 1.523,556 segundos de áudio por passagem e
três repetições em CPU. Foi executado em Apple M1 com 8 GB, limitando
BLAS/OpenMP/Accelerate a um thread.

Nas passagens aquecidas, MFCC-SSM apresentou fator de tempo real 0,0830,
Chroma temporal 0,0015 e MOVE 0,0025. A mediana do matching por par foi 45,09 ms,
26,78 ms e 0,0208 ms, respectivamente. Os caches finais das 160 faixas ocupam
3.736,06 MiB, 351,90 MiB e 10,12 MiB. A ablação completa de 15 condições foi
reexecutada em 106,72 s, com pico de 1.572,09 MiB.

Metodologia, dados brutos, tabelas CSV/LaTeX e figura PNG/PDF estão em
[`reports/resource-benchmark-2026-11-13/`](reports/resource-benchmark-2026-11-13/).
Os valores caracterizam esta implementação e este hardware; não devem ser
extrapolados linearmente para outras máquinas ou datasets.

## Benchmark externo MOVE / Da-TACOS

O benchmark de reprodução usa features crema-PCP oficiais, sem passar pelo
frontend de áudio modernizado. Fica em scripts separados; não adiciona um loader
de features importadas ao núcleo dos experimentos Covers80.

```bash
python -m pip install -e '.[neural]'
python scripts/download_move_models.py
python scripts/download_datacos.py
python scripts/benchmark_move_datacos.py --output results/move-datacos-reproduction
python scripts/audit_datacos_benchmark.py results/move-datacos-reproduction
```

`download_datacos.py` usa o registro oficial Zenodo 4717628 e confere os MD5s
publicados. Baixa somente metadata e crema do benchmark (cerca de 1,46 GB);
downloads parciais podem ser retomados. O executor lê HDF5 diretamente do ZIP,
aplica exatamente o stride temporal 8 e a expansão para 23 classes do script
MOVE original, sem recorte ou padding. Mantém a ordem de performances do
manifesto original. Pesos congelados, inferência em CPU e distância float32
euclidiana quadrática dividida pela dimensão. Os embeddings ocupam cerca de
960 MB; as distâncias são calculadas em blocos, sem salvar a matriz completa.

A saída contém configuração, checksums dos dados e checkpoint, versões,
embeddings NumPy, checkpoints de progresso, métricas por query e agregadas.
Para retomar uma execução interrompida, repita o comando com `--resume`, usando
a mesma saída e configuração. Não altere os arquivos de embeddings/progresso.

Protocolo: 13.000 queries pertencentes a 1.000 obras, 12 relevantes por query,
contra todas as 15.000 performances; 2.000 singletons entram como distratores,
sem serem queries. Exclui self-match. A referência do checkpoint MOVE de 16 mil
dimensões é o artigo original de Yesiler et al. (ICASSP 2020), Tabela 2:
MAP 0,507 e MR1 40. Isso é diferente da linha MOVE retreinada de Doras et al.
(ISMIR 2020). Não treinar nem selecionar parâmetros no benchmark.

A auditoria recalcula os agregados de todas as queries e verifica rankings de
uma amostra determinística com NumPy float64/scikit-learn, além de reexecutar
embeddings selecionados. Registra separadamente o comportamento do agregador
MOVE antigo, que exclui queries sem relevantes no MAP, mas inclui essas linhas
no cálculo de MR/MRR. A comparação principal usa as 13.000 queries válidas.

Reprodução concluída em 2026-11-05: 15.000 embeddings oficiais avaliados, MAP
0,506663966 (0,507 na precisão publicada). MR do agregador público: 40,1284
(40 arredondado); MR somente nas 13.000 queries válidas: 46,148154. O primeiro
inclui artificialmente rank 1 para os 2.000 singletons sem relevantes; ambos
ficam registrados. A auditoria de 64 queries e cinco reextrações de embeddings
passou, com diagnósticos explícitos de precisão e convenções de empate.
Resultados locais em `results/move-datacos-official-2026-11-04/report.md`,
`metrics.json`, `comparison.json` e `audit.json`. A data no nome do diretório
preserva o início da execução. Isso valida o encoder sobre features oficiais,
sem validar o frontend moderno de áudio ou reproduzir o treinamento privado.

## Estudo de fusão no Da-TACOS

`configs/datacos_fusion.yaml` define uma avaliação complementar com as features
oficiais MFCC-HTK (13 coeficientes), Chroma-CENS (12 classes) e os embeddings
MOVE já reproduzidos acima. Não há áudio neste fluxo. As sequências tradicionais
são resumidas por média temporal e comparadas por cosseno; portanto não
reproduzem o MFCC/Chroma-CQT do pipeline de áudio nem as fusões de Doras et al.
A média temporal descarta a evolução da sequência; as conclusões se restringem
a esses resumos com cosseno, sem avaliar DTW ou alinhamento local.

```bash
python -m pip install -e '.[neural,datacos]'
python scripts/prepare_datacos_fusion_features.py mfcc --workers 8
python scripts/prepare_datacos_fusion_features.py cens --workers 8
python scripts/run_datacos_fusion.py configs/datacos_fusion.yaml --output results/datacos-fusion
python scripts/audit_datacos_fusion.py results/datacos-fusion
python scripts/report_datacos_fusion.py results/datacos-fusion
```

A importação lê aproximadamente 20,4 GB comprimidos do Zenodo em fluxo, sem
guardar os ZIPs tradicionais. Confere CRC por membro e MD5 completo publicado,
mantém hashes dos HDF5 e salva médias/checkpoints pequenos. Repetir o comando
retoma os vetores já processados, relendo o fluxo para validar o arquivo completo.
Frames de MFCC com algum coeficiente não finito são descartados, com contagens
por faixa; não há imputação. Faixas sem vetor utilizável são excluídas de todas
as condições antes de gerar os folds, preservando os motivos no manifesto.

São 15 condições predefinidas: três baselines e quatro subconjuntos de fusão,
cada um avaliado por média, média ponderada e regressão logística. Pesos
relativos fixos: MFCC=1, CENS=1, MOVE=2. Os cinco folds externos separam obras;
a seleção de C usa três folds internos e a grade 0,01/0,1/1/10. Normalizadores
e modelos são ajustados apenas no treino correspondente. O treino amostra 32
negativos por query e mantém todos os positivos; a avaliação usa galerias
completas dentro do fold, sem amostragem. Singletons entram somente como
candidatos. Queries e galerias são idênticas entre todas as condições.

Esse protocolo tem cerca de 3.000 candidatos por query e **não é diretamente
comparável ao MAP 0,507 do benchmark de 15.000 candidatos**. A comparação
primária predefinida é regressão nas três representações versus MOVE isolado
nos mesmos folds. O intervalo bootstrap por obra é condicionado aos folds e
modelos salvos, sem refazer treinamento; as demais comparações são descritivas.

Os scores simétricos são calculados uma vez em caches triangulares float32
(cerca de 1,35 GB para três branches). A execução usa blocos e os registries
existentes, sem criar objetos Python para centenas de milhões de pares.
Persiste configuração, versões, snapshots do código, hashes, splits, pares de
treino, seleção interna, modelos, métricas por query e fold, top-10 e ranks de
todos os relevantes. Rankings completos podem ser reconstruídos dos caches e
modelos. `--resume` retoma folds completos com validação de hashes;
`--wait-for-features` aguarda os manifestos verificados antes de iniciar.

A auditoria confere isolamento de obras, normalização, pares e scores de
treino, seleção interna, métricas e agregados; reajusta independentemente as
regressões e recalcula rankings completos de uma amostra com os modelos
escalares recarregados. O relatório gera CSVs e `comparison.html` interativo.
Validação da infraestrutura: 238 testes aprovados e smoke sintético de 15
condições, 600 rankings verificados e 150 rankings completos recalculados.
O smoke não fornece resultados científicos sobre o Da-TACOS.

Rodada completa de 2026-11-05: 15.000 faixas, 13.000 queries e galerias de
2.951–3.107 candidatos por query. MOVE isolado obteve MAP 0,614079; a melhor
fusão em MAP foi MFCC-HTK + MOVE com regressão (0,613939). A regressão nas três
representações obteve 0,612221, com ΔMAP −0,001858 e intervalo bootstrap
condicional de 95% [−0,002230; −0,001474] versus MOVE. Nenhuma fusão superou
MOVE em MAP neste protocolo de resumos temporais. A auditoria passou:
195.000 rankings conferidos, 150 rankings completos recalculados, 2.288.000
pares de treino verificados e 20 regressões reajustadas independentemente.
O diagnóstico numérico reproduziu exatamente 576 pares com a fórmula MOVE
float32 e preservou as diferenças para float64, incluindo cancelamento perto
de zero. Resultados em
[report.md](results/datacos-fusion-2026-11-05/report.md),
[audit.json](results/datacos-fusion-2026-11-05/audit.json) e
[comparison.html](results/datacos-fusion-2026-11-05/comparison.html).

## MFCC

```python
from mirfusion.representations import MFCCConfig, MFCCExtractor

artifact = MFCCExtractor(MFCCConfig(n_mfcc=20)).extract(audio)
print(artifact.values.shape)  # (20, frames)
```

A extração usa NumPy, com aritmética float64 e etapas explícitas. O padrão usa
Hann periódica, potência não normalizada, 128 bandas Mel Slaney com normalização
por área, log em dB e DCT-II ortonormal, incluindo C0. Não aplica preênfase,
liftering, deltas ou substituição de C0 por energia. A taxa original é preservada;
no Covers80, FFT 2048/avanço 512 correspondem a 128/32 ms. Stereo é convertido
pelo preprocessing canônico composto no extractor; normalização por pico é opcional.

Consulte [a especificação científica do MFCC](docs/representations/mfcc.md) para
equações, fontes primárias, diferenças entre variantes, clipping global e
verificação numérica contra librosa 0.11.0. Este descritor por frame não reproduz
o pipeline completo de blocos por batidas de Tralie (2017).

O [relatório de validação completa](docs/representations/mfcc-validation-full.md)
registra a extração das 160 gravações do Covers80, a comparação completa com
librosa e controles por etapas com python_speech_features e SpeechPy.
Para reproduzir em um novo diretório:

```bash
python scripts/validate_mfcc.py --output results/mfcc-validation-new-run
```

## Chroma Constant-Q

```python
from mirfusion.representations import ChromaConfig, ChromaExtractor

artifact = ChromaExtractor(ChromaConfig(hop_length=512)).extract(audio)
print(artifact.values.shape)  # (12, frames), classes C, C#, ..., B
```

O extractor compõe o preprocessing canônico, convertendo para mono por padrão,
e preserva a taxa nativa. Usa magnitude CQT (modo `full`), frequência inicial
C1 (~32,7 Hz), sete oitavas e 36 bins por oitava. A afinação é fixa em A440
(`tuning=0`), sem estimação automática. `tuning` permite configurar o desvio em
frações de um bin CQT. Não há HPSS, alinhamento por batidas ou transposição
automática entre gravações.

`norm="max"` normaliza cada frame pelo maior valor; `"l1"`, `"l2"` e `None`
também são aceitos. `threshold` descarta magnitudes abaixo do limiar antes da
normalização. Silêncio produz zeros finitos. Essa normalização faz parte da
representação e é independente da futura normalização dos scores de matching.
As convenções seguem a [documentação de librosa 0.11.0](https://librosa.org/doc/0.11.0/_modules/librosa/feature/spectral.html#chroma_cqt).

O artefato registra eixos, classes, avanço temporal, configuração de ambos os
níveis de preprocessing e versões de librosa, NumPy e SciPy. O hash também
identifica taxa, shape e checksum do PCM de entrada, além da proveniência do
arquivo original. A configuração é validada na criação; incompatibilidades
entre parâmetros CQT e áudio (por exemplo, faixa acima de Nyquist ou avanço
incompatível) geram `ValueError` na extração. Sinais muito curtos podem produzir
avisos de padding ou ser rejeitados pelo backend; não são prolongados manualmente.

No Covers80, a extração usa os mesmos MP3 mono a 16 kHz do MFCC. O CQT faz
reamostragens internas para calcular suas oitavas; o extractor não muda a taxa
de entrada nem recupera informação perdida na compressão de origem.

## Matching e scores

O contrato `Matcher` expõe `name`, `version` e
`score(query, candidate) -> SimilarityScore`. O resultado contém os IDs,
representação, matcher, `raw_score`, `higher_is_better` e metadados com versões,
parâmetros e proveniência dos dois artefatos. Não há normalização entre
representações, conversão de distância em similaridade, fusão ou ranking nesta
etapa. O registry `MATCHER_REGISTRY` contém `cosine` e `dtw`.

```python
from mirfusion.matching import CosineConfig, CosineSimilarityMatcher, DTWMatcher

# q e c são RepresentationArtifact da mesma representação, já extraídos.
distance = DTWMatcher().score(q, c)
print(distance.raw_score, distance.higher_is_better)  # distância, False

pooled_cosine = CosineSimilarityMatcher(CosineConfig(pooling="mean", time_axis=1))
similarity = pooled_cosine.score(q, c)
print(similarity.raw_score, similarity.higher_is_better)  # [-1, 1], True
```

O cosseno recebe vetores 1D por padrão, sem achatamento implícito. Para
sequências, `pooling="mean"` produz a média por feature no eixo temporal
declarado; as durações podem diferir. A média perde informação sobre a ordem
temporal e serve como uma alternativa simples de comparação. Vetores nulos,
inclusive médias nulas por cancelamento, são rejeitados porque o cosseno é
indefinido nesses casos. Valores negativos são preservados.

O DTW recebe matrizes 2D com a mesma dimensão de features e comprimentos
temporais livres. `DTWConfig(time_axis=1)` corresponde a `(features, frames)`;
`time_axis=0` aceita `(frames, features)`. O algoritmo usa distância euclidiana
local, alinhamento global, passos diagonal/horizontal/vertical de peso unitário
e nenhuma banda. Por padrão, divide o custo total mínimo pelo comprimento do
caminho encontrado; essa divisão não otimiza o custo médio do caminho.
`DTWConfig(normalization="none")` retorna o custo acumulado sem divisão.
Os metadados preservam custo acumulado e comprimento do caminho em ambos os
casos. Não há invariância explícita à transposição tonal.

O backend DTW é librosa 0.11.0 e tem custo de tempo e memória quadrático no
número de frames. `max_cells` limita o produto dos comprimentos a 10 milhões
por padrão e rejeita pares maiores antes de alocar a matriz de custos. Duas
gravações completas do Covers80 podem ultrapassar esse limite. A futura
execução em escala precisará definir uma resolução temporal apropriada ou
outro matcher; aumentar o limite exige memória compatível. Não há redução
automática de frames.

Ambos os matchers exigem mesmo nome/versão de representação e dimensão de
features. Quando presentes, `metadata.axes` deve concordar nos dois artefatos
e com o eixo temporal declarado. A convenção `metadata.configuration`, usada
pelos extratores atuais, também deve concordar, exceto por `input_shape` e
`input_pcm_checksum`, que identificam cada gravação. Configurações ausentes nos
dois artefatos são aceitas para produtores simples, mas sem verificação de
compatibilidade dos parâmetros de extração. Os hashes completos não são
comparados entre si, pois incluem o PCM específico de cada faixa.

Referências: [DTW de librosa](https://librosa.org/doc/0.11.0/generated/librosa.sequence.dtw.html)
e [definição de distância de cosseno do SciPy](https://docs.scipy.org/doc/scipy/reference/generated/scipy.spatial.distance.cosine.html).

## Tabela de scores e protocolo de retrieval

`grouped_kfold(tracks, n_splits=5, seed=42)` embaralha obras ordenadas usando
NumPy e distribui grupos completos em folds. A ordem original das faixas não
altera o resultado. Cada obra aparece exatamente uma vez no teste e permanece
inteira em uma partição. O balanceamento considera o número de obras, não o
número de gravações. No Covers80, cinco folds contêm 64 obras de treino e 16
de teste cada. Obras com apenas uma gravação são rejeitadas explicitamente.

Em cada partição, todas as faixas são queries e compõem a galeria. Cada query
é comparada a todos os candidatos, excluindo a si mesma; os pares são dirigidos.
Há pelo menos um positivo por query. A galeria de teste contém exclusivamente
faixas de teste; treino usa exclusivamente treino. As mesmas queries/candidatos
são usadas em todas as branches. Não há amostragem de negativos nesta etapa.

```python
from pathlib import Path
from mirfusion.experiments import ScoreBranch, ScoreDatasetBuilder, grouped_kfold
from mirfusion.matching import DTWMatcher
from mirfusion.storage import ParquetScoreRepository

folds = grouped_kfold(dataset.tracks(), n_splits=5, seed=42)
# Mapeamentos track_id -> RepresentationArtifact, extraídos uma única vez.
branches = [
    ScoreBranch("mfcc", DTWMatcher(), mfcc_artifacts),
    ScoreBranch("chroma", DTWMatcher(), chroma_artifacts),
]
table = ScoreDatasetBuilder().build("baseline-001", folds, branches)
repository = ParquetScoreRepository()
repository.save(table, Path("results/baseline-001/scores.parquet"))
restored = repository.load(Path("results/baseline-001/scores.parquet"))
```

`ScoreDatasetBuilder` não lê áudio nem chama extractors; recebe artefatos prontos
e matchers pelo contrato `Matcher`. Trocar ou remover branches não altera o
protocolo. Dados ausentes e folds inválidos são rejeitados antes do matching.
No gerador MFCC/Chroma, artefatos são reutilizados entre pares e folds em memória.
O novo runner MFCC SSM usa o repositório NumPy persistente descrito abaixo; sua
integração no gerador tradicional permanece futura.

`ScoreTable` valida completude, ausência de duplicatas e self-matches, labels,
IDs de obra, tamanho da galeria e semântica dos scores por branch. Cada registro
contém `experiment_id` (na tabela persistida), `fold_id`, `split`, `branch`,
`query_id`, `candidate_id`, `query_work_id`, `candidate_work_id`, `representation`,
`matcher`, `raw_score`, `higher_is_better`, `label`, `gallery_size` e metadados
JSON do score. O label é 1 exatamente quando as duas faixas têm o mesmo work_id.

O contrato `ScoreRepository` permanece independente de formato. O adaptador
`ParquetScoreRepository` usa PyArrow diretamente, sem Pandas, e inclui no mesmo
arquivo schema versionado, seed, IDs efetivos de treino/teste, timestamp UTC,
versão de PyArrow e metadados do experimento. A releitura valida novamente o
protocolo e a tabela. A gravação local publica o arquivo completo atomicamente
e recusa sobrescrever um resultado existente. Esta primeira versão materializa
scores e tabela Arrow em memória; não é uma implementação de streaming.

Para reproduzir um teste pequeno com áudios reais, há um script de composição
sequencial (a execução de experimentos por YAML continua futura):

```bash
python scripts/generate_scores.py \
  --experiment-id scores-smoke \
  --output results/scores-smoke/scores.parquet \
  --n-splits 2 --max-works 4 --duration-seconds 10 --matcher dtw
```

Esse comando extrai MFCC e Chroma uma vez por faixa, gera 96 registros e verifica
a igualdade após salvar/reler o arquivo. O script registra configuração,
fonte/versão do dataset, faixas e obras selecionadas, caminhos relativos,
checksums dos áudios, recorte efetivo, exclusões por seleção e estado do Git.
Recortes e subconjuntos servem para integração; esse resultado não é uma
avaliação científica completa. Sem as opções de recorte/seleção, usa gravações
completas e todas as obras. A escolha de `--matcher cosine_mean` ou `--matcher dtw` é obrigatória; DTW
permanece sujeito a `max_cells`, descrito acima. `--representations mfcc` permite
gerar somente uma branch. Nenhum normalizador ou modelo é treinado pelo script;
validação interna agrupada será necessária antes de ajustar hiperparâmetros
de fusão mantendo os folds externos de teste isolados.


## Baselines de retrieval: rankings e avaliação

A avaliação consome `scores.parquet` e não lê áudio nem extrai features. Cada
branch é avaliada individualmente, sem normalização ou fusão. Por padrão usa
somente `test`, com a mesma galeria completa registrada no protocolo dos scores.

```bash
mirfusion evaluate results/scores-smoke/scores.parquet \
  --output results/baseline-smoke
```

Para gerar e avaliar baselines com todas as 160 gravações completas do Covers80,
cinco folds e cosseno sobre média temporal explicitamente selecionado:

```bash
python scripts/generate_scores.py \
  --experiment-id baseline-cosine-full \
  --output results/baseline-cosine-full/scores.parquet \
  --matcher cosine_mean
mirfusion evaluate results/baseline-cosine-full/scores.parquet \
  --output results/baseline-cosine-full/evaluation
```

`RankingBuilder` ordena cosseno em ordem decrescente e distância DTW em ordem
crescente, sem alterar os scores. Empates exatos usam `candidate_id` em ordem
lexicográfica crescente, sem consultar labels. Esse desempate determinístico
pode afetar métricas em presença de empates e fica registrado no relatório.

`RetrievalEvaluator` recebe rankings prontos pelo contrato `Evaluator`:

- AP: soma das precisões nas posições relevantes, dividida pelo total de
  relevantes na galeria completa. MAP é a média de AP por query.
- RR: inverso da posição do primeiro relevante. MRR é a média de RR por query.
- Recall@K: relevantes encontrados nas primeiras K posições divididos pelo
  total de relevantes da query; não é apenas um indicador de acerto. Quando
  K excede a galeria, usa todos os candidatos.

Rankings vazios, incompletos, sem relevantes, duplicados ou com self-match são
rejeitados. Comparações entre branches exigem as mesmas queries e galerias.
As métricas globais são médias por query, não médias sem ponderação dos folds;
com folds de tamanhos diferentes essas agregações podem divergir. Treino e teste
nunca são agregados juntos. `--split train` permite inspecionar treino em uma
saída separada, sem alterar a avaliação padrão.

A saída contém:

- `rankings.parquet`: posições a partir de 1, scores brutos, labels, IDs de
  query/candidato e obra, branch, fold, split, tamanho da galeria, direção,
  representação, matcher e metadados originais dos scores.
- `metrics.json`: AP/RR/Recall por query, MAP/MRR/Recall por fold e por branch,
  contagens de queries/relevantes, convenções de avaliação, folds, metadados
  do experimento de origem, caminho e SHA-256 do Parquet original e estado Git.

O diretório de saída deve ser novo; resultados existentes não são sobrescritos.
Falhas de escrita removem o diretório recém-criado. Rankings e relatórios são
materializados em memória. A execução por YAML e a CLI unificada continuam futuras.

No Covers80 há somente um relevante por query: AP e RR coincidem nesse caso,
e Recall@K coincide com acerto no top K. Cada fold padrão tem 32 queries de teste
e 31 candidatos por query; resultados dependem dessa galeria e não equivalem
à avaliação contra todas as outras 159 gravações. Cosseno sobre médias temporais
é um baseline simples que descarta a ordem temporal e não implementa invariância
à transposição. Os resultados não demonstram, por si, generalização a outros datasets.

## Protocolo de referência Covers80 e auditoria LabROSA

O protocolo `list1_to_list2` avalia as 80 queries de list1 contra todos os 80
candidatos de list2, sem treino. `list2_to_list1` avalia a direção inversa
separadamente. O protocolo padrão de CV agrupada permanece `grouped_kfold`.

```bash
python scripts/generate_scores.py \
  --protocol list1_to_list2 \
  --experiment-id baseline-list1-to-list2 \
  --output results/baseline-list1-to-list2/scores.parquet \
  --matcher cosine_mean
mirfusion evaluate results/baseline-list1-to-list2/scores.parquet \
  --output results/baseline-list1-to-list2/evaluation
python scripts/validate_labrosa_reference.py \
  --output results/labrosa-audit/audit.json
```

Os dois primeiros comandos executam nosso baseline de cosseno com média temporal;
não implementam o algoritmo de Ellis/Cotton. O terceiro audita a referência local,
sem executar MATLAB/Octave. O Parquet cross-list usa schema version 2; tabelas
anteriores de CV, version 1, continuam suportadas. Em cross-list `fold_id=0`
representa uma unidade de avaliação, não CV; o relatório registra essa semântica,
listas completas e ausência de treino. `--split train` é rejeitado.

Na verificação local, o código distribuído se identifica como próximo de MIREX2006;
a matriz histórica possui duas entradas incompatíveis com as listas corrigidas
(Little Wing/Lodi). A importação rejeita essas diferenças. MATLAB/Octave não
estão disponíveis no PATH e mp3read.m não consta no pacote: o método original
não foi reexecutado. O harness MATLAB preparado permanece não validado em runtime.

Veja [procedimento, evidências e critérios de reprodução](docs/validation/labrosa-reference.md).

A [comparação com tabelas da literatura](docs/validation/comparacao-literatura-covers80.md)
reúne resultados publicados de Chroma, MFCC e fusão no Covers80, junto dos nossos
baselines no protocolo 80×80, distinguindo métodos e condições de avaliação.


## Investigação do baseline MFCC

O resultado de 1/80 corresponde a média temporal e cosseno, não ao matcher DTW
previsto na configuração. `generate_scores.py` continua independente do YAML geral e exige
`--matcher` explícito para evitar uma escolha implícita que descarte o tempo.
Os resultados anteriores permanecem identificados com sua configuração original.

Há um diagnóstico reproduzível que verifica hashes dos áudios/features, a
proveniência dos scores, os rankings por cálculo independente e a extração atual
contra librosa em três faixas. Ele também executa controles de C0, agregação,
normalização por gravação, DTW e embaralhamento temporal:

```bash
python scripts/diagnose_mfcc.py \
  --output results/mfcc-diagnosis
```

O comando reutiliza os NPZ da validação completa em
`results/mfcc-validation-2026-10-06` e os scores do protocolo 80×80 em
`results/baseline-list1-to-list2-2026-11-03`, ambos locais e não versionados.
`--feature-run`, `--scores` e `--dataset-root` permitem informar outros caminhos
compatíveis. Não ignora inconsistências de checksum/configuração nem sobrescreve
saídas. Os controles são exploratórios no teste já observado; não selecionam um
novo baseline oficial ou reproduzem um artigo.

Veja [diagnóstico e evidências](docs/validation/investigacao-mfcc.md).


## MFCC por autossimilaridade e alinhamento local

Há uma nova branch `mfcc_ssm`, baseada em Tralie/Bendich (2015), com janelas
longas de MFCC, blocos de batidas, autossimilaridade e alinhamento local. Ela
preserva o MFCC tradicional e não usa a média temporal do baseline anterior.
A configuração publicada B=14, d=100 e κ=0,1 é fixa no script:

```bash
python scripts/run_mfcc_ssm.py \
  --experiment-id mfcc-ssm-tralie2015 \
  --output results/mfcc-ssm-tralie2015 \
  --workers 3 --max-cells 32000000
```

Executa áudio completo no protocolo 80×80, reutilizando o builder, ranking e
avaliador existentes. Extractor e matcher são independentes. `--workers` governa
somente a extração na camada de execução; o default é sequencial.

Representações ficam em cache NPY+JSON com checksum e chaves que incluem áudio,
configuração, versões e código concreto. Scores por par têm checkpoints. Para
retomar, usar nova saída com o mesmo cache. O diretório final registra manifesto,
snapshot do código, scores, rankings, métricas e conclusão. `execution.json` só
é escrito ao terminar toda a avaliação.

É uma implementação baseada no artigo, com escolhas explícitas de beat tracker,
MFCC, interpolação e precisão; não se presume reprodução exata do número
publicado. Veja [algoritmos, testes e diferenças](docs/representations/mfcc-ssm.md).

A execução completa da branch MFCC SSM obteve **34/80 (42,50%)**, contra
42/80 (52,50%) na configuração publicada de referência. As 6.400 comparações,
os rankings e as métricas foram conferidos independentemente. Resultados locais
em `results/mfcc-ssm-tralie2015-2026-11-04-resume/evaluation/metrics.json`.
Não se declara reprodução exata do resultado do artigo.

A [auditoria do código original de 2015](docs/validation/auditoria-mfcc-ssm-2026-11-04.md)
identificou divergências no cálculo do MFCC, nas SSMs, nos vizinhos e nas bordas
do alinhamento. O resultado34/80 permanece válido para a adaptação local; ainda
não há nova execução que quantifique o efeito de corrigir essas divergências.

## Chroma temporal com transposição e alinhamento local

A branch `beat_chroma_cqt` conserva o Chroma CQT existente e adiciona blocos
sincronizados por batidas. O matcher `chroma_local_alignment` estima a
transposição tonal global (OTI), compara blocos por cosseno e aplica alinhamento
local. Essa branch não reduz a gravação inteira a uma média.

```bash
python scripts/run_chroma_alignment.py \
  --experiment-id chroma-alignment \
  --output results/chroma-alignment \
  --workers 3
```

Parâmetros fixos: 20 batidas por bloco, duas observações por batida, três priors
de tempo e κ=0,1. Usa o mesmo protocolo completo 80×80, sem recortes, e mantém
os resultados antigos separados. Cache e checkpoints permitem retomada em uma
nova saída. `--max-works 4` serve somente para verificar custo e integração.

É uma adaptação de estratégias tonais da literatura com CQT, não uma reprodução
exata de HPCP ou do sistema de Ellis/Cotton. Veja
[configuração, testes e limitações](docs/representations/beat-chroma.md).

Resultado da avaliação completa: **Chroma temporal 43/80 (53,75%)**, contra
13/80 (16,25%) com média+cosseno, nas mesmas queries/candidatos. MAP/MRR passou
de 0,260335 para 0,585187. Execução: 234,5 s, com rankings e métricas conferidos
independentemente. Artefatos em
`results/chroma-alignment-full-2026-11-04/evaluation/metrics.json`.

## Normalização e fusão simples de scores

`FusionExperimentRunner` recebe uma `ScoreTable` pronta e fábricas dos contratos
`ScoreTransformer` e `FusionStrategy`. Não lê áudio nem conhece os extractors.
`FusionExperimentConfig` valida o YAML e resolve os registries antes de carregar
os scores. Cada fold recebe instâncias novas, ajustadas apenas nos seus pares
de treino. Os baselines selecionados são preservados para comparação nas mesmas
queries e galerias; uma única branch também é aceita.

Normalizadores disponíveis: `identity`, `standard` (desvio populacional) e
`minmax`. Scores de distância são negados antes da transformação, de modo que
todas as entradas da fusão tenham maior = melhor. `identity` só orienta a direção,
sem compatibilizar escalas. MinMax não recorta valores de teste fora de [0, 1].
Uma branch constante no treino recebe zero em standard/minmax, inclusive no teste.
Isso neutraliza uma escala que não pode ser estimada pelo treino.

`MeanFusion` calcula a média aritmética; `WeightedMeanFusion` calcula a soma
ponderada com pesos nomeados, não negativos e cuja soma deve ser 1. Os pesos
são fixos na configuração: este executor não faz busca ou seleção de pesos.
Qualquer seleção futura requer validação interna agrupada por obra.
Nessas duas estratégias, `fit()` apenas valida as entradas; não aprende pesos
usando os labels. O ajuste realizado no treino é o dos normalizadores por branch.

Exemplo sobre a tabela completa já existente de MFCC/Chroma com cosseno:

```bash
mirfusion fusion run \
  results/baseline-cosine-full-2026-11-03/scores.parquet \
  configs/fusion_baseline_mean.yaml \
  --output results/fusion-baseline-mean
```

A execução cria um diretório novo com `config.json`, `metadata.json`,
`scores.parquet`, `models/fold_N.json`, `source_snapshot/` e
`evaluation/{rankings.parquet,metrics.json}`. A tabela contém os scores brutos
dos baselines e os scores finais da branch `fusion:mean` ou `fusion:weighted_mean`.
Os scores normalizados de cada par ficam nos metadados do score final. Modelos
JSON guardam feature_order, pesos, normalizadores, seed e obras de treino/teste.
São registrados hash do Parquet de origem, versões, Git e hashes do código.
Diretórios existentes não são sobrescritos; uma falha de escrita remove a saída
incompleta. JSON é suficiente para estas estratégias sem parâmetros aprendidos
de fusão; o adaptador joblib será necessário para a regressão logística.

```python
from pathlib import Path
from mirfusion.domain.models import FusionInput
from mirfusion.fusion import load_fold_model

model = load_fold_model(Path("results/fusion-baseline-mean/models/fold_0.json"),
                        available_features=["mfcc", "chroma"])
score = model.predict_score(FusionInput("query", "candidate", {"mfcc": 0.7, "chroma": 0.8}))
```

O modelo recarregado transforma scores brutos usando os parâmetros salvos; não
refaz o ajuste. Features ausentes ou adicionais são rejeitadas.

### Preparar os baselines temporais para fusão

Os resultados anteriores de MFCC SSM e Chroma temporal usam cross-list 80×80,
sem treino. O executor recusa esses Parquets para impedir ajuste no teste.
O adaptador abaixo reaproveita os manifestos e caches de representações para
gerar pares dentro dos folds agrupados, verificando hashes dos áudios e features.
Calcula cada direção independentemente e mantém checkpoints por par, sem
reextração. Esta primeira versão aceita os dois matchers temporais existentes.
Os caminhos no YAML de preparação são relativos ao próprio arquivo.

```bash
python scripts/build_cached_scores.py configs/cached_traditional_scores.yaml \
  --output results/traditional-grouped
mirfusion fusion run results/traditional-grouped/scores.parquet \
  configs/fusion_mean.yaml --output results/traditional-mean
mirfusion fusion run results/traditional-grouped/scores.parquet \
  configs/fusion_weighted.yaml --output results/traditional-weighted
```

Para um smoke de integração, acrescente `--max-works 5` somente ao primeiro
comando. Ele preserva as cinco divisões configuradas, mas tem galerias pequenas
e não constitui benchmark. Os pesos iguais do exemplo ponderado servem também
como controle de equivalência com a média, não como otimização de desempenho.

O protocolo agrupado usa todas as faixas de teste como queries e candidatos,
excluindo self-match; tem galerias diferentes do cross-list. Não comparar seus
agregados diretamente com os resultados 80×80. Além disso, os algoritmos
tradicionais já foram inspecionados no Covers80: isolar o fit por fold não elimina
essa exposição prévia no desenvolvimento. Generalização exige avaliação adicional.

Validação em 2026-11-04: suíte completa com 172 testes aprovados. A integração
com a tabela completa de cosseno produziu 258.720 scores (baselines preservados
mais fusão) e 480 rankings de teste, com 86.240 scores fundidos conferidos por
fórmula independente. Artefatos em
`results/fusion-baseline-cosine-mean-verified-2026-11-04/`.
Os caches temporais foram validados em cinco obras, com 580 scores de origem,
870 após cada fusão e 30 rankings por execução. Artefatos em
`results/fusion-temporal-{mean,weighted}-verified-smoke-2026-11-04/`.
Cada execução possui `independent_validation.json`, verificando scores,
preservação dos baselines, ranks, métricas e hashes. A execução completa posterior
está descrita ao final desta seção.

### Teste de combinações em um subconjunto

`run_combinations.py` combina os scores determinísticos históricos de MFCC e
Chroma (média temporal + cosseno) com MFCC SSM e Chroma temporal (alinhamento
local). Reindexa somente os scores brutos independentes de treinamento, exigindo
scores idênticos entre folds de origem, checksums iguais e áudio completo. As
fusões antigas não podem ser reindexadas. Os normalizadores são ajustados de
novo apenas no treino do protocolo alvo.

```bash
python scripts/build_cached_scores.py configs/cached_traditional_scores.yaml \
  --max-works 20 --output results/combinations-temporal-scores
python scripts/run_combinations.py \
  --traditional-scores results/baseline-cosine-full-2026-11-03/scores.parquet \
  --temporal-scores results/combinations-temporal-scores/scores.parquet \
  --output results/combinations-test
python scripts/audit_combinations.py results/combinations-test
```

O plano salvo antes das fusões contém quatro baselines, as 11 combinações de
duas ou mais branches com média e 28 combinações ponderadas: cada branch recebe
70% por vez, com os 30% restantes distribuídos entre as outras. Não há busca
adaptativa ou seleção de pesos no teste. `summary.json` reúne as 43 condições;
cada execução mantém configuração, scores, modelos por fold, rankings e métricas.
`audit_combinations.py` confere os scores fundidos por fórmula independente e
recalcula ranks e métricas, exigindo queries e galerias idênticas.

`--max-works 20` seleciona as primeiras 20 obras em ordem alfabética, com áudio
completo: 40 gravações, cinco folds, oito queries por fold e sete candidatos
por query. É um teste exploratório, não uma amostra aleatória nem o benchmark
completo. Recall@10 é trivial nessa galeria. MAP e MRR coincidem porque há uma
outra versão relevante por query. O maior resultado observado entre os pesos
é descritivo: escolher pesos por ele exigiria nova validação isolada.

### Executar todas as obras

Para usar as 80 obras, omita `--max-works`. O pré-cálculo aceita processos na
camada de orquestração, mantém checkpoints por par dirigido e não modifica os
algoritmos de matching. Scores de execuções anteriores só são importados após
verificação de código do matcher, versões, configurações e proveniência.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  python scripts/build_cached_scores.py configs/cached_traditional_scores.yaml \
  --workers 3 --output results/combinations-full-temporal-scores
python scripts/run_combinations.py \
  --traditional-scores results/baseline-cosine-full-2026-11-03/scores.parquet \
  --temporal-scores results/combinations-full-temporal-scores/scores.parquet \
  --output results/combinations-full
python scripts/audit_combinations.py results/combinations-full
python scripts/report_combinations.py results/combinations-full
```

Esse protocolo tem 160 queries por condição, distribuídas em cinco folds com
32 gravações de teste e 31 candidatos por query. Usa todas as gravações, mas
não é o protocolo cross-list 80×80 nem a galeria completa de 159 candidatos.
A auditoria verifica scores por fórmula independente, normalizadores ajustados
no treino, obras disjuntas, feature_order, pesos, galerias, ranks e métricas por
query/fold. O relatório exporta todas as condições, resultados por fold e
intervalos bootstrap para a média MFCC SSM + Chroma temporal contra seus
componentes, reamostrando obras com as duas gravações juntas. Esses intervalos
são condicionados aos scores salvos, sem reajuste dos modelos a cada amostra.

Os pesos permanecem predefinidos como no teste de 20 obras. O uso completo do
Covers80 não elimina a exposição prévia ao dataset durante o desenvolvimento.

Execução completa em 2026-11-04: quatro baselines e 39 fusões em todas as 80
obras. A média MFCC SSM + Chroma temporal obteve 104/160 acertos (65%) e
MAP/MRR 0,716362, contra 92/160 (57,5%) e MAP/MRR 0,638840 do melhor componente
isolado. As ponderações predefinidas não superaram essa média em top-1.
A auditoria passou para 3.363.360 scores fundidos, 195 modelos por fold e 6.880
rankings, além de 180 testes automatizados. Resultados, tabelas, intervalos
bootstrap condicionais por obra, snapshots e verificações em
`results/combinations-full-2026-11-04/`, especialmente `report.md`,
`summary.csv`, `fold_metrics.csv`, `paired_comparisons.json`,
`independent_validation.json` e `protocol_validation.json`.

[Gráfico dos baselines e das combinações por média](docs/validation/combinacoes-covers80-completo.png).


## Fusão aprendida com validação interna agrupada

`LogisticRegressionFusion` aprende a probabilidade da classe 1 com regressão
logística L2 (`lbfgs`). Recebe somente `FusionInput` com scores nomeados; a
ordem da matriz é sempre `feature_order`. `C`, `max_iter`, `random_state` e
`class_weight` (`null` ou `balanced`) são configuráveis. Ajustes sem convergência
falham antes da persistência. O balanceamento é opcional e não é calibração
probabilística para a prevalência de avaliação.

```bash
mirfusion fusion run \
  results/combinations-full-2026-11-04/scores.parquet \
  configs/fusion_logistic.yaml \
  --output results/fusion-logistic-nested-v1
```

A seção opcional `selection` define `n_splits`, `seed` e `param_grid` (listas de
valores por parâmetro). O produto cartesiano é avaliado na ordem declarada.
Para cada fold externo, a seleção usa somente suas obras de treino, subdivididas
em folds internos. Pares de treino e validação contêm ambos os áudios na mesma
partição; pares entre partições são descartados. Cada treino interno precisa de
pelo menos duas obras para conter negativos. Galerias de validação são completas,
excluem a própria gravação e preservam todas as versões relevantes.

Normalizadores são reajustados exclusivamente no treino de cada fold interno.
A seleção maximiza MAP médio por query nas validações internas, com desempate
pelo primeiro candidato declarado. Depois, normalizadores e fusão são ajustados
novamente no treino externo inteiro usando os parâmetros selecionados. O teste
externo mantém as queries e galerias dos baselines. Sem `selection`, os parâmetros
são fixos e a fusão é ajustada diretamente no treino externo.

A reutilização dos scores nesta etapa pressupõe componentes fixos, independentes
de treinamento, como os matchers tradicionais atuais e futuros encoders congelados.
Scores de uma fusão já ajustada são recusados na seleção interna. Componentes
aprendidos no dataset exigirão geração out-of-fold e orquestração própria; esta
entrega não implementa treinamento de extractors ou matchers.

Cada `models/fold_N.json` registra coeficientes, intercepto, classes, iterações,
parâmetros, `feature_order`, normalizadores e proveniência. Quando há seleção,
inclui candidatos, MAP por fold interno, protocolo com IDs de treino/validação,
tamanho das galerias, parâmetros dos normalizadores e escolha final. Os modelos
aprendidos também são gravados em `models/fold_N.joblib`; ambos os formatos podem
ser carregados por `load_fold_model`. A recarga valida features e o script confere
todas as predições contra os scores produzidos antes da gravação. Carregue arquivos
joblib somente de fontes confiáveis.

O YAML de exemplo fixa a dupla MFCC SSM + Chroma temporal e busca apenas `C`.
Essa dupla foi escolhida após exploração prévia do Covers80: a validação interna
isola a busca de hiperparâmetros do teste externo, mas não elimina essa exposição
anterior nem torna o dataset uma confirmação independente.

Validação local em 2026-11-04: 189 testes aprovados e execução completa nos cinco
folds externos do Covers80, com 160 queries por condição e 31 candidatos por
query. Foram conferidos independentemente 86.240 scores fundidos e 480 rankings
(incluindo os dois componentes), além da identidade das galerias com a média.
Artefatos em `results/fusion-logistic-nested-2026-11-04/`; a auditoria pode ser
reexecutada com `python results/fusion-logistic-nested-2026-11-04/validate_run.py`.

Para repetir a comparação completa por regressão logística (as 11 combinações
de duas, três ou quatro branches, com a mesma grade de C e os mesmos folds):

```bash
python scripts/run_logistic_combinations.py \
  results/combinations-full-2026-11-04/scores.parquet \
  --output results/logistic-combinations-full-nova-execucao
```

O plano é salvo antes dos ajustes. Cada condição possui configuração, modelos,
scores, rankings e métricas próprios; o diretório principal contém `summary.json`
e `summary.csv`. Para exportar a imagem no formato da comparação por média,
instale Matplotlib no ambiente (`python -m pip install matplotlib`) e execute:

```bash
python scripts/plot_logistic_combinations.py \
  results/logistic-combinations-full-nova-execucao \
  --output docs/validation/combinacoes-regressao-covers80-completo.png
```

Matplotlib é necessário somente para exportar o gráfico. A figura preserva os
baselines e apresenta Recall@1 de cada fusão, sem selecionar combinações no teste.

Rodada completa de regressão em 2026-11-04: 11 combinações, 55 modelos por fold,
948.640 scores fundidos e 1.760 rankings conferidos independentemente. Resultados
em `results/logistic-combinations-full-2026-11-04/`, com tabelas em `summary.csv`
e análise em `report.md`.
[Gráfico das combinações por regressão logística](docs/validation/combinacoes-regressao-covers80-completo.png).


## Experimento completo por YAML

O builder valida nomes e parâmetros de todos os componentes ativos antes da
extração, carrega o dataset, seleciona obras completas, gera folds por `work_id`
e injeta os componentes no runner. O runner executa as dependências em ordem
sequencial e não contém condicionais por representação ou estratégia concreta.

```bash
# Integração: oito obras e recortes explícitos de 10 segundos.
mirfusion experiment run configs/experiment_smoke.yaml

# Áudio integral do Covers80, MFCC/Chroma + cosseno e regressão logística.
mirfusion experiment run experiment_config.yaml

# Também é possível escolher um diretório novo explicitamente.
mirfusion experiment run experiment_config.yaml --output results/experimento-novo
```

Sem `--output`, a execução gera um ID com nome, horário UTC e sufixo aleatório
em `storage.results_dir`. Caminhos dentro do YAML são relativos ao diretório do
próprio arquivo; o `--output` é relativo ao diretório do comando. A cópia salva de
`config.yaml` contém caminhos absolutos e parâmetros efetivos dos extractors e
matchers para permitir replay. Chaves YAML duplicadas, campos desconhecidos e
parâmetros inválidos são recusados.

```python
from pathlib import Path
from mirfusion.experiments.builder import PipelineBuilder
from mirfusion.experiments.config import ExperimentConfig

runner = PipelineBuilder(ExperimentConfig.load(Path("experiment_config.yaml"))).build()
result = runner.run()
# result.experiment_id, result.metrics e caminhos dos artefatos produzidos
```

Os datasets registrados são `covers80` e `manifest`. Para um manifesto local:

```yaml
dataset:
  name: manifest
  root: ../data/audio
  params:
    manifest_path: ../data/manifest.json
```

`dataset.max_works` seleciona as primeiras obras em ordem lexical, preservando
todas as versões de cada obra. `preprocessing.duration_seconds` recorta desde o
início, antes da reamostragem; ambos são controles de integração e a execução é
marcada como `integration_smoke`. A ordem comum é recorte, reamostragem, mono e
normalização por pico; cada extractor conserva seu preprocessing específico.
As durações e taxas originais e processadas ficam no manifesto de representações.

As quatro representações registradas são `mfcc`, `chroma_cqt`, `mfcc_ssm` e
`beat_chroma_cqt`. Os matchers são `cosine`, `dtw`, `ssm_local_alignment` e
`chroma_local_alignment`. Para MFCC/Chroma com cosseno, `pooling: mean` deve ser
explícito; para os métodos temporais, selecione o matcher de alinhamento
correspondente. Os parâmetros de Chroma do extractor por batidas ficam no objeto
`extractor.params.chroma`. O limite `max_cells` do DTW continua sendo respeitado;
o runner não reduz sequências automaticamente.

`enabled: false` remove uma branch do plano. `fusion: null` (ou a ausência da
seção) avalia somente as representações ativas, inclusive uma representação
isolada. Para fusão, use `strategy: mean`, `weighted_mean` ou
`logistic_regression`; a seção opcional `fusion.selection` usa o mesmo protocolo
interno já documentado. Normalizadores e fusão são sempre ajustados somente no
treino apropriado. `evaluation.metrics` escolhe MAP, MRR e Recall@1/5/10 por query,
fold e condição. As galerias são iguais entre baselines e fusão.

Cada execução produz:

```text
<experiment-id>/
├── config.yaml
├── manifest.json                 # fonte, checksums, exclusões e folds efetivos
├── metadata.json                 # versões, Git, dependências, contagens e métricas
├── representation_manifest.json  # chaves de cache, shapes e preprocessing efetivo
├── raw_scores.parquet            # presente quando há fusão
├── scores.parquet                # baselines e, quando configurada, fusão
├── models/                       # modelos por fold, quando há fusão
├── evaluation/
│   ├── rankings.parquet
│   └── metrics.json
└── source_snapshot/
```

A extração é executada uma vez por gravação/configuração e seus artefatos são
persistidos em NumPy. A chave inclui identidade da faixa, checksum do áudio,
nome/versão/configuração efetiva do extractor, preprocessing, versões numéricas
e hashes do código de representações/preprocessing. Faixas com bytes idênticos
e IDs distintos mantêm identidades independentes. Trocar apenas matcher, fusão
ou seleção de hiperparâmetros reutiliza as features. O builder e o runner
verificam checksums dos áudios; um arquivo alterado após o build exige reconstruir
o plano. Cache corrompido é recusado. Artefatos produzidos pelos scripts antigos
permanecem preservados; este runner usa seu próprio namespace de chaves.

O matching reutiliza cada score dirigido entre os folds aplicáveis durante a
execução. As matrizes de representações são carregadas com LRU limitado por
`storage.max_cache_bytes`. Scores brutos são persistidos para permitir novas
fusões com `scripts/run_fusion.py`, sem repetir extração ou matching.
Diretórios existentes não são sobrescritos. Uma falha remove somente a saída
incompleta da execução; o cache válido permanece disponível para uma nova tentativa.

Para adicionar representação ou matcher, registre sua classe e o construtor da
configuração em `EXTRACTOR_REGISTRY`/`EXTRACTOR_CONFIG_REGISTRY` ou
`MATCHER_REGISTRY`/`MATCHER_CONFIG_REGISTRY`. Configurações são dataclasses e
construtores recebem essa configuração como primeiro argumento. Novos datasets
entram em `DATASET_REGISTRY`; novas fusões continuam entrando em `FUSION_REGISTRY`.
Essas extensões não exigem alteração do runner. O plano expõe `dependencies` para
inspeção das etapas; não há framework externo de orquestração nem execução paralela.


Validação do runner geral em 2026-11-04: 205 testes aprovados. Smoke real de oito
obras/16 gravações do Covers80, com recortes explícitos de 10 segundos,
reamostragem de 16 kHz para 22,05 kHz, MFCC + Chroma, dois folds externos e
regressão logística com seleção interna agrupada. A primeira execução extraiu
32 artefatos; as repetições reutilizaram os 32, com scores brutos e métricas
idênticos. Foram conferidos independentemente 448 scores brutos, 48 rankings,
normalizadores de treino e taxas/durações processadas. Artefatos e auditoria em
`results/pipeline-smoke-final-2026-11-04/independent_validation.json`. Esses
recortes validam a integração, não o desempenho científico dos métodos.


## Estudos de ablação por YAML

`AblationBuilder` e `AblationRunner` executam uma família de condições sobre uma
única tabela de scores brutos. As combinações são definidas antes da execução e
persistidas em `plan.json`. A extração e o matching da união de representações
acontecem somente uma vez; cada condição consome os mesmos scores, folds, queries
e galerias completos. Não há escolha automática da combinação pelo teste.

```bash
# Integração: experimento-base pequeno, cinco condições.
mirfusion ablation run configs/ablation_smoke.yaml

# Scores completos existentes: quatro baselines e 22 fusões.
mirfusion ablation run configs/ablation_traditional_scores.yaml

# Saída opcional explícita, sempre em diretório novo.
mirfusion ablation run configs/ablation_smoke.yaml --output results/ablacao-nova
```

A configuração aceita exatamente uma fonte, com caminho relativo ao YAML:

```yaml
study:
  name: traditional_ablation
source:
  scores: ../results/meu-experimento/raw_scores.parquet
ablation:
  representations: [mfcc, chroma, mfcc_ssm, beat_chroma]
  combinations:
    min_size: 1
    max_size: 4
  fusion_strategies:
    - mean
    - strategy: logistic_regression
      params:
        max_iter: 1000
        random_state: 42
      selection:
        n_splits: 3
        seed: 42
        param_grid:
          C: [0.01, 0.1, 1.0, 10.0]
score_processing:
  normalization:
    type: standard
evaluation:
  metrics: [map, mrr, recall_at_1, recall_at_5, recall_at_10]
storage:
  results_dir: ../results
```

Para gerar os scores pelo runner geral, troque `source` por:

```yaml
source:
  experiment: experiment_smoke.yaml
```

Nesse modo, o experimento-base fornece dataset, preprocessing, extractors,
matchers, cache e protocolo. Somente as representações solicitadas são
materializadas; elas precisam estar ativas no YAML de origem. A fusão do
experimento-base é desconsiderada, pois cada fusão pertence a uma condição do
estudo. A execução da fonte fica em `source/`, com seu manifesto e snapshot.

Para Parquet existente, a fonte é lida uma vez a partir de um snapshot com
SHA-256 registrado. Branches extras são descartadas. As branches selecionadas
devem conter scores brutos de componentes fixos, independentes de treinamento.
Scores de uma fusão anterior são recusados; componentes aprendidos no dataset
precisarão de geração out-of-fold própria. O protocolo deste executor é a CV
agrupada com treino/teste; scores cross-list sem treino não são aceitos. Os folds
da fonte são preservados integralmente.

`min_size` e `max_size` limitam o tamanho dos subconjuntos, sem alterar o conjunto
de queries ou candidatos. Subconjuntos de uma representação são avaliados uma
única vez como baselines, com scores brutos e sua direção original. Para tamanhos
maiores, cada subconjunto recebe cada estratégia declarada. Para estudar a
remoção de uma branch entre quatro, use `min_size: 3` e `max_size: 4`: o plano
incluirá o conjunto completo e as quatro triplas. Quatro representações com média e regressão geram quatro baselines e 22 fusões.
IDs de condições são determinísticos para o mesmo plano e os modelos preservam
a ordem de features declarada. Campos desconhecidos, condições duplicadas,
branches ausentes e configurações inviáveis de validação interna são recusados.

As estratégias aceitam um nome simples ou um objeto com `strategy`, `params` e
`selection`. Para pesos relativos que devem acompanhar subconjuntos, use:

```yaml
fusion_strategies:
  - strategy: weighted_mean
    subset_weights:
      mfcc: 1.0
      chroma: 2.0
      mfcc_ssm: 3.0
      beat_chroma: 4.0
```

O planejador seleciona apenas os pesos do subconjunto, divide por sua soma e
passa o resultado em `params.weights` à estratégia. Assim, a dupla MFCC/Chroma
recebe pesos 1/3 e 2/3. Os pesos devem ser não negativos e cobrir todas as
representações declaradas; uma combinação com soma zero é inválida. Para pesos
já definidos para uma única combinação, também é possível usar `params.weights`
diretamente. Não combine esse campo com `subset_weights`. A normalização dos
pesos é explícita no plano; não ocorre busca por pesos usando os resultados.

Cada condição de fusão recebe novos normalizadores e modelos por fold. A
regressão usa apenas as features daquele subconjunto e refaz seleção interna e
ajuste no treino externo correspondente. Alterar scores do teste externo não
altera a seleção nem os parâmetros aprendidos. Modelos salvos são recarregados
e suas predições são comparadas com os scores produzidos.

```text
<study-id>/
├── config.yaml
├── plan.json
├── manifest.json
├── metadata.json
├── source_scores.parquet
├── source/                       # quando a fonte é um experimento
├── conditions/
│   └── <condition-id>/
│       ├── condition.json
│       ├── scores.parquet
│       ├── models/               # somente nas fusões
│       └── evaluation/
│           ├── rankings.parquet
│           └── metrics.json
├── summary.json
├── summary.csv
├── fold_metrics.csv
├── query_metrics.csv
├── report.md
└── source_snapshot/
```

O resumo contém uma linha por condição, com representações, estratégia,
parâmetros, normalização e métricas. Os CSVs por query e fold preservam os dados
para análises posteriores. Nas condições de fusão, a avaliação local também
mantém os baselines correspondentes; os relatórios consolidados incluem somente
o resultado alvo de cada condição. Diretórios existentes não são sobrescritos;
falhas removem a saída incompleta do estudo e preservam a fonte externa e o cache.
Novas representações e fusões usam os registries existentes, sem alterar o
planejador ou o executor de ablação.


Validação da ablação genérica em 2026-11-04: 216 testes aprovados. O smoke com
experimento-base do Covers80 gerou cinco condições (dois baselines e média,
média ponderada e regressão), reutilizando 32 artefatos de oito obras/16 faixas
com recortes de 10 segundos. A repetição a partir do Parquet produziu os mesmos
scores e métricas. A auditoria independente conferiu 672 scores fundidos, seis
modelos e 80 rankings alvo, com galerias compartilhadas e normalizadores
ajustados somente no treino. Evidências em
`results/ablation-generic-scores-smoke-2026-11-04/independent_validation.json`;
o estudo com extração/matching únicos está em
`results/ablation-generic-smoke-2026-11-04/`. O plano completo de quatro
representações com média e regressão foi validado com 26 condições; essa rodada
completa não foi executada nesta entrega.


Validação da CLI em 2026-11-04: 221 testes aprovados, cobrindo ajuda/versão,
argumentos inválidos, mensagens de erro, debug, compatibilidade dos scripts e
execução no layout instalado sem checkout. O console `mirfusion` foi registrado
com instalação editável; um wheel também foi construído e instalado
isoladamente, executando fusão e snapshots fora do checkout.
A ablação pequena do Covers80 foi repetida pela CLI com cinco condições e
32 artefatos em cache; scores brutos e métricas coincidiram com o executor
anterior. Fusão, avaliação e wheel produziram resultados equivalentes. Controles
em `results/cli-package-validation-2026-11-04/validation.json` e
`results_validation.json`; artefatos em `results/cli-ablation-smoke-2026-11-04/`,
`results/cli-fusion-smoke-2026-11-04/` e `results/cli-evaluation-smoke-2026-11-04/`.
