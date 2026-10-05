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

Extração de representações, matching, fusão e avaliação ainda não foram
implementados.

## Desenvolvimento

Requer Python 3.12 ou superior.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -m unittest discover -s tests -v
```

Para executar os testes diretamente a partir do código, sem instalar o pacote:

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

## Estrutura

```text
src/mirfusion/
└── domain/
    └── models/
        ├── track.py
        └── ground_truth.py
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
continua identificando o arquivo original; um futuro cache deve considerar
também a configuração de preprocessing. Reamostragem ainda não foi implementada.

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
de áudio ou uma nova localização dos mesmos arquivos. Splits ainda não foram
implementados.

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

## Próxima etapa

Definir `RepresentationArtifact` e o contrato `RepresentationExtractor` antes
da primeira implementação de representação tradicional.
