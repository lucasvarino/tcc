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
librosa 0.11.0. Matching, fusão e avaliação ainda estão pendentes.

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

## Estrutura

```text
src/mirfusion/
├── domain/
│   ├── models/
│   │   ├── track.py
│   │   ├── ground_truth.py
│   │   ├── audio.py
│   │   └── representation.py
│   └── protocols/
│       └── extractor.py
├── datasets/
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
cache e persistência serão implementados posteriormente.

## Próxima etapa

Implementar os matchers de cosseno e DTW, com contrato e semântica explícita
dos scores (similaridade ou distância). Depois, gerar a tabela de scores e
avaliar MFCC e Chroma individualmente. Reamostragem específica continua pendente.
O arquivo `experiment_config.yaml` é um esboço de configuração futura; builder,
runner, representação neural e execução por CLI ainda não estão implementados.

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
