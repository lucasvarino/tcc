# Plano e estado da integração MOVE

Este documento delimita a integração do encoder MOVE no MIRFusion. Ele registra
o que faz parte da implementação, quais validações já foram realizadas e o que
ainda precisa ser concluído antes da avaliação final do TCC.

## Escopo implementado

O MOVE é usado como representação neural pré-treinada e congelada. O pipeline
não treina o encoder nem o frontend crema; somente estratégias de fusão
supervisionadas podem ser ajustadas.

O fluxo implementado é:

```text
AudioArtifact
  -> CQT crema modernizado
  -> crema chord_pitch (12 classes)
  -> expansão circular para 23 classes
  -> MOVE-16000 congelado
  -> RepresentationArtifact
  -> squared_euclidean
  -> normalização ajustada no treino
  -> fusão/ranking/avaliação
```

`NeuralEmbeddingExtractor` depende do contrato `NeuralEmbeddingBackend`. A
implementação inicial é `MOVEBackend`, mas extractors, matchers e fusões não
dependem da classe concreta do backend.

## Recursos e reprodutibilidade

O comando abaixo baixa os recursos em revisões fixas:

```bash
python -m pip install -e '.[neural]'
python scripts/download_move_models.py
```

O download verifica SHA-256 antes de instalar os arquivos. A inferência nunca
faz download. Revisões, hashes, versões das bibliotecas e parâmetros do frontend
entram na proveniência e na chave do cache da representação.

Os recursos externos não são versionados neste repositório. Licenças e fontes
estão descritas em `THIRD_PARTY_NOTICES.md` e no manifesto produzido pelo
download.

## Validações concluídas

- Testes unitários do contrato neural, política para áudio curto, layout de 23
  classes, matcher e invalidação seletiva de cache.
- Comparação do port do head `chord_pitch` com um grafo Keras reconstruído a
  partir dos mesmos pesos.
- Comparação do embedding com chamada direta ao código MOVE oficial.
- Smoke real de 16 faixas/8 obras, repetido integralmente com cache.
- Ablação smoke de 11 condições sobre MFCC, Chroma e MOVE.
- Reprodução externa com features crema-PCP oficiais do Da-TACOS: 15.000
  embeddings, 13.000 queries e MAP 0,506663966, consistente com 0,507 publicado.
- Auditorias independentes de embeddings selecionados, scores, rankings,
  métricas e modelos de fusão.

Os resultados pesados permanecem em `results/` e `artifacts/`, fora do Git. O
README registra os comandos e os resumos necessários para reproduzi-los.

## Limites conhecidos

O frontend de áudio usa librosa 0.11 e `soxr_hq`, enquanto o software histórico
do crema usava versões antigas do ecossistema. A equivalência das redes sobre os
mesmos tensores foi validada, mas isso não prova equivalência do frontend de
áudio. Os artefatos são marcados como
`experimental_modern_frontend`.

O Covers80 distribui MP3 mono de 16 kHz e 32 kbps. Reamostrar para 44,1 kHz não
recupera conteúdo ausente. Também não há evidência pública suficiente para
excluir sobreposição entre obras do Covers80 e os dados usados para produzir os
checkpoints publicados; isso deve ser tratado como ameaça à validade.

O MOVE requer pelo menos 320 frames do frontend, aproximadamente 29,73 segundos.
O padrão rejeita gravações menores; zero-padding só ocorre quando solicitado
explicitamente por configuração.

## Experimento principal concluído

Em 2026-11-12, as 160 gravações do Covers80 foram processadas em duração
completa com as mesmas cinco partições agrupadas por obra para MFCC-SSM,
Chroma temporal e MOVE. Foram executadas 15 condições: três representações
individuais e quatro subconjuntos com média, média ponderada e regressão
logística. Os pesos relativos foram predefinidos como MFCC=1, Chroma=1 e MOVE=2.

MOVE isolado obteve MAP/MRR 0,914992 e Recall@1 0,8875. O maior MAP observado,
0,932686, foi da média ponderada MFCC-SSM + MOVE. A hipótese principal foi a
regressão nas três representações contra MOVE: diferença de MAP +0,005660,
IC95% [−0,005729; +0,018045] e p de Wilcoxon com correção de Holm 0,297952.
O resultado não sustenta uma melhora estatisticamente significativa sobre MOVE
isolado no protocolo adotado.

O relatório versionado, as comparações pareadas e as tabelas CSV/LaTeX estão em
`reports/final-experiments-2026-11-12/`. A auditoria independente validou as
métricas globais e por fold, a identidade das galerias, a separação por obra,
a seleção interna, os modelos e o hash dos 258.720 scores de origem.

Permanece como trabalho científico futuro avaliar a generalização em outros
datasets com áudio, esclarecer eventual sobreposição do pré-treinamento com
Covers80 e comparar o frontend moderno com o frontend histórico completo.
