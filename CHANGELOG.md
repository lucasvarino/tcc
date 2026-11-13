# Changelog

Histórico incremental de implementação do MIRFusion. As entradas abaixo ainda
não correspondem a uma versão publicada.

## Não lançado — 2026-11-13

### Benchmark de tempo e recursos

- Benchmark isolado das três representações sobre as mesmas seis faixas de
  duração curta, mediana e longa, com três passagens e limites single-thread.
- Tempo de extração, fator de tempo real, CPU, pico de RSS, tamanho dos
  artefatos, leitura do cache e latência/throughput de matching persistidos.
- Reexecução medida das 15 condições de ablação, incluindo folds externos,
  seleção interna, saída em disco e pico de memória.
- Relatório Markdown, tabelas CSV/LaTeX, JSONs brutos e figura científica em
  PNG/PDF, com hardware, protocolo e limitações explícitos.

## Não lançado — 2026-11-12

### Experimentos finais e exportação LaTeX

- MOVE executado em áudio completo nas 160 gravações do Covers80, com cache
  integral na repetição e MAP/MRR 0,914992.
- Estudo final com 15 condições, cinco folds externos agrupados por obra, fusões
  ajustadas apenas no treino e regressão com seleção interna agrupada.
- Melhor valor observado em MFCC-SSM + MOVE ponderado: MAP 0,932686; comparação
  principal da regressão tripla contra MOVE sem diferença estatística sustentada.
- Bootstrap pareado por obra, Wilcoxon com correção de Holm e relatório compacto
  reunindo Covers80, estudo complementar Da-TACOS e reprodução externa do MOVE.
- Exportação LaTeX para resumos globais, folds, queries e todas as tabelas do
  relatório, pronta para inclusão com `\input` e `booktabs,longtable`.
- Auditoria independente das 2.400 métricas por query, 75 agregados por fold,
  partições internas/externas, 80 modelos e SHA-256 dos scores de origem.

## Não lançado — 2026-11-11

### Representação neural MOVE

- Contrato `NeuralEmbeddingBackend` e `NeuralEmbeddingExtractor`, mantendo o
  encoder desacoplado do pipeline, do matcher e da fusão.
- Backend MOVE-16000 congelado em CPU, com frontend crema-PCP portado para
  PyTorch e CQT modernizado em librosa 0.11; pesos e código oficial são obtidos
  somente por comando explícito, em revisões fixas e com SHA-256 validado.
- Matcher de distância euclidiana quadrática por dimensão, direção de score
  explícita e normalização treinada apenas na partição de treino.
- Proveniência de código, pesos, frontend e dependências incluída na assinatura
  do cache; alteração de qualquer recurso invalida apenas a branch neural.
- Configurações de smoke para execução individual e ablação MFCC + Chroma +
  MOVE, com dependências neurais opcionais e sem importá-las nos fluxos
  tradicionais.
- Validação independente do port crema contra Keras e do adaptador contra a
  chamada oficial MOVE. O frontend moderno permanece classificado como
  experimental e não como reprodução exata do frontend histórico.

### Reprodução e fusão complementar no Da-TACOS

- Download retomável e verificado dos metadados/features oficiais do Da-TACOS,
  benchmark MOVE sobre 15.000 embeddings e auditoria independente das métricas.
- Cache triangular de scores em blocos e executor de fusão para volumes que não
  cabem em uma `ScoreTable` materializada, preservando as mesmas estratégias e
  normalizadores registrados no núcleo.
- Avaliação agrupada por obra com folds externos, seleção interna, negativos
  amostrados apenas no treino e galerias completas no teste.
- Scripts de preparação, execução, retomada, auditoria e relatório para a
  avaliação complementar MFCC-HTK + Chroma-CENS + MOVE.
- 238 testes aprovados, incluindo equivalência escalar/vetorial, integridade
  dos caches, isolamento do teste externo e reconstrução de rankings.

## Não lançado — 2026-11-04

### CLI unificada

- Entry point `mirfusion` e `python -m mirfusion`, com experiment run,
  fusion run, ablation run e evaluate; argparse sem dependências adicionais.
- Ajuda, versão, diagnóstico de erros, opção global --debug e códigos de saída.
- Scripts anteriores delegam aos mesmos comandos; fusão salva YAML de replay
  e avaliação usa hash e leitura sobre o mesmo snapshot da tabela.
- Proveniência e localização do código adaptadas a checkout editável e wheel.
- 221 testes aprovados. Console e wheel instalados e verificados; smoke real
  de cinco condições com 32 artefatos em cache, preservando scores e métricas.


### Estudos de ablação genéricos

- Plano por YAML com subconjuntos de tamanho configurável, baselines únicos,
  estratégias registradas, parâmetros e seleção interna por condição.
- Fontes via Parquet com snapshot SHA-256 ou experimento-base executado uma
  única vez para a união das representações, preservando folds e galerias.
- Pesos relativos nomeados projetados e normalizados por subconjunto; regressão
  reajustada com apenas as features de cada combinação, sem seleção no teste.
- Persistência de plano prévio, scores, modelos por fold, rankings, relatórios
  globais e CSVs por query/fold; falhas preservam fontes e cache existentes.
- 216 testes aprovados. Smoke real de cinco condições nos dois modos de fonte,
  com 32 artefatos reutilizados; 672 scores fundidos, seis modelos e 80 rankings
  alvo auditados independentemente. Plano de 26 condições completas validado.


### Builder e runner gerais por YAML

- Configuração estrita com caminhos relativos ao YAML, defaults efetivos e
  rejeição de chaves duplicadas, campos desconhecidos e componentes inválidos.
- Composition root com datasets, extractors, configurações, matchers, fusões,
  avaliadores e repositórios registrados; runner sem condicionais por método.
- Execução sequencial de preprocessing, extração com cache, scores, fusão
  opcional, ranking e avaliação; reamostragem explícita com SciPy.
- Manifestos, splits por obra, exclusões, checksums, modelos por fold, scores
  brutos separados, métricas e snapshot de código persistidos sem sobrescrita.
- Cache identificado por faixa, áudio, configuração, preprocessing, versões e
  código; reutilizado ao trocar matching/fusão, com integridade e LRU limitado.
- 205 testes aprovados. Smoke real de 16 gravações/8 obras com 10 segundos,
  MFCC + Chroma e regressão logística; 32 artefatos reutilizados integralmente,
  448 scores e 48 rankings auditados com métricas idênticas nas repetições.


### Fusão aprendida e seleção interna agrupada

- `LogisticRegressionFusion` com regressão L2, scores nomeados, parâmetros
  validados, falha em ausência de convergência e persistência de coeficientes.
- Seleção opcional por YAML em folds internos agrupados por obra, com MAP por
  query, galerias completas, normalização reajustada no treino interno e
  reajuste final usando somente o treino externo.
- Persistência JSON e joblib por fold, incluindo protocolo interno, candidatos,
  métricas, normalizadores, parâmetros selecionados e versões das dependências.
- Testes de isolamento do teste externo, reprodução independente de seleção e
  probabilidades, validações e execução CLI com recarga de todos os scores.
- 189 testes aprovados; execução real de cinco folds com 86.240 scores fundidos
  e 480 rankings conferidos independentemente, preservando as galerias da média.


### Chroma temporal com OTI e alinhamento local

- Nova branch beat_chroma_cqt com blocos de 20 batidas, duas observações por
  batida e priors 60/120/180 BPM; preserva o CQT tradicional do librosa.
- Matcher independente com OTI global, cosseno, vizinhos mútuos e alinhamento
  local. Parâmetros fixados antes do protocolo completo, sem ajuste por labels.
- Checkpoints genéricos compartilhados entre runners; caches e resultados
  anteriores preservados. Smoke de oito gravações/16 pares em 4,7 s.
- Avaliação completa 80×80 em 234,5 s: 43/80 (53,75%), MAP/MRR 0,585187,
  contra 13/80 (16,25%) do baseline anterior. 6.400 scores e todas as métricas
  conferidos independentemente, com comparação de ranks por query.
- Suíte: 158 testes aprovados. Método é adaptação CQT das estratégias tonais
  publicadas, sem alegação de reprodução exata de HPCP/Ellis.



### MFCC por blocos, autossimilaridade e alinhamento local

- Nova representação mfcc_ssm e matcher local independente, baseados no artigo
  de Tralie/Bendich 2015, com B=14, d=100, κ=0,1 e três níveis de tempo.
- Cache NumPy com integridade, LRU limitado em memória e checkpoints de pares;
  script de execução com snapshot do código e configurações completas.
- 149 testes aprovados; resize otimizado, distâncias, recorrência local e
  integração de extração/cache/scores/ranking/avaliação verificados.
- Execução Covers80 completa: 34/80 (42,50%), MAP/MRR 0,511716; 6.400 scores
  e métricas conferidos independentemente. Artigo: 42/80 (52,50%).
- Escolhas de implementação e limites de reprodução documentados.



### Investigação do baseline MFCC

- Auditoria reproduzível com hashes dos áudios e features, proveniência dos
  scores, cálculo independente dos 6.400 cossenos e de todos os ranks relevantes.
- Reextração atual de três faixas idêntica ao cache; diferença contra librosa
  até 6,82e-13. Nenhum erro de extração ou ranking identificado nesses controles.
- Diagnósticos exploratórios: média+cosseno 1/80; sem C0 3/80; DTW sobre
  128 blocos sem C0 7/80; normalização por gravação + DTW 12/80; os mesmos
  blocos normalizados embaralhados 2/80. Não promovidos a benchmark oficial.
- Confirmado que o YAML ilustrativo não governa o script de geração de scores;
  escolha de matcher agora obrigatória para evitar média temporal implícita.
- Script diagnose_mfcc.py salva relatório, parâmetros, hashes e matrizes completas
  sem sobrescrever experimentos. Documentação em docs/validation/investigacao-mfcc.md.
- Suíte completa: 135 testes aprovados, incluindo integridade das features,
  ordem temporal, normalização, avaliação independente e seleção explícita do matcher.

## Não lançado — 2026-11-03

### Baselines de retrieval

- Modelo QueryRanking e RankingBuilder, separados de extração, matching e
  avaliação; direção do score respeitada e desempate por candidate_id.
- Contrato Evaluator e RetrievalEvaluator com AP/RR/Recall@1/5/10 por query,
  MAP/MRR/Recall por fold e médias globais por query, separadas por branch/split.
- Rejeição de rankings inválidos e comparações com queries/galerias distintas.
- Contrato EvaluationRepository e persistência de rankings.parquet e metrics.json
  em diretório exclusivo, preservando scores, labels, protocolo e proveniência.
- Script evaluate_scores.py consome Parquet existente sem reextrair áudio;
  teste como padrão, treino opcional separado, hash de origem e estado Git.
- Testes analíticos com múltiplos relevantes, empates, ambas as direções,
  agregação com folds desiguais, persistência, falhas de escrita e execução CLI.
- Suíte completa: 114 testes aprovados. Integração com o Parquet de recortes
  existente e baseline completo: 160 gravações, cinco folds, 172.480 scores,
  320 rankings de teste (160 por branch) e 9.920 posições persistidas.
- Baseline completo usa cosseno com média temporal, sem recorte. Relatório em
  results/baseline-cosine-full-2026-11-03/evaluation/metrics.json; a galeria
  de cada query tem 31 candidatos de seu fold, não 159 do dataset inteiro.
- Normalização, fusões e execução por YAML permanecem como próximas etapas.

### Protocolo externo Covers80 e auditoria da referência

- CrossListProtocol preserva papéis e ordem das listas oficiais, com uma versão
  por obra de cada lado. Suporte a list1_to_list2 e direção inversa separada.
- Geração e validação do produto cartesiano de scores; avaliação cross-list sem
  treino, com unidade administrativa 0 explicitamente distinguida de folds de CV.
- Persistência cross-list em Parquet v2, mantendo compatibilidade com CV v1.
- Auditoria de runtime, dependências, hashes do código e matriz original MATLAB;
  importador estrito de R/l1/l2 com orientação testada e rejeição de listas divergentes.
- Matriz histórica local contém caminhos anteriores à correção Little Wing/Lodi;
  importação recusada. Pacote se identifica como próximo de MIREX2006, não como
  implementação final de Ellis/Cotton 2007.
- MATLAB/Octave ausentes e mp3read.m não incluído no pacote; referência original
  não reexecutada. Harness preparado, ainda sem validação em runtime.
- Baseline Python completo no protocolo 80×80: 12.800 scores para MFCC+Chroma,
  80 queries por branch, rankings e métricas conferidos independentemente.
- Suíte completa: 127 testes aprovados, incluindo orientação assimétrica,
  corrupção de protocolo, compatibilidade CV, caso MATLAB escalar e recusa CLI.
- Evidências locais em results/labrosa-reference-audit-2026-11-03/audit-final.json
  e results/baseline-list1-to-list2-2026-11-03/evaluation/metrics.json.
- Procedimento em docs/validation/labrosa-reference.md. Reprodução algorítmica
  permanece pendente; os novos resultados usam média temporal e cosseno.

## Não lançado — 2026-10-26

### Tabela de scores e protocolo experimental

- Validação cruzada determinística por work_id; galerias completas separadas
  de treino/teste, pares dirigidos sem self-match e positivos por query.
- ScoreBranch e ScoreDatasetBuilder recebem artefatos prontos e matchers por
  contrato, sem processamento de áudio ou extração dentro do serviço.
- ScoreTable valida labels, completude, duplicatas, direção/configuração dos
  scores, IDs de obra e tamanho das galerias em todas as branches e folds.
- ScoreRepository e adaptador Parquet com PyArrow, schema versionado, protocolo
  embutido, metadados por score e gravação atômica sem sobrescrita.
- Script generate_scores.py para composição sequencial reprodutível no Covers80,
  registrando configuração, faixas, checksums, recortes, exclusões e Git.
- 14 testes novos, incluindo corrupção de arquivo e falha de escrita; suíte
  completa com 101 testes aprovados.
- Teste real: quatro obras completas em seleção, oito gravações com recortes
  explícitos de 10s, MFCC+Chroma/DTW, dois folds, 96 scores salvos e relidos.
- Tabela local: results/score-dataset-smoke-2026-10-26/scores.parquet.
- Limites: tabela em memória, sem cache persistente, treino, rankings ou métricas;
  recortes não constituem benchmark. Próxima etapa: baselines de retrieval.


### Matching e scores

- Contrato `Matcher` e modelo `SimilarityScore`, com score finito, IDs,
  direção explícita e metadados independentes de extração e fusão.
- Cosseno para vetores ou média temporal explicitamente configurada; rejeição
  de vetores nulos, validação de eixos e estabilidade para escalas extremas.
- DTW global euclidiano, eixos configuráveis, custo total ou dividido pelo
  comprimento do caminho e limite de células antes de alocar matrizes.
- Validação de nome/versão, dimensão, configuração e eixos dos artefatos;
  hashes por gravação preservados na proveniência dos scores.
- Registry simples para cosseno e DTW, sem alterações nos extractors.
- 21 testes adicionados, incluindo enumeração exaustiva de caminhos DTW pequenos;
  suíte completa com 87 testes aprovados.
- Integração local com trechos explícitos de 10 segundos de três faixas do
  Covers80: oito scores finitos, sem conclusões de desempenho. Relatório em
  results/matching-smoke-2026-10-26/report.json.
- Próxima etapa: tabela persistente de scores e protocolo por obra; depois
  rankings e avaliação individual de MFCC/Chroma.


### Chroma Constant-Q

- `ChromaConfig` validada e `ChromaExtractor` implementando o contrato existente.
- Extração com librosa 0.11.0: magnitude CQT full, 12 classes iniciando em C,
  sete oitavas, 36 bins por oitava e afinação fixa A440 por padrão.
- Preprocessing canônico por composição, taxa nativa preservada, normalização
  por frame configurável (max/L1/L2/nenhuma), threshold e proveniência completa.
- librosa promovido de dependência de testes para runtime; MFCC manual preservado.
- Nove testes adicionados: tons conhecidos, equivalência de oitava, silêncio,
  normalização, threshold, mono, proveniência, hashes e parâmetros inválidos.
- Suíte: 66 testes aprovados. Extração das duas gravações completas da primeira
  obra do Covers80 a 16 kHz, com shapes (12, 9898) e (12, 7525), valores finitos
  e relatório local em results/chroma-smoke-2026-10-26/report.json.
- Próxima etapa: contratos de matching/scores, cosseno e DTW. Runner, CLI,
  score dataset, fusões e avaliação continuam pendentes.

## Não lançado — 2026-10-06

### MFCC manual

- `MFCCConfig` validada e `MFCCExtractor` compatível com o protocolo do domínio.
- Cálculo explícito com NumPy: enquadramento, Hann/Hamming periódica, rFFT,
  potência, filtros triangulares Mel, log em dB e matriz DCT-II ortonormal.
- Convenções de librosa 0.11.0 documentadas; escala Slaney/HTK e normalização por
  área configuráveis, C0 preservado, sem preênfase ou liftering implícitos.
- Preprocessing canônico por composição; taxa nativa preservada. Hash considera
  parâmetros, preprocessing, taxa, versão NumPy e assinatura do PCM de entrada.
- Metadados com eixos, parâmetros efetivos, proveniência e referências.
- 16 testes novos, incluindo comparação independente contra librosa 0.11.0,
  DFT por soma direta, silêncio analítico, ganho, framing e validações.
- Suíte completa: 51 testes aprovados. Extração nas duas gravações completas
  da primeira obra do Covers80, com erro máximo absoluto de 6,82e-13 em relação
  à referência; relatório local com parâmetros, versões e checksums.
- librosa somente no extra de testes, sem novas dependências de runtime.
- Fundamentação com Davis/Mermelstein, Slaney, python_speech_features, SpeechPy
  e Tralie; distinção explícita entre o descritor e sistemas completos de covers.

### Validação completa do MFCC

- Script reprodutível para extrair e persistir MFCC de todo o Covers80 e validar
  cada gravação contra versões fixas de librosa, python_speech_features e SpeechPy.
- Comparação completa com librosa e controles por etapas com as demais referências,
  registrando diferenças de banco, log, escala e framing para evitar equivalências falsas.
- 160/160 faixas aprovadas em quatro controles, sem exclusões adicionais; mais de
  25 milhões de coeficientes na comparação completa, com erro máximo de 2,05e-12.
- Features NPZ, manifesto, configuração, resultados por faixa, agregados, hashes
  e snapshot do código preservados localmente, fora do versionamento.
- Investigação de sensibilidade do log em bandas quase silenciosas; controle
  com janelas idênticas sem relaxar as tolerâncias do dataset.
- Suíte completa com 57 testes aprovados e releitura validada dos 160 artefatos.

### Contrato de representações

- `RepresentationArtifact` com identidade da gravação, nome/versão da
  representação, valores, hash da configuração, checksum do áudio e metadados.
- Preservação de shape e dtype sem impor formato comum a vetores e sequências;
  validação de arrays reais, não vazios e finitos e de identidade/proveniência.
- Cópia dos valores protegida contra escritas acidentais e cópia independente
  dos metadados, incluindo estruturas aninhadas.
- `RepresentationExtractor` como Protocol com `name`, `version` e `extract`,
  independente de bibliotecas concretas e de matching/fusão.
- O hash da configuração deve incluir ambos os níveis de preprocessing; seu
  cálculo permanece responsabilidade do produtor, sem cache nesta etapa.
- Oito testes de formatos, validação, proteção dos valores, metadados e extração
  por implementação fake com áudio sintético.

### Próxima etapa

- Chroma com configuração própria; reamostragem específica quando necessária.

## Não lançado — 2026-10-05

### Estrutura inicial

- Pacote Python `mirfusion` com layout `src/`, exigindo Python 3.12+.
- Configuração de instalação em `pyproject.toml`; início sem dependências de
  runtime, seguido da inclusão de NumPy e SoundFile para leitura de áudio.
- README com instalação, execução de testes e objetivo científico do projeto.
- `.gitignore` para ambientes Python, arquivos gerados, áudios e resultados.
- Protótipo antigo de fingerprinting mantido fora da nova implementação.

### Domínio e datasets

- Modelo `Track` com identidade da gravação, caminho do áudio, `work_id` e
  metadados opcionais.
- Modelo `GroundTruth` com referências de versões por query, excluindo a própria
  gravação e retornando erro para IDs desconhecidos.
- Contrato `Dataset` para acesso às faixas, grupos de obras e ground truth.
- `ManifestDataset` para leitura de JSON com caminhos relativos e validação de
  registros, arquivos ausentes, IDs/arquivos duplicados e caminhos fora da raiz.
- Agrupamento por obra e geração de referências; grupos de uma faixa são aceitos
  pelo loader e têm referências vazias.
- `Covers80Dataset` para leitura de `list1` e `list2` (`.list` ou `.txt`), com
  validação de 80 pares, correspondência por pasta de obra e unicidade.
- Manifesto persistido com fonte, SHA-256 dos áudios e listas, IDs derivados dos
  caminhos relativos e registro dos MP3 excluídos das listas oficiais.
- Verificação de checksums ao carregar manifestos que contenham esse campo.
- Dataset local organizado em `data/covers80/`, fora do versionamento.

### Verificação

- 27 testes automatizados com `unittest`, usando arquivos temporários e sem
  depender do download de Covers80.
- Carregamento e releitura do manifesto dos dados locais: 160 gravações em 80
  obras, com quatro MP3 adicionais excluídos.
- Testes de persistência e detecção de alteração de áudio por checksum.

### Leitura de áudio

- `AudioArtifact` com PCM float32 no formato `(frames, channels)`, taxa original,
  duração calculada, caminho de origem e checksum SHA-256.
- Validação de sinal não vazio e finito e de taxa de amostragem positiva.
- Cópia dos samples protegida contra escritas acidentais.
- `AudioLoader` baseado em SoundFile, preservando canais e taxa de amostragem.
- Hash e decodificação realizados sobre o mesmo arquivo aberto.
- Testes com WAV mono e estéreo, arquivo ausente, arquivo inválido e sinais
  inválidos, sem necessidade do dataset real nos testes automatizados.
- Instalação do pacote no ambiente `.venv` e leitura de um par real do Covers80:
  ambas as gravações decodificadas em PCM float32 mono a 16 kHz.

### Ainda pendente

- Reamostragem e representações.
- Splits por obra e protocolo de queries/candidatos.
- Matchers, scores, fusão, rankings e métricas.
- CLI, execução de experimentos e cache de representações.

### Preprocessing canônico

- `CanonicalPreprocessingConfig` com flags booleanas validadas para conversão
  mono e normalização opcional por pico.
- `CanonicalPreprocessor`: média dos canais antes da normalização, preservando
  taxa, frames, proveniência e o sinal de entrada.
- Tratamento de silêncio sem divisão por zero; saída PCM float32 em duas dimensões.
- Testes de estéreo, mono, silêncio, cancelamento de fase, ordem das operações,
  normalização conjunta dos canais e configuração inválida.
