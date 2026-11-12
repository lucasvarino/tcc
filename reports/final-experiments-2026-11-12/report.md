# Relatório consolidado dos experimentos finais

## Protocolo principal

O Covers80 foi avaliado com cinco folds externos agrupados por obra. MFCC-SSM, Chroma temporal e MOVE usaram exatamente as mesmas queries e galerias. Normalizadores e modelos de fusão foram ajustados apenas no treino externo; a regressão logística selecionou C em validação interna agrupada.

A comparação principal foi definida como regressão logística nas três representações versus MOVE isolado. Média e média ponderada são comparações secundárias. Os intervalos de 95% usam bootstrap pareado por obra e os p-valores de Wilcoxon das três comparações foram corrigidos por Holm.

## Resultado principal

MOVE isolado: MAP 0.914992, Recall@1 0.887500. 
Melhor condição observada: MFCC-SSM + MOVE / weighted_mean, MAP 0.932686. 
Regressão nas três representações versus MOVE: delta MAP +0.005660 (IC95% [-0.005729, +0.018045]), p de Wilcoxon corrigido por Holm 0.297952.

## Evidência complementar

O benchmark externo Da-TACOS com features crema oficiais reproduziu o MAP publicado do MOVE. O estudo complementar de fusão usa outro protocolo e resumos temporais das representações tradicionais; seus valores não são diretamente comparáveis aos do Covers80 nem ao benchmark global de 15.000 candidatos.

## Tabelas

Cada CSV deste diretório possui uma versão `.tex` homônima. Os arquivos LaTeX usam `booktabs` e `longtable` e podem ser incluídos diretamente com `\input{caminho/arquivo.tex}`.

## Auditoria

`audit.json` registra a auditoria independente: as 2.400 linhas por query e 75 linhas por fold foram recalculadas sem divergência; folds externos e internos não misturam obras; os 60 modelos JSON, 20 modelos joblib, normalizadores, ordem das features e SHA-256 dos 258.720 scores de origem foram verificados.

## Limitações

Covers80 é pequeno e foi usado durante o desenvolvimento das representações tradicionais. O frontend de áudio do MOVE é moderno e o áudio de origem é MP3 mono a 16 kHz; a execução não demonstra equivalência ao frontend histórico nem exclui sobreposição com o pré-treinamento do encoder.
