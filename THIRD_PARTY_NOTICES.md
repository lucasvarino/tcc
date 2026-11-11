# Avisos de componentes de terceiros

O MIRFusion não versiona código, pesos ou datasets externos. Os scripts de
download obtêm recursos diretamente das fontes indicadas, em revisões fixas, e
verificam seus hashes. O uso e a redistribuição desses recursos permanecem
sujeitos às respectivas licenças.

## MOVE

- Projeto: Music Embedding for Cover Song Identification (MOVE)
- Fonte: <https://github.com/furkanyesiler/move>
- Revisão usada: `f86d27160407d6f47c3db2bbc77e518de8564054`
- Licença upstream: GNU Affero General Public License v3.0
- Recursos obtidos: definição `MOVEModel` e checkpoint MOVE-16000

O arquivo `move_model.py` é carregado da cópia baixada explicitamente pelo
usuário; ele não é copiado para o pacote `mirfusion`. Consulte a licença da
revisão acima antes de usar, modificar ou redistribuir esse recurso.

## crema

- Projeto: convolutional and recurrent estimators for music analysis (crema)
- Fonte: <https://github.com/bmcfee/crema>
- Revisão usada: `78eb33beabdb62836d3744cc0bb6eb21b165eee6`
- Licença upstream: BSD 2-Clause
- Recurso obtido: pesos `crema-0.1.0.h5`

O MIRFusion contém uma implementação própria e restrita da inferência necessária
ao head `chord_pitch`, documentada e validada contra os pesos oficiais. Os pesos
não são distribuídos pelo repositório.

## Da-TACOS

- Projeto: Da-TACOS benchmark subset
- Registro oficial usado pelos scripts: <https://zenodo.org/records/4717628>
- Versão do registro: 1.1.0
- Licença dos metadados e features: CC BY-NC-SA 4.0
- Conteúdo usado: metadados e features pré-extraídas crema-PCP, MFCC-HTK e
  Chroma-CENS

O dataset não é incluído no repositório. Os scripts verificam os checksums
publicados e preservam a proveniência dos arquivos efetivamente utilizados.

## Dependências Python

As bibliotecas instaladas por `pyproject.toml` mantêm suas próprias licenças. A
presença de uma dependência opcional no ambiente não altera sua licença nem
autoriza redistribuição de modelos ou datasets associados.
