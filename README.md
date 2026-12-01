# Comparação entre os modelos PMV e PMV com efeito de resfriamento (PMVCE)

Este repositório reúne o código, os dados, as análises e os resultados utilizados no estudo comparativo dos modelos de conforto térmico PMV, conforme a ISO 7730:2005, e PMV com *Cooling Effect* (PMVCE), conforme a ASHRAE 55:2023.

O trabalho tem como objetivo avaliar a capacidade desses modelos de estimar a sensação térmica dos ocupantes em ambientes reais, utilizando dados da **ASHRAE Global Thermal Comfort Database II**.

Este repositório também contém a documentação complementar desenvolvida durante o seminário acadêmico, incluindo a metodologia de reprodução, a análise dos resultados, uma proposta de aplicação no Grupo 1 e as limitações identificadas.

## Referência do artigo

TARTARINI, Federico; SCHIAVON, Stefano. *Comparative analysis of PMV Models accuracy implemented in the ISO 7730:2005 and ASHRAE 55:2023*. Building and Environment, v. 275, 2025, artigo 112766.

DOI: https://doi.org/10.1016/j.buildenv.2025.112766

**Repositório original dos autores:**

https://github.com/FedericoTartarini/paper-pmv-comparison

Este trabalho parte do código disponibilizado pelos autores. As alterações locais realizadas para execução, análise e geração de resultados devem ser consideradas em conjunto com a implementação original.

## Estrutura do projeto

```text
├── Data/
│   ├── db_measurements_v2.1.0.csv.gz
│   ├── db_analysis.pkl.gz
│   └── db_metadata.csv
├── Manuscript/
│   └── src/
│       ├── figures/
│       ├── tables/
│       └── sections/
├── docs/
│   ├── 01_relatorio_seminario.md
│   ├── 02_metodologia_e_experimentos.md
│   ├── 03_analise_comparativa.md
│   ├── 04_proposta_grupo1.md
│   └── 05_limitacoes_e_trabalhos_futuros.md
├── main.py
├── Pipfile
├── Pipfile.lock
├── README.md
└── REGISTRO_REPRODUCAO.md
```

### Principais arquivos

- `db_measurements_v2.1.0.csv.gz`: base original de medições da ASHRAE Global Thermal Comfort Database II.
- `db_analysis.pkl.gz`: conjunto de dados processado utilizado nas análises.
- `db_metadata.csv`: metadados associados à base de dados.
- `main.py`: implementação dos modelos, processamento dos dados, análises e geração de gráficos.
- `Pipfile` e `Pipfile.lock`: definição das dependências e versões registradas do ambiente Python.
- `REGISTRO_REPRODUCAO.md`: registro técnico das etapas, verificações e alterações realizadas durante a reprodução.
- `docs/`: documentação complementar do seminário.

## Ambiente de execução

O ambiente utilizado na reprodução local foi configurado com:

- Sistema operacional: Linux Mint 22;
- Python: 3.10.22;
- Ambiente virtual: `.venv-paper310`;
- Biblioteca `pythermalcomfort`: versão 2.8.1.

As dependências do projeto estão descritas no `Pipfile`, enquanto as versões resolvidas estão registradas no `Pipfile.lock`.

Para instalar as dependências com Pipenv:

```bash
pip install pipenv
pipenv install --ignore-pipfile
pipenv shell
```

Caso utilize um ambiente virtual Python convencional, instale as dependências conforme os arquivos de configuração do projeto.

**Observação sobre as dependências:** o artigo menciona `pythermalcomfort` 2.8.1 na metodologia, enquanto o arquivo `Pipfile.lock` registra uma versão diferente. Essa diferença deve ser considerada ao tentar reproduzir exatamente os resultados publicados.

## Execução das análises

O comando:

```bash
python main.py
```

não executa a sequência completa de análises. O bloco principal do arquivo apenas fecha as figuras abertas.

As análises podem ser executadas individualmente por meio das funções definidas em `main.py`.

Por exemplo, para carregar os dados processados e calcular as métricas F1:

```bash
python -c "import main; main.df = main.importing_filtering_processing(load_preprocessed=True); main.table_f1_scores()"
```

A função `importing_filtering_processing()` permite carregar os dados já processados ou realizar novamente o processamento da base original.

**Atenção:** o processamento pode atualizar arquivos locais, incluindo o conjunto de dados processado e arquivos auxiliares do manuscrito. Recomenda-se manter cópias de segurança antes de executá-lo.

## Análises e experimentos realizados

A reprodução local considerou cinco cenários experimentais:

| Experimento | Critério | Registros |
|---|---|---:|
| E1 | Base completa | 49.245 |
| E2 | Velocidade do ar ≥ 0,2 m/s | 15.324 |
| E3 | Velocidade do ar ≥ 0,2 m/s e medições em três alturas | 3.059 |
| E4 | \|PMV\| ≤ 1,5 e \|TSV\| ≤ 1,5 | 35.741 |
| E5 | \|PMV\| ≤ 0,5 | 25.206 |

Entre as análises implementadas estão:

- Distribuição das variáveis de entrada;
- Distribuição da sensação e preferência térmica;
- Acurácia das previsões;
- Métricas F1 micro, macro e weighted;
- Comparação entre as previsões dos modelos e a sensação térmica observada;
- Distribuição das discrepâncias entre os modelos e as respostas dos ocupantes;
- Análise das discrepâncias em função das variáveis ambientais e pessoais.

## Resultados e interpretação

Na reprodução local, os resultados de acurácia dos modelos nos três primeiros cenários foram:

| Cenário | PMV | PMVCE |
|---|---:|---:|
| E1 – Base completa | 32,01% | 34,10% |
| E2 – Velocidade ≥ 0,2 m/s | 31,97% | 34,76% |
| E3 – Três alturas | 30,08% | 31,28% |

Na análise das métricas F1:

- O PMVCE apresentou F1 micro superior ao PMV nos quatro cenários comparados.
- O PMV apresentou F1 macro superior nos quatro cenários comparados.
- O F1 weighted apresentou resultados dependentes do cenário analisado.

Esses resultados demonstram a importância de considerar diferentes métricas e a distribuição das classes ao avaliar a capacidade preditiva dos modelos.

Os resultados da reprodução devem ser interpretados considerando as condições do ambiente computacional, as versões das dependências e os critérios de filtragem utilizados.

## Alterações realizadas na reprodução

Durante a execução e a análise do código, foram identificados e corrigidos dois pontos em `main.py`:

1. Na função `plot_stacked_bar_predictions_ts`, foi corrigido o uso do conjunto de dados global `df`, substituindo-o pelo parâmetro `data_` recebido pela função. Isso permite que as análises utilizem corretamente os subconjuntos filtrados.
2. Na função `plot_bias_distribution_by_variable_binned`, a chamada de `plt.savefig()` foi posicionada antes de `plt.show()`, incluindo `bbox_inches="tight"`, para preservar corretamente os gráficos gerados.

As alterações tiveram como objetivo corrigir o comportamento da execução e da geração de figuras, sem modificar intencionalmente as equações dos modelos.

## Figuras e tabelas

Os gráficos gerados pelas funções de análise são armazenados em:

```text
Manuscript/src/figures/
```

As tabelas utilizadas no manuscrito podem ser encontradas em:

```text
Manuscript/src/tables/
```

Os arquivos gerados localmente podem ser diferentes dos arquivos originalmente disponibilizados pelos autores, devido às análises e correções realizadas durante a reprodução.

## Documentação do seminário

Os documentos complementares estão disponíveis em `docs/`:

1. [Relatório do seminário](docs/01_relatorio_seminario.md)
2. [Metodologia e experimentos](docs/02_metodologia_e_experimentos.md)
3. [Análise comparativa](docs/03_analise_comparativa.md)
4. [Proposta de aplicação no Grupo 1](docs/04_proposta_grupo1.md)
5. [Limitações e trabalhos futuros](docs/05_limitacoes_e_trabalhos_futuros.md)

O registro técnico da reprodução está disponível em [REGISTRO_REPRODUCAO.md](REGISTRO_REPRODUCAO.md).

## Créditos

Código e estrutura original desenvolvidos por Federico Tartarini e Stefano Schiavon, disponibilizados no repositório original do artigo.

Os dados utilizados pertencem à ASHRAE Global Thermal Comfort Database II e devem ser utilizados respeitando as condições de acesso e citação estabelecidas por seus responsáveis.
