# Metodologia de Reprodução e Descrição dos Experimentos

## 1. Visão geral

Este documento descreve os procedimentos adotados para a reprodução computacional de parte das análises apresentadas no artigo *Comparative analysis of PMV Models accuracy implemented in the ISO 7730:2005 and ASHRAE 55:2023*, de Federico Tartarini e Stefano Schiavon (2025).

O objetivo foi compreender a estrutura do código disponibilizado pelos autores, verificar o processamento dos dados, executar os experimentos selecionados e analisar o comportamento dos modelos PMV e PMVCE em diferentes condições.

A reprodução foi realizada utilizando o repositório original dos autores, com adaptações pontuais relacionadas ao processamento de subconjuntos de dados e à geração de figuras. As equações dos modelos não foram modificadas.

## 2. Ambiente computacional

Os experimentos foram executados no seguinte ambiente:

| Componente | Configuração |
|---|---|
| Sistema operacional | Linux Mint 22 |
| Linguagem | Python 3.10.22 |
| Ambiente virtual | `.venv-paper310` |
| Biblioteca principal | pythermalcomfort 2.8.1 |
| Repositório | paper-pmv-comparison |
| Script principal | `main.py` |
| Base de dados | `Data/db_analysis.pkl.gz` |

Foi utilizado um ambiente virtual para isolar as dependências do projeto e reduzir conflitos entre versões de bibliotecas.

A versão da biblioteca `pythermalcomfort` utilizada na execução deve ser considerada na interpretação dos resultados, pois diferenças entre versões podem influenciar o comportamento de funções e rotinas auxiliares.

## 3. Base de dados

A base utilizada na reprodução foi disponibilizada no repositório dos autores, no arquivo `Data/db_analysis.pkl.gz`.

Após a leitura, foram identificadas as seguintes dimensões:

- 49.245 registros;
- 85 colunas.

Entre as variáveis relevantes para as análises estão:

| Variável | Descrição |
|---|---|
| `ta` | Temperatura do ar |
| `tr` | Temperatura radiante média |
| `rh` | Umidade relativa |
| `vel_r` | Velocidade relativa do ar |
| `met` | Taxa metabólica |
| `clo_d` | Isolamento térmico da vestimenta |
| `thermal_sensation` | Sensação térmica informada pelos ocupantes |
| `PMV` | Resultado do modelo PMV |
| `PMVCE` | Resultado do modelo PMV com efeito de resfriamento do ar |

A variável `thermal_sensation` representa a avaliação subjetiva dos ocupantes e é utilizada como referência para comparar as estimativas dos modelos.

Antes da execução dos experimentos, foi realizada uma inspeção da estrutura da base, incluindo dimensões, colunas e disponibilidade das variáveis necessárias.

## 4. Verificação do processamento dos dados

Uma etapa importante foi verificar se o processamento da base produzia resultados consistentes.

Foram comparadas as dimensões, as colunas e as principais variáveis calculadas antes e depois do reprocessamento.

A verificação identificou:

- manutenção das 49.245 linhas e 85 colunas;
- preservação da estrutura de colunas;
- pequenas diferenças residuais de ponto flutuante em algumas variáveis de entrada;
- resultados idênticos para PMV, PMVCE, PPD, PPDCE e `i_cl_r` nos 49.245 registros analisados.

Essa verificação indica consistência dos resultados calculados para as variáveis mencionadas, dentro do procedimento executado.

## 5. Organização dos experimentos

Foram organizados cinco experimentos, com diferentes critérios de seleção da base de dados.

### Experimento 1 — Base completa

**Objetivo:** avaliar os modelos utilizando todos os registros disponíveis.

Critério:

- utilização dos 49.245 registros da base.

Esse experimento funciona como referência para as comparações com os demais subconjuntos.

### Experimento 2 — Velocidade do ar igual ou superior a 0,2 m/s

**Objetivo:** investigar o comportamento dos modelos em condições com maior movimentação do ar.

Critério:

- `vel_r >= 0.2 m/s`.

Quantidade de registros:

- 15.324.

Esse recorte permite observar o desempenho dos modelos em situações nas quais a velocidade do ar atinge ou ultrapassa o limite definido para o experimento.

### Experimento 3 — Velocidade do ar e três alturas

**Objetivo:** restringir a análise a registros que atendem ao critério de velocidade do ar e correspondem às três alturas consideradas no estudo.

Critérios:

- `vel_r >= 0.2 m/s`;
- seleção das três alturas utilizadas na análise.

Quantidade de registros:

- 3.059.

Esse experimento permite investigar o comportamento das estimativas em um subconjunto mais específico da base.

### Experimento 4 — Restrição de PMV e sensação térmica

**Objetivo:** analisar registros dentro de uma faixa limitada de valores de PMV e sensação térmica.

Critérios:

- `|PMV| <= 1.5`;
- `|TSV| <= 1.5`.

Quantidade de registros:

- 35.741.

A aplicação dos filtros reduz a influência de observações fora dos intervalos estabelecidos. Entretanto, também altera a composição da amostra, o que deve ser considerado na interpretação das métricas.

### Experimento 5 — Restrição de PMV

**Objetivo:** avaliar os resultados em uma faixa mais próxima da neutralidade térmica segundo o PMV.

Critério:

- `|PMV| <= 0.5`.

Quantidade de registros:

- 25.206.

Esse recorte permite observar o comportamento dos modelos em condições nas quais o PMV calculado está próximo de zero.

## 6. Resumo dos experimentos

| Experimento | Critério principal | Registros |
|---|---|---:|
| E1 | Base completa | 49.245 |
| E2 | `vel_r >= 0.2 m/s` | 15.324 |
| E3 | `vel_r >= 0.2 m/s` e três alturas | 3.059 |
| E4 | `|PMV| <= 1.5` e `|TSV| <= 1.5` | 35.741 |
| E5 | `|PMV| <= 0.5` | 25.206 |

Os experimentos não representam amostras independentes entre si. Alguns são subconjuntos de outros, pois utilizam filtros aplicados sobre a mesma base original.

## 7. Métricas de avaliação

A reprodução utiliza métricas de classificação para comparar as categorias previstas pelos modelos com as categorias de sensação térmica informadas pelos ocupantes.

### 7.1 Acurácia

A acurácia representa a proporção de previsões classificadas corretamente em relação ao total de observações avaliadas.

É calculada pela relação entre o número de classificações corretas e o número total de classificações.

Uma acurácia maior indica maior proporção de correspondências entre as categorias previstas e as observadas.

### 7.2 F1-score

O F1-score combina precisão (*precision*) e revocação (*recall*) em uma única medida.

Foram consideradas três formas de agregação:

- **F1 micro:** calcula as métricas considerando conjuntamente as contribuições de todas as classes.
- **F1 macro:** calcula o F1 de cada classe e depois realiza a média simples, atribuindo o mesmo peso a todas elas.
- **F1 weighted:** calcula o F1 de cada classe e realiza uma média ponderada pela quantidade de registros de cada classe.

A comparação entre essas métricas é importante porque a distribuição das categorias de sensação térmica pode ser desigual.

Em problemas de classificação multiclasse com uma única classe verdadeira por observação, o F1 micro geralmente coincide com a acurácia. Essa relação deve ser interpretada considerando a implementação efetivamente utilizada no código.

### 7.3 Interpretação conjunta

As métricas devem ser analisadas em conjunto. Um modelo pode apresentar maior F1 micro e, ao mesmo tempo, menor F1 macro.

Isso ocorre porque as métricas respondem a aspectos diferentes da distribuição de acertos entre as classes.

Portanto, não é adequado determinar a superioridade de um modelo considerando apenas uma métrica.

## 8. Resultados de acurácia dos experimentos principais

Os resultados obtidos na reprodução para os três primeiros experimentos foram:

| Experimento | PMV | PMVCE |
|---|---:|---:|
| E1 — Base completa | 32,01% | 34,10% |
| E2 — Velocidade ≥ 0,2 m/s | 31,97% | 34,76% |
| E3 — Três alturas | 30,08% | 31,28% |

Nos três cenários, o PMVCE apresentou acurácia superior à do PMV.

Entretanto, os valores de acurácia permanecem relativamente baixos. Assim, a diferença observada não deve ser interpretada como evidência de que o PMVCE representa adequadamente a sensação térmica em todas as condições.

## 9. Resultados de F1-score

Os resultados de F1-score obtidos na reprodução foram:

| Experimento | Modelo | F1 micro | F1 macro | F1 weighted |
|---|---|---:|---:|---:|
| E1 — Base completa | PMV | 0,3201 | 0,1594 | 0,2901 |
| E1 — Base completa | PMVCE | 0,3410 | 0,1542 | 0,2961 |
| E2 — Velocidade ≥ 0,2 m/s | PMV | 0,3197 | 0,1733 | 0,3010 |
| E2 — Velocidade ≥ 0,2 m/s | PMVCE | 0,3476 | 0,1665 | 0,3075 |
| E3 — Três alturas | PMV | 0,3008 | 0,1721 | 0,2744 |
| E3 — Três alturas | PMVCE | 0,3128 | 0,1581 | 0,2683 |
| E4 — Filtros de PMV e TSV | PMV | 0,4303 | 0,2261 | 0,4231 |
| E4 — Filtros de PMV e TSV | PMVCE | 0,4526 | 0,2223 | 0,4324 |

Nos quatro cenários apresentados:

- o PMVCE apresentou F1 micro superior;
- o PMV apresentou F1 macro superior;
- o F1 weighted apresentou resultados diferentes conforme o experimento.

Essa diferença reforça a importância de observar o desempenho por classe e não apenas a proporção geral de acertos.

**Observação:** os valores apresentados correspondem aos resultados obtidos na reprodução computacional documentada neste projeto. Eles não devem ser automaticamente atribuídos aos resultados publicados pelos autores sem uma conferência direta com as tabelas do artigo.

## 10. Ajustes realizados no código

Durante a execução, foram identificados dois problemas relacionados à geração de resultados e figuras.

### 10.1 Uso incorreto do conjunto de dados em uma função de visualização

Na função `plot_stacked_bar_predictions_ts`, o código utilizava o DataFrame global `df` em vez do parâmetro `data_`.

Isso fazia com que determinadas visualizações não respeitassem corretamente os subconjuntos de dados enviados à função.

O ajuste consistiu em utilizar o parâmetro `data_` no processamento da função, garantindo que os filtros aplicados aos experimentos fossem considerados.

### 10.2 Ordem de salvamento das figuras

Na função `plot_bias_distribution_by_variable_binned`, a chamada `plt.show()` ocorria antes de `plt.savefig()`.

Essa ordem poderia resultar em figuras salvas incorretamente ou sem o conteúdo esperado, dependendo do comportamento do ambiente gráfico.

O ajuste consistiu em salvar a figura antes de exibi-la, incluindo também `bbox_inches="tight"` para melhorar o enquadramento.

### 10.3 Preservação dos modelos

Os ajustes foram restritos ao processamento dos subconjuntos e à geração das visualizações.

Não foram alteradas as equações dos modelos PMV e PMVCE.

Essa distinção é importante para separar correções de implementação e visualização de mudanças metodológicas no cálculo dos modelos.

## 11. Visualizações produzidas

As análises foram acompanhadas por figuras geradas a partir do código do projeto.

Entre as visualizações estão:

- distribuições das variáveis de entrada;
- distribuições das diferenças entre os modelos;
- comparação das estimativas com a sensação térmica dos ocupantes;
- análises considerando três alturas;
- distribuição da velocidade do ar;
- regiões de conforto térmico;
- distribuições de viés (*bias*);
- comparação da acurácia dos modelos;
- análises de preferência e aceitabilidade térmica.

As figuras geradas foram mantidas na estrutura original do projeto, principalmente em `Manuscript/src/figures/`, evitando duplicação desnecessária dos arquivos.

## 12. Limitações metodológicas

A reprodução apresenta limitações que precisam ser consideradas:

1. **Versão das bibliotecas:** a versão utilizada de `pythermalcomfort` pode diferir daquela utilizada originalmente pelos autores.
2. **Distribuição das classes:** a quantidade de observações em cada categoria pode influenciar os resultados das métricas.
3. **Filtros experimentais:** cada filtro modifica a composição da amostra e pode alterar o desempenho observado.
4. **Escopo da reprodução:** foram reproduzidas e verificadas as análises documentadas neste projeto, não sendo correto afirmar que todos os resultados do artigo foram integralmente reproduzidos.
5. **Alterações no código:** os ajustes realizados corrigem aspectos
