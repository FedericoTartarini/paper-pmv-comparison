# Relatório Técnico — Análise Comparativa dos Modelos PMV e PMVCE

**Seminário:** Comparação entre modelos de previsão da sensação térmica
**Curso:** Engenharia de Computação — Universidade Federal do Ceará, Campus Quixadá
**Autora:** Nathalia de Oliveira Lima
**Ano:** 2026

---

## 1. Introdução

O conforto térmico está relacionado à satisfação dos indivíduos com as condições térmicas de um ambiente. Sua avaliação considera fatores ambientais, como temperatura do ar, temperatura radiante média, umidade relativa e velocidade do ar, além de características pessoais, como metabolismo e isolamento térmico das roupas.

Entre os modelos utilizados para estimar a sensação térmica dos ocupantes, destaca-se o PMV (*Predicted Mean Vote*), associado à norma ISO 7730:2005. Entretanto, o movimento do ar pode produzir um efeito de resfriamento capaz de influenciar a percepção térmica, especialmente em determinadas condições ambientais.

Nesse contexto, o artigo de Tartarini e Schiavon (2025) apresenta uma análise comparativa entre modelos de previsão da sensação térmica, considerando o PMV e a abordagem PMV com efeito de resfriamento do ar, denominada PMVCE.

Este trabalho apresenta o estudo do artigo e a reprodução computacional de parte de seus experimentos, utilizando o código disponibilizado pelos autores. Também são discutidos os resultados obtidos e uma proposta de aplicação dos modelos no projeto de conforto térmico desenvolvido pelo Grupo 1 da Universidade Federal do Ceará, Campus Quixadá.

## 2. Objetivos

### 2.1 Objetivo geral

Compreender e reproduzir computacionalmente parte da análise comparativa entre os modelos PMV e PMVCE, investigando seu comportamento em diferentes condições de seleção dos dados.

### 2.2 Objetivos específicos

- Estudar os fundamentos dos modelos PMV e PMVCE.
- Compreender a metodologia apresentada no artigo de referência.
- Executar e analisar o código disponibilizado pelos autores.
- Investigar diferentes subconjuntos da base de dados.
- Comparar o desempenho dos modelos por meio de métricas de classificação.
- Identificar limitações e particularidades do processo de reprodução.
- Propor uma possível aplicação dos modelos no projeto de conforto térmico do Grupo 1.

## 3. Fundamentação teórica

### 3.1 Modelo PMV

O PMV (*Predicted Mean Vote*) é um modelo que estima a sensação térmica média de um grupo de pessoas expostas a determinadas condições ambientais e pessoais.

A estimativa é expressa em uma escala de sete pontos, que representa sensações desde muito frio até muito quente:

| Valor | Sensação térmica |
|---:|---|
| -3 | Muito frio |
| -2 | Frio |
| -1 | Levemente frio |
| 0 | Neutro |
| +1 | Levemente quente |
| +2 | Quente |
| +3 | Muito quente |

O modelo considera variáveis ambientais e pessoais, permitindo estimar a resposta térmica média dos ocupantes.

### 3.2 Modelo PMVCE

O PMVCE considera o efeito de resfriamento (*Cooling Effect*) provocado pelo movimento do ar. Essa abordagem busca representar a influência da velocidade do ar na sensação térmica estimada.

A comparação entre PMV e PMVCE permite investigar se a consideração desse efeito contribui para uma melhor concordância entre as previsões dos modelos e as respostas relatadas pelos ocupantes.

É importante destacar que PMVCE não deve ser confundido com ePMV. São abordagens distintas e não devem ser utilizadas como denominações equivalentes.

## 4. Base de dados

O estudo utiliza informações da ASHRAE Global Thermal Comfort Database II, uma base de dados que reúne registros de condições ambientais e respostas de ocupantes sobre conforto térmico.

Na reprodução analisada, foi utilizado o arquivo processado `Data/db_analysis.pkl.gz`, contendo:

- **49.245 registros;**
- **85 colunas.**

Entre as variáveis consideradas estão:

| Variável | Descrição |
|---|---|
| `ta` | Temperatura do ar |
| `tr` | Temperatura radiante média |
| `rh` | Umidade relativa |
| `vel_r` | Velocidade relativa do ar |
| `met` | Taxa metabólica |
| `clo_d` | Isolamento térmico da roupa |
| `thermal_sensation` | Sensação térmica relatada |
| `PMV` | Previsão do modelo PMV |
| `PMVCE` | Previsão do modelo PMVCE |

A comparação entre o processamento anterior e o reprocessamento realizado indicou a manutenção da quantidade de registros e colunas, além de valores idênticos para PMV, PMVCE, PPD, PPDCE e isolamento de roupa calculado (`i_cl_r`) nos 49.245 registros.

## 5. Metodologia de reprodução

A reprodução foi conduzida utilizando o código-fonte disponibilizado pelos autores no repositório:

https://github.com/FedericoTartarini/paper-pmv-comparison

Foi utilizado um fork pessoal para executar, analisar e documentar as modificações necessárias.

### 5.1 Ambiente computacional

O ambiente utilizado foi composto por:

- Sistema operacional: Linux Mint 22.
- Python: 3.10.22.
- Ambiente virtual: `.venv-paper310`.
- Repositório: `paper-pmv-comparison`.
- Biblioteca `pythermalcomfort`: versão 2.8.1 na reprodução registrada.

Foi identificada uma diferença entre a versão da biblioteca mencionada na metodologia do artigo e a versão registrada no arquivo de dependências do repositório original. Essa diferença foi considerada na interpretação dos resultados.

### 5.2 Procedimento

O procedimento de reprodução foi organizado nas seguintes etapas:

1. Configuração do ambiente de desenvolvimento.
2. Inspeção do código-fonte e das dependências.
3. Verificação da base de dados processada.
4. Execução dos cálculos dos modelos.
5. Aplicação dos filtros definidos para os experimentos.
6. Cálculo das métricas de desempenho.
7. Geração e análise das figuras.
8. Comparação dos resultados e registro das alterações realizadas.

### 5.3 Ajustes no código

Durante a execução, foram identificados dois problemas relacionados à geração das análises gráficas.

**Uso incorreto do conjunto de dados na função de gráfico**

Na função `plot_stacked_bar_predictions_ts`, o filtro de velocidade do ar utilizava a variável global `df`, embora a função recebesse os dados pelo parâmetro `data_`.

O código foi ajustado para utilizar o conjunto de dados recebido pela função, permitindo a análise correta de subconjuntos específicos.

**Ordem de salvamento do gráfico de distribuição de viés**

Na função `plot_bias_distribution_by_variable_binned`, a chamada `plt.show()` ocorria antes de `plt.savefig()`.

A ordem foi corrigida para salvar a figura antes de sua exibição. Também foi incluído o parâmetro `bbox_inches="tight"` para melhorar o enquadramento da figura salva.

As modificações foram pontuais e não tiveram como objetivo alterar as equações dos modelos PMV e PMVCE.

## 6. Experimentos realizados

Foram considerados cinco experimentos, com diferentes critérios de seleção dos registros.

| Experimento | Critério | Registros |
|---|---|---:|
| E1 | Base completa | 49.245 |
| E2 | Velocidade relativa do ar ≥ 0,2 m/s | 15.324 |
| E3 | Velocidade relativa ≥ 0,2 m/s e dados disponíveis nas três alturas | 3.059 |
| E4 | \|PMV\| ≤ 1,5 e \|TSV\| ≤ 1,5 | 35.741 |
| E5 | \|PMV\| ≤ 0,5 | 25.206 |

A sigla TSV representa o voto de sensação térmica (*Thermal Sensation Vote*) informado pelos participantes.

Os diferentes recortes permitem investigar como as condições de seleção dos dados influenciam as métricas calculadas para cada modelo.

## 7. Resultados de acurácia

A acurácia representa a proporção de classificações corretas em relação ao total de registros analisados.

Os resultados obtidos nos três primeiros cenários foram:

| Cenário | PMV | PMVCE |
|---|---:|---:|
| Base completa | 32,01% | 34,10% |
| Velocidade ≥ 0,2 m/s | 31,97% | 34,76% |
| Três alturas | 30,08% | 31,28% |

Nos três cenários, o PMVCE apresentou valores de acurácia superiores aos do PMV.

Entretanto, os valores também indicam que os dois modelos apresentam limitações na previsão da sensação térmica relatada pelos ocupantes. Portanto, a diferença entre os resultados deve ser interpretada considerando a distribuição dos dados e as condições dos experimentos.

## 8. Resultados de F1-score

Além da acurácia, foram consideradas as médias micro, macro e ponderada (*weighted*) do F1-score.

Essa análise permite observar o desempenho dos modelos considerando diferentes formas de agregação das métricas entre as classes.

### 8.1 Base completa

| Métrica | PMV | PMVCE |
|---|---:|---:|
| F1 micro | 0,3201 | 0,3410 |
| F1 macro | 0,1594 | 0,1542 |
| F1 ponderado | 0,2901 | 0,2961 |

### 8.2 Velocidade relativa ≥ 0,2 m/s

| Métrica | PMV | PMVCE |
|---|---:|---:|
| F1 micro | 0,3197 | 0,3476 |
| F1 macro | 0,1733 | 0,1665 |
| F1 ponderado | 0,3010 | 0,3075 |

### 8.3 Três alturas

| Métrica | PMV | PMVCE |
|---|---:|---:|
| F1 micro | 0,3008 | 0,3128 |
| F1 macro | 0,1721 | 0,1581 |
| F1 ponderado | 0,2744 | 0,2683 |

### 8.4 Dados filtrados: |PMV| ≤ 1,5 e |TSV| ≤ 1,5

| Métrica | PMV | PMVCE |
|---|---:|---:|
| F1 micro | 0,4303 | 0,4526 |
| F1 macro | 0,2261 | 0,2223 |
| F1 ponderado | 0,4231 | 0,4324 |

### 8.5 Interpretação

Os resultados mostram que o PMVCE apresentou F1 micro superior ao PMV nos quatro cenários comparados.

Por outro lado, o PMV apresentou F1 macro superior nos mesmos cenários.

O F1 macro atribui o mesmo peso a cada classe, enquanto o F1 ponderado considera a quantidade de registros de cada classe. Essa distinção é importante porque a distribuição das respostas de sensação térmica não é necessariamente uniforme.

Assim, não é adequado afirmar que um dos modelos apresenta superioridade absoluta. A interpretação depende da métrica utilizada e das características do conjunto de dados.

## 9. Análise das figuras

Além das métricas numéricas, foram analisadas figuras relacionadas à distribuição das variáveis, às discrepâncias entre os modelos, à comparação com as respostas dos ocupantes e à distribuição de viés.

Entre as figuras regeneradas e revisadas estão:

- Distribuições das variáveis de entrada.
- Histogramas de discrepâncias entre os modelos.
- Comparações entre previsões e respostas TSV.
- Comparações específicas para três alturas.
- Distribuição da velocidade do ar.
- Regiões de conforto PMV.
- Distribuição de viés dos modelos.
- Gráficos de acurácia das classificações.
- Distribuição de preferência térmica e aceitabilidade.

As figuras são mantidas na estrutura original do projeto, principalmente em `Manuscript/src/figures/`.

## 10. Limitações da reprodução

A reprodução computacional apresenta algumas limitações que precisam ser consideradas.

Primeiramente, a versão da biblioteca utilizada pode influenciar os resultados. Diferenças entre versões de dependências e procedimentos de processamento podem produzir variações em relação aos resultados publicados.

Além disso, a análise realizada não deve ser interpretada como uma reprodução integral de todos os resultados do artigo. O trabalho concentrou-se nos experimentos e nas saídas que foram executados e verificados no ambiente utilizado.

A distribuição desigual das classes de sensação térmica também pode influenciar as métricas, especialmente o F1 macro e o F1 ponderado.

Por fim, as alterações realizadas no código foram voltadas à correção do processamento dos subconjuntos e à geração das figuras, sem modificar intencionalmente as equações dos modelos.

## 11. Proposta de aplicação no Grupo 1

O estudo também oferece uma possibilidade de fundamentação metodológica para o projeto de caracterização do conforto térmico nas salas do Bloco 4 da Universidade Federal do Ceará, Campus Quixadá.

O Grupo 1 possui informações coletadas por questionários, incluindo votos de sensação térmica (TSV), além de informações que permitem estimar o metabolismo (MET) e o isolamento térmico das roupas (CLO).

A proposta consiste em complementar esses dados com variáveis ambientais e aplicar os modelos PMV e PMVCE.

O PMV poderia funcionar como referência para estimar a sensação térmica a partir das condições ambientais e pessoais. O PMVCE permitiria investigar a influência do efeito de resfriamento associado ao movimento do ar.

As previsões poderiam ser comparadas com as respostas dos participantes, permitindo investigar a concordância entre as estimativas dos modelos e a percepção dos ocupantes.

Entretanto, essa aplicação ainda é uma proposta. A base atual possui 40 respostas, distribuídas entre as zonas R1, R2, R5 e R6:

| Zona | Respostas |
|---|---:|
| R1 | 6 |
| R2 | 6 |
| R3 | 0 |
| R4 | 0 |
| R5 | 21 |
| R6 | 7 |
| **Total** | **40** |

Ainda é necessário obter dados ambientais internos compatíveis com os horários e as zonas dos questionários.

## 12. Plano de ação proposto

Para uma futura aplicação dos modelos no projeto do Grupo 1, propõe-se um plano dividido em seis etapas.

**Etapa 1 — Organização dos dados existentes**

Reunir os questionários, os votos TSV, as informações de MET e CLO e os registros de zona e horário, verificando dados ausentes e inconsistências.

**Etapa 2 — Obtenção das variáveis ambientais**

Obter temperatura do ar, temperatura radiante média, umidade relativa e velocidade do ar para cada zona e período analisado. As medições devem representar as condições internas efetivamente vivenciadas pelos participantes.

**Etapa 3 — Sincronização dos dados**

Relacionar cada resposta do questionário às condições ambientais correspondentes à mesma zona e a uma janela de tempo compatível.

Não se deve utilizar uma medição de outro dia como se representasse as condições vivenciadas pelo participante.

**Etapa 4 — Cálculo dos modelos**

Aplicar o PMV e o PMVCE utilizando entradas equivalentes, respeitando as especificações metodológicas das abordagens comparadas.

**Etapa 5 — Comparação com as respostas dos ocupantes**

Comparar as previsões com os votos TSV utilizando métricas como acurácia, F1-score e matriz de confusão. Para análises numéricas de erro, poderão ser considerados viés, MAE e RMSE, desde que as escalas e os valores comparados sejam compatíveis.

**Etapa 6 — Interpretação dos resultados**

Analisar a concordância entre os modelos e as respostas dos participantes por zona e faixa horária, investigando as condições nas quais cada abordagem apresenta melhor desempenho.

## 13. Contribuições esperadas e limites da proposta

A aplicação futura dos modelos poderá ampliar a análise de conforto térmico realizada pelo Grupo 1.

Entre as contribuições esperadas estão:

- Comparação das previsões dos modelos com as respostas dos questionários.
- Análise da influência da velocidade do ar na sensação térmica estimada.
- Produção de gráficos por zona e faixa horária.
- Identificação de possíveis diferenças entre ambientes.
- Apoio a futuras investigações sobre ventilação e distribuição do ar.

Entretanto, a proposta apresenta limitações. A base atual possui quantidade reduzida de respostas e não contempla todas as seis zonas. Também não existem, até o momento, variáveis ambientais internas sincronizadas com os questionários.

Por esse motivo, não é possível antecipar qual modelo apresentará melhor desempenho nas salas estudadas.

Os modelos devem ser utilizados como instrumentos complementares de análise, sem substituir a percepção real dos ocupantes.

## 14. Considerações finais

A reprodução computacional permitiu compreender melhor os modelos PMV e PMVCE, analisar o código disponibilizado pelos autores e investigar os resultados em diferentes condições de seleção dos dados.

Nos cenários avaliados, o PMVCE apresentou resultados superiores em acurácia e F1 micro, enquanto o PMV apresentou valores superiores em F1 macro.

Esses resultados demonstram que a comparação entre modelos deve considerar diferentes métricas e as características da distribuição das classes, evitando conclusões baseadas em um único indicador.

Além da análise do artigo, o estudo permitiu identificar uma possibilidade de aplicação metodológica no projeto de conforto térmico do Grupo 1. Essa continuidade depende da obtenção de dados ambientais confiáveis e sincronizados com as respostas dos participantes.

Dessa forma, a reprodução do artigo constitui uma referência para futuras investigações, contribuindo para uma análise mais integrada entre condições ambientais, modelos matemáticos e percepção térmica dos ocupantes.

## 15. Referências

TARTARINI, Federico; SCHIAVON, Stefano. Comparative analysis of PMV Models accuracy implemented in the ISO 7730:2005 and ASHRAE 55:2023. *Building and Environment*, v. 275, art. 112766, 2025. DOI: https://doi.org/10.1016/j.buildenv.2025.112766.

TARTARINI, Federico. *paper-pmv-comparison*. Repositório de código-fonte. Disponível em: https://github.com/FedericoTartarini/paper-pmv-comparison.

ASHRAE. *Global Thermal Comfort Database II*. Base de dados de conforto térmico.

ISO. *ISO 7730:2005 — Ergonomics of the thermal environment*. Analytical determination and interpretation of thermal comfort using calculation of the PMV and PPD indices and local thermal comfort criteria.

ASHRAE. *ANSI/ASHRAE Standard 55-2023 — Thermal Environmental Conditions for Human Occupancy*.
