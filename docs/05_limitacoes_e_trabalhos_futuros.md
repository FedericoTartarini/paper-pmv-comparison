# Limitações, Cuidados Científicos e Trabalhos Futuros

## 1. Introdução

Este documento reúne as principais limitações identificadas durante a reprodução computacional do artigo *Comparative analysis of PMV Models accuracy implemented in the ISO 7730:2005 and ASHRAE 55:2023*, de Federico Tartarini e Stefano Schiavon (2025), e apresenta possibilidades de continuidade do estudo.

A documentação dessas limitações é importante para delimitar o alcance dos resultados, evitar conclusões além das evidências disponíveis e estabelecer uma base metodológica para futuras investigações.

As observações estão organizadas em três dimensões:

- limitações da reprodução computacional;
- limitações dos dados e das métricas;
- limitações e possibilidades de aplicação no projeto de conforto térmico do Grupo 1 da UFC Quixadá.

## 2. Limitações da reprodução computacional

### 2.1 Diferenças entre ambientes computacionais

A reprodução foi executada em Linux Mint 22, utilizando Python 3.10.22 e a biblioteca `pythermalcomfort` na versão 2.8.1.

A versão utilizada pode diferir daquela empregada originalmente pelos autores ou especificada em outros arquivos de configuração do repositório.

Diferenças entre versões de bibliotecas podem afetar funções auxiliares, parâmetros, resultados intermediários e procedimentos de processamento.

Por esse motivo, a versão do ambiente computacional deve ser registrada e considerada na interpretação dos resultados.

### 2.2 Escopo da reprodução

O trabalho realizado reproduziu e verificou um conjunto de procedimentos e experimentos selecionados do repositório original.

Não se afirma que todos os resultados, tabelas, figuras e análises do artigo foram integralmente reproduzidos.

Os resultados apresentados na documentação correspondem às execuções realizadas e verificadas no ambiente utilizado.

Essa distinção é importante para que a reprodução seja descrita com precisão, sem atribuir ao projeto um nível de equivalência que não foi demonstrado.

### 2.3 Alterações no código original

Foram realizados dois ajustes pontuais no código:

1. Correção do uso do conjunto de dados na função `plot_stacked_bar_predictions_ts`, substituindo a referência ao DataFrame global pelo parâmetro `data_`.
2. Correção da ordem de salvamento e exibição das figuras na função `plot_bias_distribution_by_variable_binned`, garantindo que `plt.savefig()` fosse executado antes de `plt.show()`.

Esses ajustes tiveram como objetivo corrigir o processamento de subconjuntos e a geração das visualizações.

As equações dos modelos PMV e PMVCE não foram modificadas.

Mesmo assim, as alterações devem permanecer documentadas para permitir que outras pessoas compreendam as diferenças entre o código original e a versão utilizada na reprodução.

## 3. Limitações da base de dados

### 3.1 Distribuição das observações

A base utilizada possui 49.245 registros e 85 colunas.

Entretanto, a quantidade de registros não garante que todas as categorias de sensação térmica estejam igualmente representadas.

A distribuição das respostas pode influenciar o desempenho dos modelos, especialmente nas métricas de classificação.

### 3.2 Desequilíbrio entre classes

Quando determinadas categorias possuem muito mais observações do que outras, as métricas globais podem refletir principalmente o desempenho nas classes mais frequentes.

Isso pode fazer com que um modelo apresente uma acurácia relativamente maior sem necessariamente apresentar bom desempenho em todas as categorias.

Por essa razão, a análise considerou F1 micro, F1 macro e F1 weighted, além da acurácia.

### 3.3 Dependência dos filtros experimentais

Os cinco experimentos utilizaram diferentes critérios de seleção:

- base completa;
- velocidade do ar igual ou superior a 0,2 m/s;
- velocidade do ar e três alturas;
- restrição de PMV e TSV;
- restrição de PMV próximo da neutralidade.

Esses filtros alteram a composição da amostra.

Consequentemente, diferenças de desempenho entre experimentos não devem ser atribuídas exclusivamente a mudanças no comportamento dos modelos.

A comparação precisa considerar a quantidade de registros, as características dos subconjuntos e a distribuição das categorias.

## 4. Limitações das métricas de avaliação

### 4.1 Acurácia

A acurácia fornece uma medida geral da proporção de classificações corretas.

Entretanto, pode ocultar um desempenho baixo em categorias menos frequentes.

Por isso, não deve ser utilizada isoladamente para determinar qual modelo apresenta melhor comportamento.

### 4.2 F1-score

As diferentes formas de agregação do F1-score fornecem perspectivas complementares:

- F1 micro: considera conjuntamente as contribuições das classes;
- F1 macro: atribui o mesmo peso a cada classe;
- F1 weighted: pondera os resultados pela frequência de cada classe.

Na reprodução, o PMVCE apresentou F1 micro superior nos quatro cenários documentados, enquanto o PMV apresentou F1 macro superior nos mesmos cenários.

Essa diferença mostra que o resultado depende da métrica escolhida.

### 4.3 Interpretação das categorias

A classificação depende da forma como os valores contínuos dos modelos são associados às categorias de sensação térmica.

A definição dos intervalos e a correspondência entre as escalas precisam ser verificadas e documentadas.

Uma comparação inadequada entre categorias pode alterar as métricas e produzir interpretações equivocadas.

### 4.4 Métricas complementares

Futuras análises poderão incorporar:

- matriz de confusão;
- precisão e revocação por classe;
- viés;
- erro absoluto médio (MAE);
- raiz do erro quadrático médio (RMSE);
- medidas de incerteza.

As métricas numéricas devem ser aplicadas somente quando houver correspondência metodológica adequada entre as escalas comparadas.

## 5. Limitações da aplicação ao projeto Grupo 1

O projeto de conforto térmico do Grupo 1, desenvolvido no Bloco 4 da UFC Campus Quixadá, possui informações de questionários coletados entre 28 de setembro e 1º de outubro de 2026.

Foram registradas 40 respostas:

| Zona | Respostas |
|---|---:|
| R1 | 6 |
| R2 | 6 |
| R3 | 0 |
| R4 | 0 |
| R5 | 21 |
| R6 | 7 |
| **Total** | **40** |

Essa distribuição apresenta limitações para uma comparação equilibrada entre as seis zonas.

### 5.1 Ausência de respostas em R3 e R4

As zonas R3 e R4 não possuem respostas no levantamento considerado.

Portanto, não será possível comparar as estimativas dos modelos com respostas subjetivas dos ocupantes nessas zonas utilizando apenas os registros atuais.

### 5.2 Concentração de respostas em R5

A zona R5 concentra 21 das 40 respostas.

Essa concentração pode influenciar os resultados gerais, especialmente quando as métricas são calculadas sobre todas as observações agrupadas.

Uma análise por zona deverá apresentar separadamente a quantidade de registros e os resultados disponíveis em cada região.

### 5.3 Ausência de medições ambientais sincronizadas

A principal limitação atual para a aplicação local é a necessidade de obter medições ambientais reais e sincronizadas com os questionários.

Para calcular PMV e PMVCE, são necessárias informações sobre:

- temperatura do ar;
- temperatura radiante média;
- umidade relativa;
- velocidade relativa do ar;
- taxa metabólica;
- isolamento térmico da vestimenta.

Embora o projeto possua registros relacionados aos cronogramas de questionários e relatórios, esses registros não equivalem a medições ambientais dos sensores.

Dados simulados ou exemplos didáticos também não devem ser apresentados como medições reais.

### 5.4 Sincronização temporal

Mesmo quando houver medições ambientais disponíveis, será necessário verificar se elas representam as condições vivenciadas pelos participantes no momento das respostas.

Uma medição realizada muito antes ou depois do preenchimento do questionário pode não representar adequadamente a condição térmica experimentada.

Por isso, os critérios de associação temporal deverão ser definidos e documentados.

## 6. Cuidados científicos na interpretação

Alguns cuidados devem orientar a apresentação dos resultados:

1. Não afirmar que o PMVCE é universalmente superior ao PMV.
2. Não afirmar que o PMV apresenta melhor desempenho em todas as classes apenas com base na acurácia.
3. Não atribuir diferenças entre experimentos exclusivamente à velocidade do ar.
4. Não comparar diretamente amostras com composições muito diferentes sem contextualização.
5. Não confundir PMVCE com ePMV.
6. Não apresentar dados simulados como resultados de medições físicas.
7. Não tratar as estimativas dos modelos como substitutas da percepção dos ocupantes.
8. Não afirmar que a reprodução executada contempla integralmente todas as análises do artigo.
9. Registrar as versões das bibliotecas e os ajustes realizados no código.
10. Apresentar os resultados com a quantidade de observações utilizada em cada cenário.

Esses cuidados ajudam a manter a coerência entre os dados disponíveis, os procedimentos executados e as conclusões apresentadas.

## 7. Trabalhos futuros relacionados à reprodução do artigo

A reprodução computacional poderá ser aprofundada por meio das seguintes atividades:

### 7.1 Verificação integral das dependências

Conferir as versões de todas as bibliotecas utilizadas, comparando o ambiente de execução com os arquivos de dependências disponibilizados pelos autores.

Também será importante documentar as diferenças identificadas e seus possíveis efeitos.

### 7.2 Comparação detalhada com o artigo original

Conferir individualmente as tabelas, figuras e resultados publicados, identificando quais foram reproduzidos, quais apresentaram diferenças e quais ainda não foram verificados.

### 7.3 Análise por classe

Investigar o desempenho dos modelos em cada categoria de sensação térmica, utilizando matrizes de confusão e métricas individuais.

Essa análise poderá revelar padrões que não aparecem nas métricas globais.

### 7.4 Investigação da velocidade do ar

Realizar análises adicionais para compreender como a velocidade do ar está relacionada às diferenças entre PMV e PMVCE.

Sempre que possível, deverão ser considerados outros fatores ambientais e individuais para evitar interpretações causais indevidas.

### 7.5 Reprodutibilidade

Documentar os comandos de execução, dependências, parâmetros, arquivos de entrada e resultados gerados.

Essa organização poderá facilitar a repetição dos experimentos por outros pesquisadores.

## 8. Trabalhos futuros relacionados ao Grupo 1

Para o projeto de conforto térmico do Grupo 1, são propostas as seguintes atividades:

### 8.1 Ampliar a coleta de respostas

Realizar novos levantamentos, especialmente nas zonas R3 e R4, buscando melhorar a cobertura espacial do estudo.

### 8.2 Integrar medições ambientais

Obter dados reais de temperatura do ar, temperatura radiante média, umidade relativa e velocidade do ar.

A instalação e a operação dos sensores deverão ser documentadas.

### 8.3 Sincronizar questionários e sensores

Definir uma estratégia de associação entre os registros subjetivos e as medições ambientais, considerando zona, data e horário.

### 8.4 Implementar o cálculo dos modelos

Desenvolver uma rotina que calcule PMV e PMVCE a partir das mesmas entradas, registrando parâmetros, versões e resultados.

### 8.5 Desenvolver análises comparativas

Avaliar o desempenho dos modelos por zona e período, utilizando métricas de classificação e medidas numéricas adequadas.

### 8.6 Avaliar a influência da velocidade do ar

Investigar se as diferenças entre PMV e PMVCE variam conforme as condições de movimentação do ar observadas nas salas.

### 8.7 Documentar a qualidade dos dados

Registrar falhas de sensores, valores ausentes, intervalos sem medições, condições de instalação e critérios de descarte.

Essa documentação será importante para avaliar a confiabilidade das análises.

## 9. Resultados esperados dos trabalhos futuros

Com a continuidade das atividades, espera-se:

- ampliar a cobertura de dados entre as zonas;
- obter medições ambientais internas reais;
- relacionar as condições ambientais às respostas dos ocupantes;
- calcular PMV e PMVCE com entradas equivalentes;
- compreender diferenças entre os modelos em condições locais;
- avaliar o desempenho por categoria de sensação térmica;
- identificar limitações e oportunidades de melhoria na instrumentação;
- estabelecer uma rotina de análise reproduzível.

Os resultados deverão ser apresentados de acordo com as evidências efetivamente obtidas, sem antecipar qual modelo terá melhor desempenho.

## 10. Considerações finais

A reprodução computacional permitiu analisar diferenças entre PMV e PMVCE em diferentes cenários, evidenciando que o desempenho relativo depende das métricas utilizadas e da composição dos dados.

O PMVCE apresentou maior acurácia nos três experimentos principais e maior F1 micro nos quatro cenários documentados. O PMV, por sua vez, apresentou maior F1 macro nos mesmos quatro cenários.

Esses resultados não demonstram superioridade absoluta de um dos modelos.

Para o projeto do Grupo 1, a principal oportunidade de continuidade está na integração entre questionários e medições ambientais internas reais. Essa etapa permitirá investigar a aplicabilidade dos modelos nas condições específicas das salas do Bloco 4.

A documentação das limitações e dos trabalhos futuros estabelece, assim, uma base para a continuidade do estudo, preservando a distinção entre resultados reproduzidos, dados locais disponíveis e atividades ainda pendentes.

## 11. Referência

TARTARINI, Federico; SCHIAVON, Stefano. Comparative analysis of PMV Models accuracy implemented in the ISO 7730:2005 and ASHRAE 55:2023. *Building and Environment*, v. 275, art. 112766, 2025.

DOI: https://doi.org/10.1016/j.buildenv.2025.112766

Repositório original: https://github.com/FedericoTartarini/paper-pmv-comparison

Repositório da reprodução: https://github.com/nathalia0902/paper-pmv-comparison
