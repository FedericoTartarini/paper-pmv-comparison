# Proposta de Aplicação dos Modelos PMV e PMVCE no Projeto de Conforto Térmico do Grupo 1

## 1. Introdução

Este documento apresenta uma proposta metodológica para investigar a aplicação dos modelos de conforto térmico PMV e PMVCE no projeto desenvolvido pelo Grupo 1 da Universidade Federal do Ceará (UFC), Campus Quixadá.

A proposta utiliza como referência o artigo *Comparative analysis of PMV Models accuracy implemented in the ISO 7730:2005 and ASHRAE 55:2023*, de Tartarini e Schiavon (2025), cuja reprodução computacional permitiu observar diferenças no desempenho dos dois modelos em diferentes cenários experimentais.

A intenção é aproveitar os procedimentos e as questões metodológicas identificadas no artigo para estruturar uma investigação aplicada às salas do Bloco 4, sem pressupor antecipadamente que um dos modelos apresentará melhor desempenho no ambiente estudado.

Esta proposta representa uma etapa futura do projeto. Os resultados apresentados na reprodução do artigo não correspondem a resultados experimentais obtidos nas salas da UFC Quixadá.

## 2. Contexto do projeto Grupo 1

O projeto de conforto térmico do Grupo 1 está relacionado à avaliação das condições ambientais e da percepção térmica dos ocupantes em salas do Bloco 4 da UFC Campus Quixadá.

O ambiente foi organizado em seis zonas de análise:

- R1;
- R2;
- R3;
- R4;
- R5;
- R6.

O levantamento por questionário foi realizado entre 28 de setembro e 1º de outubro de 2026.

Foram registradas 40 respostas, distribuídas da seguinte forma:

| Zona | Quantidade de respostas |
|---|---:|
| R1 | 6 |
| R2 | 6 |
| R3 | 0 |
| R4 | 0 |
| R5 | 21 |
| R6 | 7 |
| **Total** | **40** |

Observa-se uma distribuição desigual entre as zonas. R5 concentra mais da metade das respostas, enquanto R3 e R4 não possuem respostas no levantamento considerado.

Essa distribuição deverá ser levada em conta na análise, pois pode limitar comparações entre salas e influenciar a representatividade dos resultados.

## 3. Informações disponíveis

O questionário aplicado contém informações relacionadas à percepção térmica dos ocupantes e às condições individuais relevantes para a avaliação do conforto térmico.

Entre as informações de interesse estão:

| Informação | Utilidade na análise |
|---|---|
| TSV (*Thermal Sensation Vote*) | Registrar a sensação térmica informada pelo ocupante |
| MET | Representar a taxa metabólica estimada |
| CLO | Representar o isolamento térmico da vestimenta |
| Zona | Identificar a sala ou região avaliada |
| Data e horário | Permitir a associação com as condições ambientais |
| Preferência térmica | Complementar a interpretação da percepção dos ocupantes |
| Aceitabilidade ou satisfação | Apoiar a análise da avaliação subjetiva do ambiente |

A TSV é particularmente importante porque permite comparar a sensação térmica informada pelos ocupantes com as estimativas produzidas pelos modelos.

MET e CLO também são relevantes, pois representam características individuais utilizadas no cálculo do PMV e do PMVCE.

## 4. Dados ambientais necessários

Para calcular os modelos, é necessário obter as variáveis ambientais correspondentes ao período e ao local de cada resposta.

As principais variáveis necessárias são:

| Variável | Símbolo | Finalidade |
|---|---|---|
| Temperatura do ar | Ta | Representar a temperatura do ambiente |
| Temperatura radiante média | Tr | Representar a influência térmica das superfícies ao redor |
| Umidade relativa | RH | Representar a condição de umidade do ar |
| Velocidade relativa do ar | vel_r | Representar a movimentação do ar considerada pelo modelo |

Essas variáveis devem ser medidas em condições representativas da região ocupada e em horários compatíveis com a aplicação dos questionários.

A temperatura do ar, isoladamente, não é suficiente para calcular adequadamente os modelos. Também é necessário considerar a temperatura radiante média, a umidade relativa e a velocidade do ar.

A obtenção de dados ambientais reais e sincronizados constitui uma etapa indispensável antes de iniciar a comparação local.

## 5. Situação atual da instrumentação e dos dados

O projeto já possui uma estrutura de organização e armazenamento de informações no InfluxDB.

Foram registrados dados relacionados aos cronogramas de questionários e relatórios, incluindo:

- 20 registros de cronograma associados aos questionários;
- 9 registros de cronograma associados aos relatórios.

Esses registros representam informações de organização do levantamento e não devem ser interpretados como medições ambientais realizadas por sensores.

A coleta de dados ambientais reais ainda precisa ser integrada à análise. Portanto, não é possível afirmar, nesta etapa, que existem séries completas e sincronizadas de temperatura do ar, temperatura radiante média, umidade relativa e velocidade do ar para todas as zonas.

Essa distinção evita que dados de planejamento, registros simulados ou exemplos didáticos sejam confundidos com medições físicas do ambiente.

## 6. Objetivo da proposta

Investigar, em uma etapa futura, como os modelos PMV e PMVCE representam a sensação térmica dos ocupantes das salas do Bloco 4 da UFC Quixadá, utilizando medições ambientais e informações individuais coletadas por questionário.

### 6.1 Objetivos específicos

1. Organizar as respostas dos questionários por zona, data e horário.
2. Obter medições ambientais internas correspondentes aos períodos de avaliação.
3. Associar as medições ambientais às respostas dos ocupantes.
4. Calcular PMV e PMVCE utilizando as mesmas condições de entrada.
5. Comparar as estimativas dos modelos com a TSV informada pelos ocupantes.
6. Investigar diferenças de desempenho entre zonas e períodos.
7. Avaliar a influência da velocidade do ar na diferença entre as estimativas dos modelos.

## 7. Metodologia proposta

A aplicação poderá ser organizada em seis etapas principais.

### Etapa 1 — Organização dos questionários

Inicialmente, será necessário estruturar os registros coletados em uma tabela padronizada.

Cada resposta deverá possuir, sempre que disponível:

- identificador do registro;
- zona;
- data;
- horário;
- TSV;
- MET;
- CLO;
- preferência térmica;
- aceitabilidade ou satisfação.

Também será importante verificar dados ausentes, inconsistências de preenchimento e possíveis respostas duplicadas.

A identificação dos registros deverá preservar a privacidade dos participantes, evitando a utilização de informações pessoais desnecessárias.

### Etapa 2 — Aquisição das variáveis ambientais

A próxima etapa consiste em obter medições ambientais internas nas zonas avaliadas.

As medições deverão contemplar:

- temperatura do ar;
- temperatura radiante média;
- umidade relativa;
- velocidade do ar.

Sempre que possível, as medições deverão ocorrer em intervalos regulares e próximos aos horários de aplicação dos questionários.

Também será necessário registrar a identificação da zona, a data e o horário de cada medição.

A instrumentação deverá ser verificada e suas condições de instalação e operação documentadas.

### Etapa 3 — Sincronização dos dados

Após organizar os questionários e as medições ambientais, será necessário associar cada resposta às condições ambientais correspondentes.

A associação deverá considerar:

1. mesma zona;
2. mesma data;
3. compatibilidade entre os horários;
4. intervalo temporal previamente definido;
5. disponibilidade das variáveis necessárias.

O intervalo máximo entre uma resposta e a medição ambiental deverá ser definido metodologicamente, considerando a frequência de aquisição dos sensores e a dinâmica do ambiente.

Caso existam várias medições dentro do intervalo escolhido, poderá ser utilizada uma estatística representativa, como a média, desde que essa decisão seja documentada.

Registros sem medições compatíveis não deverão receber valores ambientais inventados ou estimados sem justificativa metodológica.

### Etapa 4 — Cálculo dos modelos

Com os dados sincronizados, serão calculados os valores de PMV e PMVCE.

Os dois modelos deverão utilizar as mesmas condições de entrada para cada observação:

- Ta;
- Tr;
- RH;
- velocidade relativa do ar;
- MET;
- CLO.

A principal diferença entre as estimativas deverá estar relacionada ao tratamento do efeito de resfriamento do ar na abordagem PMVCE.

A implementação deverá registrar a versão da biblioteca utilizada, os parâmetros de cálculo e as unidades de cada variável.

Também será necessário verificar se os valores de entrada atendem aos requisitos de aplicação das implementações utilizadas.

### Etapa 5 — Comparação com a sensação térmica dos ocupantes

Os resultados calculados serão comparados com a TSV registrada nos questionários.

A análise poderá incluir:

**Comparação por categorias:**
- acurácia;
- precisão;
- revocação;
- F1 micro;
- F1 macro;
- F1 weighted;
- matriz de confusão.

**Comparação numérica:**
- viés;
- erro absoluto médio (MAE);
- raiz do erro quadrático médio (RMSE).

As métricas numéricas deverão ser utilizadas somente após definir uma correspondência metodologicamente adequada entre as escalas do PMV e da TSV.

Também será necessário verificar a codificação das categorias e garantir que os sentidos das escalas estejam alinhados antes da comparação.

### Etapa 6 — Análise por zona e período

Por fim, os resultados poderão ser organizados por sala, data e horário.

Essa etapa permitirá investigar:

- diferenças entre as zonas;
- variações ao longo dos períodos de avaliação;
- possíveis relações entre velocidade do ar e diferenças entre PMV e PMVCE;
- correspondência entre estimativas e percepção térmica dos ocupantes;
- influência da quantidade de respostas disponíveis em cada zona.

A análise deverá apresentar a quantidade de observações utilizada em cada comparação, evitando conclusões baseadas em amostras muito pequenas.

## 8. Arquitetura de dados proposta

A estrutura existente no InfluxDB poderá ser aproveitada para organizar as informações do projeto.

Uma possibilidade é manter separadas as informações de questionários e medições ambientais, relacionando-as posteriormente por zona e horário.

A organização conceitual poderá seguir a estrutura:

**Questionários**
- zona;
- data e horário;
- TSV;
- MET;
- CLO;
- preferência;
- aceitabilidade.

**Medições ambientais**
- zona;
- timestamp;
- Ta;
- Tr;
- RH;
- velocidade do ar;
- identificação do sensor, quando aplicável.

**Resultados dos modelos**
- identificador da observação;
- PMV;
- PMVCE;
- parâmetros utilizados;
- versão da implementação;
- data do processamento.

A associação entre essas estruturas deverá preservar a rastreabilidade dos registros originais.

Os resultados calculados devem ser identificados como dados derivados, distinguindo-os das medições físicas e das respostas originais dos participantes.

## 9. Métricas e critérios de avaliação

A avaliação deverá considerar mais de uma perspectiva.

| Critério | O que permite investigar |
|---|---|
| Acurácia | Proporção geral de classificações corretas |
| F1 micro | Desempenho agregado entre as classes |
| F1 macro | Desempenho médio entre as classes |
| F1 weighted | Desempenho ponderado pela frequência das classes |
| Matriz de confusão | Tipos de divergência entre previsão e resposta |
| Viés | Tendência de superestimar ou subestimar |
| MAE | Magnitude média dos erros absolutos |
| RMSE | Magnitude dos erros com maior penalização para erros elevados |

A análise também deverá apresentar a distribuição das categorias de TSV, pois o desequilíbrio entre classes pode influenciar as métricas de classificação.

Sempre que possível, os resultados deverão ser acompanhados de medidas de incerteza e da quantidade de observações consideradas.

## 10. Cuidados metodológicos

Para garantir uma análise consistente, deverão ser observados os seguintes cuidados:

1. Não utilizar medições ambientais de horários incompatíveis com as respostas.
2. Não tratar registros simulados como medições reais.
3. Não preencher variáveis ausentes com valores arbitrários.
4. Utilizar as mesmas entradas ambientais e individuais nos dois modelos.
5. Registrar a versão das bibliotecas e os parâmetros utilizados.
6. Documentar os critérios de sincronização.
7. Apresentar a quantidade de observações por zona.
8. Considerar o desequilíbrio entre as categorias de sensação térmica.
9. Distinguir resultados calculados de respostas subjetivas.
10. Não afirmar previamente que PMV ou PMVCE será superior.

Além disso, as estimativas dos modelos devem ser interpretadas como instrumentos de apoio à análise de conforto térmico, e não como substitutas da percepção dos ocupantes.

## 11. Limitações atuais

A proposta ainda depende de etapas que não foram concluídas.

Entre as principais limitações estão:

- quantidade reduzida e distribuição desigual de respostas entre as zonas;
- ausência de respostas nas zonas R3 e R4 no levantamento considerado;
- necessidade de medições ambientais reais;
- necessidade de sincronização entre questionários e sensores;
- necessidade de verificar a disponibilidade e a qualidade de todas as variáveis de entrada;
- necessidade de avaliar a representatividade temporal das medições.

A concentração de respostas na zona R5 também deverá ser considerada, pois pode fazer com que resultados gerais sejam influenciados de forma desproporcional por essa região.

## 12. Resultados esperados

Com a execução das etapas propostas, espera-se:

- estabelecer uma base de dados organizada por zona e horário;
- relacionar a percepção térmica dos ocupantes às condições ambientais;
- calcular PMV e PMVCE com entradas equivalentes;
- comparar as estimativas dos modelos com as respostas dos questionários;
- identificar diferenças de desempenho entre as zonas;
- investigar o papel da velocidade do ar nas estimativas;
- documentar as limitações e a qualidade dos dados utilizados.

Esses resultados poderão contribuir para uma compreensão mais detalhada das condições de conforto térmico no Bloco 4.

## 13. Cronograma sugerido

| Etapa | Atividade | Situação |
|---|---|---|
| 1 | Organização dos questionários | Dados já coletados; revisar e padronizar |
| 2 | Aquisição das variáveis ambientais | Pendente |
| 3 | Sincronização entre questionários e medições | Pendente |
| 4 | Cálculo de PMV e PMVCE | Pendente |
| 5 | Comparação com TSV e análise estatística | Pendente |
| 6 | Interpretação por zona e documentação | Pendente |

O cronograma representa uma sequência de atividades proposta. A execução dependerá da disponibilidade dos sensores, da aquisição das medições e da validação dos dados.

## 14. Considerações finais

A reprodução do artigo de Tartarini e Schiavon forneceu uma referência para estruturar uma investigação comparativa entre PMV e PMVCE.

A aplicação ao projeto do Grupo 1 poderá ampliar a análise das condições de conforto térmico nas salas do Bloco 4, relacionando variáveis ambientais, características individuais e percepção térmica dos ocupantes.

Entretanto, a etapa local ainda depende da obtenção de medições ambientais reais e de sua associação temporal com os questionários.

Assim, a proposta estabelece um caminho metodológico para uma investigação futura, sem antecipar resultados ou afirmar a superioridade de um dos modelos.

## 15. Referência

TARTARINI, Federico; SCHIAVON, Stefano. Comparative analysis of PMV Models accuracy implemented in the ISO 7730:2005 and ASHRAE 55:2023. *Building and Environment*, v. 275, art. 112766, 2025.

DOI: https://doi.org/10.1016/j.buildenv.2025.112766

Repositório original: https://github.com/FedericoTartarini/paper-pmv-comparison

Repositório da reprodução: https://github.com/nathalia0902/paper-pmv-comparison
