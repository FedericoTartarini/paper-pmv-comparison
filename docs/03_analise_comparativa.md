# Análise Comparativa dos Modelos PMV e PMVCE

## 1. Introdução

Este documento apresenta uma análise comparativa dos resultados obtidos na reprodução computacional do artigo *Comparative analysis of PMV Models accuracy implemented in the ISO 7730:2005 and ASHRAE 55:2023*, publicado por Federico Tartarini e Stefano Schiavon em 2025.

A comparação considera dois modelos de estimativa de sensação térmica:

- **PMV:** modelo baseado na ISO 7730:2005;
- **PMVCE:** modelo que incorpora o efeito de resfriamento do ar (*Cooling Effect*), conforme a abordagem da ASHRAE 55:2023.

O objetivo é interpretar os resultados obtidos nos diferentes cenários experimentais, considerando acurácia, F1-score e as limitações associadas à distribuição dos dados.

Os números apresentados neste documento correspondem à reprodução realizada neste projeto e não devem ser confundidos automaticamente com os valores publicados no artigo original.

## 2. Contextualização da comparação

O PMV estima a sensação térmica média de um grupo de pessoas a partir de variáveis ambientais e individuais, como temperatura do ar, temperatura radiante média, umidade relativa, velocidade do ar, taxa metabólica e isolamento térmico da vestimenta.

O PMVCE considera o efeito de resfriamento associado à movimentação do ar. Esse aspecto é relevante porque o aumento da velocidade do ar pode intensificar as trocas de calor entre o corpo humano e o ambiente, alterando a sensação térmica percebida.

A comparação entre os dois modelos permite investigar se a consideração desse efeito está associada a diferenças na correspondência entre as estimativas calculadas e as respostas subjetivas dos ocupantes.

É importante destacar que PMVCE não é sinônimo de ePMV. São conceitos e abordagens diferentes.

## 3. Comparação da acurácia

A acurácia representa a proporção de classificações corretas em relação ao total de observações avaliadas.

Os resultados obtidos nos três experimentos principais foram:

| Experimento | Acurácia PMV | Acurácia PMVCE | Diferença |
|---|---:|---:|---:|
| Base completa | 32,01% | 34,10% | +2,09 p.p. |
| Velocidade ≥ 0,2 m/s | 31,97% | 34,76% | +2,79 p.p. |
| Três alturas | 30,08% | 31,28% | +1,20 p.p. |

*Diferença calculada como acurácia do PMVCE menos acurácia do PMV, em pontos percentuais.*

Nos três cenários, o PMVCE apresentou acurácia superior à do PMV.

A maior diferença foi observada no experimento com velocidade do ar igual ou superior a 0,2 m/s, no qual o PMVCE apresentou vantagem de 2,79 pontos percentuais.

Esse resultado é coerente com a motivação de investigar o efeito da movimentação do ar. Entretanto, não permite afirmar isoladamente que a inclusão do efeito de resfriamento seja responsável por toda a diferença observada.

Também é necessário considerar que a acurácia dos dois modelos permaneceu relativamente baixa, indicando que ambos apresentam limitações na correspondência exata entre as categorias estimadas e as respostas dos ocupantes.

## 4. Comparação do F1-score

A análise do F1-score complementa a acurácia, pois permite observar o equilíbrio entre precisão e revocação.

Foram consideradas três formas de agregação: micro, macro e weighted.

### 4.1 F1 micro

| Experimento | PMV | PMVCE | Melhor resultado |
|---|---:|---:|---|
| Base completa | 0,3201 | 0,3410 | PMVCE |
| Velocidade ≥ 0,2 m/s | 0,3197 | 0,3476 | PMVCE |
| Três alturas | 0,3008 | 0,3128 | PMVCE |
| Filtros de PMV e TSV | 0,4303 | 0,4526 | PMVCE |

O PMVCE apresentou F1 micro superior em todos os quatro cenários documentados.

Esse resultado indica maior desempenho global nessa forma de agregação, considerando conjuntamente as contribuições das classes.

Em classificação multiclasse com uma única classe verdadeira por observação, o F1 micro geralmente coincide com a acurácia. Por isso, as duas métricas podem apresentar valores iguais ou muito próximos, dependendo da implementação.

### 4.2 F1 macro

| Experimento | PMV | PMVCE | Melhor resultado |
|---|---:|---:|---|
| Base completa | 0,1594 | 0,1542 | PMV |
| Velocidade ≥ 0,2 m/s | 0,1733 | 0,1665 | PMV |
| Três alturas | 0,1721 | 0,1581 | PMV |
| Filtros de PMV e TSV | 0,2261 | 0,2223 | PMV |

O PMV apresentou F1 macro superior em todos os quatro cenários.

Como o F1 macro atribui o mesmo peso a cada classe, esse resultado sugere que o PMV apresentou melhor equilíbrio médio entre as categorias avaliadas.

Essa métrica é particularmente importante quando existe desequilíbrio na quantidade de observações de cada categoria de sensação térmica.

### 4.3 F1 weighted

| Experimento | PMV | PMVCE | Melhor resultado |
|---|---:|---:|---|
| Base completa | 0,2901 | 0,2961 | PMVCE |
| Velocidade ≥ 0,2 m/s | 0,3010 | 0,3075 | PMVCE |
| Três alturas | 0,2744 | 0,2683 | PMV |
| Filtros de PMV e TSV | 0,4231 | 0,4324 | PMVCE |

O F1 weighted apresentou resultados diferentes conforme o cenário.

O PMVCE teve valores superiores na base completa, no experimento de velocidade do ar e no cenário com filtros de PMV e TSV. No experimento das três alturas, o PMV apresentou valor superior.

Essa variação demonstra que o desempenho relativo dos modelos também depende da composição da amostra e da frequência de cada classe.

## 5. Síntese das métricas

A comparação dos resultados permite resumir o comportamento observado:

| Métrica | Resultado predominante |
|---|---|
| Acurácia | PMVCE superior nos três experimentos principais |
| F1 micro | PMVCE superior nos quatro cenários |
| F1 macro | PMV superior nos quatro cenários |
| F1 weighted | Varia conforme o experimento |

Não existe uma única métrica capaz de descrever completamente o comportamento dos modelos.

O PMVCE apresentou maior proporção geral de classificações corretas nos cenários analisados, enquanto o PMV apresentou melhor resultado médio entre as classes segundo o F1 macro.

## 6. Influência da distribuição das classes

A sensação térmica informada pelos ocupantes pode apresentar distribuição desigual entre as categorias.

Por exemplo, uma base pode conter muito mais respostas próximas da neutralidade térmica do que respostas de calor ou frio intensos.

Nessas condições, um modelo pode obter uma quantidade relativamente elevada de acertos nas classes mais frequentes, mas apresentar desempenho inferior nas classes menos representadas.

A acurácia e o F1 micro refletem mais diretamente o desempenho global da classificação. Já o F1 macro evidencia o desempenho médio entre as classes, sem ponderar pela quantidade de observações.

Por isso, a diferença entre F1 micro e F1 macro reforça a necessidade de analisar a matriz de confusão e a distribuição das categorias.

## 7. Interpretação do experimento com velocidade do ar

O experimento com `vel_r >= 0.2 m/s` apresentou a maior diferença de acurácia entre os modelos: 2,79 pontos percentuais a favor do PMVCE.

Esse cenário é relevante porque o PMVCE considera o efeito de resfriamento do ar.

A observação é compatível com a hipótese de que a consideração desse efeito pode modificar as estimativas de sensação térmica em ambientes com maior movimentação do ar.

Entretanto, o resultado não deve ser interpretado como uma demonstração causal. O subconjunto também possui características próprias e pode diferir da base completa em outras variáveis.

Uma investigação mais aprofundada exigiria controlar as demais condições ambientais e individuais e analisar as diferenças entre as previsões para observações equivalentes.

## 8. Interpretação do experimento com três alturas

O experimento com três alturas apresentou os menores valores de acurácia entre os três cenários principais:

- PMV: 30,08%;
- PMVCE: 31,28%.

A diferença entre os modelos foi de 1,20 ponto percentual a favor do PMVCE.

Esse cenário utiliza uma amostra menor, com 3.059 registros. Portanto, os resultados devem ser interpretados considerando a redução da quantidade de observações e as características específicas do subconjunto.

A análise por altura pode ser relevante em estudos de conforto térmico porque as condições ambientais podem variar conforme a posição de medição no ambiente ocupado.

## 9. Interpretação do experimento com filtros de PMV e TSV

No experimento E4, foram selecionados registros que atendiam simultaneamente aos critérios:

- `|PMV| <= 1.5`;
- `|TSV| <= 1.5`.

A amostra resultante foi de 35.741 registros.

Nesse cenário, ambos os modelos apresentaram valores de F1 micro superiores aos observados nos três primeiros experimentos.

O PMVCE apresentou F1 micro de 0,4526, enquanto o PMV apresentou 0,4303.

O aumento dos valores não deve ser interpretado como uma melhora intrínseca dos modelos. O filtro modifica a amostra e restringe a análise a uma faixa específica de valores.

Portanto, o resultado descreve o desempenho nesse recorte, não necessariamente o comportamento dos modelos em todas as condições térmicas.

## 10. Limitações da interpretação

A análise possui limitações importantes:

1. **Dependência da base:** os resultados refletem as características da base de dados utilizada.
2. **Desequilíbrio entre classes:** categorias com poucas observações podem apresentar desempenho inferior e influenciar o F1 macro.
3. **Influência dos filtros:** os experimentos utilizam subconjuntos diferentes, o que dificulta comparações diretas sem considerar sua composição.
4. **Versão das bibliotecas:** diferenças de ambiente computacional podem influenciar a reprodução de determinados procedimentos.
5. **Escopo da reprodução:** os valores apresentados são resultados obtidos neste projeto, não uma declaração de reprodução integral de todas as análises do artigo.
6. **Limitação das métricas:** acurácia e F1-score não explicam sozinhos a magnitude dos erros nem a percepção individual de conforto.

Para aprofundar a avaliação, seria interessante analisar também matrizes de confusão, desempenho por classe e métricas numéricas de erro, desde que a comparação das escalas seja metodologicamente adequada.

## 11. Relação com o projeto de conforto térmico do Grupo 1

O projeto de conforto térmico do Grupo 1, desenvolvido no contexto do Bloco 4 da UFC Campus Quixadá, busca analisar as condições de conforto térmico em diferentes salas.

O levantamento realizado possui 40 respostas distribuídas entre as zonas:

| Zona | Respostas |
|---|---:|
| R1 | 6 |
| R2 | 6 |
| R3 | 0 |
| R4 | 0 |
| R5 | 21 |
| R6 | 7 |
| **Total** | **40** |

O questionário contém informações relacionadas à sensação térmica dos ocupantes, taxa metabólica, isolamento térmico da vestimenta e identificação da zona e do horário.

A comparação entre PMV e PMVCE pode servir como referência metodológica para uma futura aplicação ao projeto.

Entretanto, ainda é necessário obter dados ambientais internos sincronizados com as respostas dos questionários, incluindo:

- temperatura do ar;
- temperatura radiante média;
- umidade relativa;
- velocidade do ar.

Sem essas variáveis, não é possível realizar uma comparação local consistente entre as previsões dos modelos e as respostas dos ocupantes.

Os registros de questionários e relatórios existentes no banco de dados não devem ser confundidos com medições ambientais reais dos sensores.

## 12. Aplicação futura ao Grupo 1

Uma futura aplicação dos modelos pode seguir as seguintes etapas:

1. organizar as respostas por zona, data e horário;
2. obter as variáveis ambientais internas;
3. sincronizar as medições com as respostas dos ocupantes;
4. calcular PMV e PMVCE utilizando entradas equivalentes;
5. comparar as estimativas com a sensação térmica informada;
6. analisar os resultados por sala, horário e condição ambiental.

A avaliação poderá utilizar acurácia, F1-score e matriz de confusão para a comparação por categorias.

Também poderão ser consideradas métricas como MAE e RMSE, desde que as escalas e os procedimentos de comparação sejam definidos adequadamente.

A análise deverá considerar a quantidade de respostas disponíveis em cada zona. A ausência de respostas em R3 e R4 impede uma comparação baseada em questionários nessas duas zonas com os dados atuais.

## 13. Conclusão

A reprodução computacional demonstrou diferenças entre o PMV e o PMVCE nos cenários avaliados.

O PMVCE apresentou maior acurácia nos três experimentos principais e maior F1 micro nos quatro cenários documentados. Por outro lado, o PMV apresentou maior F1 macro em todos esses cenários.

O F1 weighted apresentou variações conforme o subconjunto analisado.

Portanto, os resultados não sustentam uma afirmação de superioridade absoluta de um modelo sobre o outro. A escolha e a interpretação dos modelos dependem do objetivo da avaliação, das condições ambientais e da distribuição das respostas.

Para o projeto do Grupo 1, o estudo oferece uma referência para uma futura investigação comparativa, condicionada à obtenção de medições ambientais internas e à sincronização dessas informações com os questionários.

## 14. Referência

TARTARINI, Federico; SCHIAVON, Stefano. Comparative analysis of PMV Models accuracy implemented in the ISO 7730:2005 and ASHRAE 55:2023. *Building and Environment*, v. 275, art. 112766, 2025.

DOI: https://doi.org/10.1016
