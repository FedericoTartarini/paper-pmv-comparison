# Registro técnico da reprodução do artigo

## 1. Identificação do trabalho

**Artigo:** Comparative analysis of PMV Models accuracy implemented in the ISO 7730:2005 and ASHRAE 55:2023

**Autores:** Federico Tartarini e Stefano Schiavon

**Publicação:** Building and Environment, volume 275, artigo 112766, 2025.

**DOI:** https://doi.org/10.1016/j.buildenv.2025.112766

**Repositório original:** https://github.com/FedericoTartarini/paper-pmv-comparison

**Fork utilizado:** https://github.com/nathalia0902/paper-pmv-comparison

## 2. Objetivo

Reproduzir e analisar partes dos experimentos apresentados no artigo, utilizando o código disponibilizado pelos autores e a base de dados ASHRAE Global Thermal Comfort Database II.

O trabalho compara dois modelos:

- **PMV:** modelo de conforto térmico baseado na ISO 7730:2005.
- **PMVCE:** modelo PMV com aplicação do efeito de resfriamento (*Cooling Effect*), conforme a abordagem associada à ASHRAE 55:2023.

O objetivo é verificar os resultados produzidos pelo código, compreender o comportamento dos modelos em diferentes condições e documentar ajustes necessários para a execução e análise.

## 3. Ambiente de desenvolvimento

- Sistema operacional: Linux Mint 22.
- Python: 3.10.22.
- Ambiente virtual: `.venv-paper310`.
- Repositório: `paper-pmv-comparison`.
- Bibliotecas e dependências: conforme o ambiente definido pelo projeto original.

O artigo menciona `pythermalcomfort` 2.8.1 em sua metodologia, enquanto o arquivo `Pipfile.lock` do repositório registra outra versão. Essa diferença foi identificada e deve ser considerada ao interpretar a reprodução.

## 4. Base de dados e processamento

O arquivo processado utilizado nas análises foi `Data/db_analysis.pkl.gz`.

Dimensão da base:

- 49.245 registros.
- 85 colunas.

Foram verificadas as principais variáveis utilizadas na análise, incluindo temperatura do ar (`ta`), temperatura radiante (`tr`), umidade relativa (`rh`), velocidade relativa do ar (`vel_r`), metabolismo (`met`), isolamento da roupa (`clo_d`), PMV, PMVCE e sensação térmica (`thermal_sensation`).

A comparação entre os dados originais e os dados recalculados indicou:

- Mesma quantidade de registros e colunas.
- Mesmas colunas.
- Diferenças residuais de ponto flutuante em algumas variáveis de entrada.
- Valores idênticos para PMV, PMVCE, PPD, PPDCE e isolamento de roupa calculado (`i_cl_r`) nos 49.245 registros.

Portanto, o reprocessamento não apresentou alterações significativas nos valores analisados.

## 5. Experimentos analisados

Foram considerados diferentes recortes da base:

| Experimento | Critério | Registros |
|---|---|---:|
| 1 | Base completa | 49.245 |
| 2 | Velocidade relativa do ar ≥ 0,2 m/s | 15.324 |
| 3 | Velocidade relativa ≥ 0,2 m/s e dados disponíveis nas três alturas | 3.059 |
| 4 | \|PMV\| ≤ 1,5 e \|TSV\| ≤ 1,5 | 35.741 |
| 5 | \|PMV\| ≤ 0,5 | 25.206 |

TSV corresponde à sensação térmica relatada pelos participantes.

Os experimentos foram utilizados para observar o desempenho dos modelos em diferentes condições e subconjuntos da base.

## 6. Alterações realizadas no código

Foram identificados e corrigidos dois pontos em `main.py`.

### 6.1. Uso incorreto do conjunto de dados na função de gráfico

Na função `plot_stacked_bar_predictions_ts`, o filtro de velocidade do ar utilizava a variável global `df`, embora a função recebesse o conjunto de dados pelo parâmetro `data_`.

A implementação foi ajustada para utilizar `data_`, permitindo que a função trabalhe corretamente com subconjuntos específicos, incluindo o conjunto de dados das três alturas.

### 6.2. Ordem de salvamento do gráfico de distribuição de viés

Na função `plot_bias_distribution_by_variable_binned`, a chamada `plt.show()` ocorria antes de `plt.savefig()`.

A ordem foi alterada para salvar a figura antes de exibi-la. Também foi incluído `bbox_inches="tight"` para reduzir problemas de corte nas margens.

Essas alterações não modificam as equações dos modelos PMV e PMVCE.

## 7. Resultados de acurácia

A acurácia foi calculada comparando as classes previstas pelos modelos com as classes de sensação térmica relatadas.

| Conjunto | PMV | PMVCE |
|---|---:|---:|
| Base completa | 32,01% | 34,10% |
| Velocidade ≥ 0,2 m/s | 31,97% | 34,76% |
| Três alturas | 30,08% | 31,28% |

Nos três recortes, o PMVCE apresentou acurácia superior à do PMV, embora a diferença varie conforme o conjunto analisado.

## 8. Resultados de F1-score

Foram calculadas as médias micro, macro e ponderada (*weighted*).

### Base completa

| Métrica | PMV | PMVCE |
|---|---:|---:|
| Micro | 0,3201 | 0,3410 |
| Macro | 0,1594 | 0,1542 |
| Weighted | 0,2901 | 0,2961 |

### Velocidade relativa ≥ 0,2 m/s

| Métrica | PMV | PMVCE |
|---|---:|---:|
| Micro | 0,3197 | 0,3476 |
| Macro | 0,1733 | 0,1665 |
| Weighted | 0,3010 | 0,3075 |

### Três alturas

| Métrica | PMV | PMVCE |
|---|---:|---:|
| Micro | 0,3008 | 0,3128 |
| Macro | 0,1721 | 0,1581 |
| Weighted | 0,2744 | 0,2683 |

### Dados filtrados

Critério: |PMV| ≤ 1,5 e |TSV| ≤ 1,5.

| Métrica | PMV | PMVCE |
|---|---:|---:|
| Micro | 0,4303 | 0,4526 |
| Macro | 0,2261 | 0,2223 |
| Weighted | 0,4231 | 0,4324 |

Os resultados mostram que o PMVCE apresenta valores superiores de F1 micro em todos os recortes. Entretanto, o PMV apresenta F1 macro superior em todos eles.

Não é possível afirmar que um modelo seja superior em todas as situações: a conclusão depende da métrica utilizada e da distribuição das classes.

## 9. Figuras atualizadas

Foram regeneradas e revisadas figuras relacionadas a:

- Distribuição das variáveis de entrada.
- Distribuição de discrepâncias entre modelos.
- Discrepâncias considerando três alturas.
- Comparação dos modelos com a sensação térmica relatada.
- Comparação dos modelos nas três alturas.
- Distribuição da velocidade do ar nas três alturas.
- Regiões de conforto PMV.
- Distribuição de viés dos modelos.
- Acurácia das classificações.
- Distribuição de preferência térmica e aceitabilidade.

Também foi gerada uma figura específica para a acurácia dos modelos no conjunto de três alturas:

`bar_stacked_model_accuracy_0.2_three_heights.pdf`

## 10. Limitações e observações

- Os resultados apresentados correspondem aos experimentos executados e verificados neste ambiente.
- A reprodução não deve ser considerada uma reprodução integral de todos os resultados do artigo.
- A diferença de versão de `pythermalcomfort` entre a metodologia descrita e o arquivo de dependências deve ser considerada.
- A acurácia e o F1-score dependem da distribuição das classes e dos critérios de filtragem.
- As alterações realizadas no código foram pontuais e não modificaram as equações dos modelos.
- A licença e as condições de redistribuição do código e dos dados originais devem ser verificadas antes de qualquer redistribuição independente.

## 11. Histórico de publicação

O trabalho foi registrado no fork pessoal do GitHub.

**Commit:** `8283749`

**Mensagem:** `docs: document PMV comparison reproduction and update figures`

Foram publicados 18 arquivos, incluindo documentação, código e figuras atualizadas.

O arquivo `Data/db_analysis.pkl.gz` permaneceu fora desse commit, pois sua alteração decorreu do reprocessamento local e não foi considerada necessária para esse registro.

## 12. Conclusão técnica

A reprodução permitiu verificar a consistência do processamento da base, executar análises em diferentes subconjuntos e identificar ajustes pontuais necessários no código de geração de figuras.

Os resultados indicam uma vantagem do PMVCE em acurácia e F1 micro nos conjuntos analisados, enquanto o PMV apresenta desempenho superior em F1 macro.

Assim, a comparação evidencia que a avaliação dos modelos não deve se apoiar em uma única métrica. É necessário considerar também a distribuição das classes, as condições ambientais e os critérios de seleção dos dados.

