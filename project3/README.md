# Projeto `<Título em Português>`
# Project `<Title in English>`

> **Rascunho.** Esqueleto que segue o [template do P3](https://github.com/santanche/nlp2learn/tree/main/projects/2026/template/project3).
> Seções com `<...>` ou em citação ainda precisam ser preenchidas.
> Para trabalhar no código, leia [`src/README.md`](src/README.md).

## Slides

> Link para o PDF da apresentação (em `assets/slides/`).

## Demonstração Executável

> Link para notebook (Binder/Colab) e/ou página web com os resultados.
> Link para a **aplicação** que usa o grafo de conhecimento.

## Metodologia

> Diagrama com os estágios do pipeline e descrição de cada um.

Infraestrutura comum: todos os pipelines implementam a mesma interface (`src/kg/pipeline.py`) e produzem
tabelas de nós e arestas no mesmo esquema (`src/kg/schema.py`). O orquestrador `run.py` executa e avalia
todos do mesmo jeito (`src/kg/evaluate.py`), contra o gold v2 (`data/gold_v2/`).

### Confronto com Trabalho Anterior

> Comparação P1 × P2 × P3 a partir de `data/processed/evaluation/report.md`.

No P2, o P1 era avaliado de ponta a ponta e os modelos de ML recebiam as entidades do gold. No P3, todos os
pipelines são avaliados nas mesmas duas situações: só relações (entidades do gold) e ponta a ponta (só o texto).
Um baseline de regras (`baseline_regras`) roda nos mesmos textos e serve de piso.

## Trabalhos Estudados

> Referências da literatura e como influenciaram o projeto.

## Fonte de Dados Adicionais

**MACCROBAT2018**: Caufield, J. H. (2019). 200 relatos de caso do PubMed Central com entidades anotadas
por humanos (formato brat). Licença CC BY 4.0. [doi:10.6084/m9.figshare.9764942.v2](https://doi.org/10.6084/m9.figshare.9764942.v2)

Papel no projeto: conjunto de avaliação de entidades com anotação humana (o gold do MultiCaRe foi anotado
por LLM) e possível base de treino. Carregado por `kg.data.load_maccrobat()`.

> Outras fontes (ontologias etc.), se usadas.

## Modelo Lógico

> Imagem do modelo lógico em `assets/images/`.

Esquema proposto (`src/kg/schema.py`):

* **Nós:** `PATIENT`, `SYMPTOM`, `DIAGNOSIS`, `FINDING`, `PROCEDURE`, `MEDICATION`, `VALUE` (com `value`, `unit`, `frequency`)
* **Arestas:** `HAS_SYMPTOM`, `UNDERWENT_PROCEDURE`, `SUPPORTS`, `TREATED_BY`, `HAS_VALUE`

## Análises que podem ser realizadas

> Discussão das análises possíveis com o grafo.

## Ferramentas

> Panorama das ferramentas usadas.

## Resultados

> Resultados principais e imagens do grafo.

### Aplicação

> Descrição e capturas de tela da aplicação.

## Como Modelos de Linguagem foram Usados

> Tarefas em que os modelos de linguagem foram usados.

Observação de método:
- O gold de teste do P3 (`data/gold_v2/`, 11 casos) foi **anotado por um LLM (Claude, Anthropic)**
  seguindo as regras em `data/gold_v2/README.md` e **revisado por <nome>**.
- As anotações de treino (`data/train/`) vêm do P2 e foram feitas com apoio do Google Gemini 3.1 Pro.
- O MACCROBAT (anotação humana) entra como referência independente para entidades.

## Referências Bibliográficas

* Nievas Offidani, M. et al. (2025). An Open-Source Clinical Case Dataset for Medical Image Classification and Multimodal AI Applications. *Data*, 10(8), 123. https://doi.org/10.3390/DATA10080123
* Caufield, J. H. (2019). MACCROBAT2018. figshare. https://doi.org/10.6084/m9.figshare.9764942.v2
* Ji, S. et al. (2022). A Survey on Knowledge Graphs: Representation, Acquisition, and Applications. *IEEE TNNLS*, 33(2), 494–514. https://doi.org/10.1109/TNNLS.2021.3070843
