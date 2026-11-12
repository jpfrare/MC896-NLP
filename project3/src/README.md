# Projeto 3: como trabalhar no código

Cada pessoa escreve um pipeline em `src/pipelines/`. O `run.py` roda, valida, avalia e compara todos do mesmo jeito.
Você só precisa de dois arquivos: o seu pipeline e o `run.py`.

## Instalação (Python 3.12 + [uv](https://docs.astral.sh/uv/))

```fish
cd project3
uv venv --python 3.12
source .venv/bin/activate.fish
uv pip install -r requirements.txt
python run.py --list
```

## Rodando

```fish
python run.py                                    # todos os pipelines (só relações + ponta a ponta)
python run.py --pipelines baseline_regras        # só um
python run.py --eval relations end2end maccrobat --maccrobat-docs 50
python run.py --graph                            # também gera o grafo dos 56 casos
```

Saídas: `data/processed/evaluation/report.md` (relatório), `results.json` (números),
`data/processed/graphs/<pipeline>/{nodes,edges}.csv` (grafos) e `assets/images/evaluation/*.png`.

## Criando o seu pipeline

1. Copie `src/pipelines/_template.py` para `src/pipelines/<seu_nome>.py`.
2. Mude `name` e `description`.
3. Implemente `extract(case_id, text)`, que devolve `(nodes, edges)` no formato abaixo.
4. `classify_relations(pairs)` é opcional: apague se não for usar.
5. Rode `python run.py --pipelines <seu_nome>`. Saída fora do formato aparece no terminal e no relatório.
6. Acrescente suas dependências no `requirements.txt`.

Treine só com `data.load_train_pairs()`, casos do split `dev` (`data/gold_v2/splits.csv`) ou `data.load_maccrobat()`.
**Nunca** use os casos de teste do gold v2.

## O contrato (`src/kg/schema.py`)

Tipos de nó: `PATIENT`, `SYMPTOM`, `DIAGNOSIS`, `FINDING`, `PROCEDURE`, `MEDICATION`, `VALUE`

| Relação | De → Para |
|---|---|
| `HAS_SYMPTOM` | PATIENT → SYMPTOM/DIAGNOSIS/FINDING |
| `UNDERWENT_PROCEDURE` | PATIENT → PROCEDURE |
| `SUPPORTS` | PROCEDURE/FINDING → FINDING/DIAGNOSIS |
| `TREATED_BY` | PATIENT/DIAGNOSIS/SYMPTOM → PROCEDURE/MEDICATION |
| `HAS_VALUE` | PROCEDURE/FINDING/MEDICATION/SYMPTOM → VALUE |

`NO_RELATION` e `NOT_ENTITY` são só para treino; nunca na saída de `extract()`.

**nodes**: obrigatórias `node_id`, `type`, `text`; opcionais `norm`, `cui`, `start`, `end`, `value`, `unit`, `frequency`, `score`.
**edges**: obrigatórias `source_id`, `target_id`, `relation`; opcionais `evidence`, `score`.
O `case_id` é preenchido pelo orquestrador.

## As três avaliações

1. **Só relações**: o pipeline recebe os pares de entidades do gold (com `NO_RELATION`) e classifica a relação.
2. **Ponta a ponta**: o pipeline recebe só o texto dos 11 casos de teste; nós e arestas são casados com o gold.
3. **MACCROBAT**: entidades contra anotação humana. Se o modelo foi treinado nele, o número é otimista.

Duas menções casam se `|A∩B| / min(|A|,|B|) ≥ 0,5` nas palavras. Todos os números têm IC 95% por bootstrap.

## Pipelines de referência

| Pipeline | O quê | Macro-F1 (só relações) |
|---|---|---:|
| `baseline_regras` | regex + léxico, sem modelo (piso) | 0,272 |
| `baseline_tipos` | só os tipos, sem ler o texto | 0,728 |
| `p2_regressao_logistica` | regressão logística do P2 (código original de `project2/`) | 0,659 |

Ponta a ponta, o `baseline_regras` tem recall de entidades 0,222 e de arestas 0,106. A meta é superar essas linhas.

## Estrutura

| Arquivo | O quê |
|---|---|
| `run.py` | orquestrador |
| `src/kg/schema.py` | contrato: tipos, colunas, validação |
| `src/kg/pipeline.py` | interface `Pipeline` e registro automático |
| `src/kg/data.py` | caminhos, MultiCaRe, treino do P2, MACCROBAT, gold v2 (ver `data/gold_v2/README.md`) |
| `src/kg/evaluate.py` | avaliações e relatório |
| `src/pipelines/` | os pipelines (`_template.py` é o modelo) |
| `src/app/` | aplicação (a definir) |
