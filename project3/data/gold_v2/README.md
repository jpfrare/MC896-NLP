# Gold v2

Conjunto de teste do Projeto 3: 11 casos do MultiCaRe com **todas** as entidades e **todas** as relações
anotadas. São 510 entidades e 473 relações. A anotação foi feita por um LLM (Claude, Anthropic) seguindo as
regras abaixo e revisada por uma pessoa do grupo (campos `annotator` e `reviewer` de cada caso).

## Por que existe

O gold do P2 tinha viés de tipos (um baseline que só olha os tipos tirava Macro-F1 0,99), não era exaustivo e
não teve revisão humana. No gold v2 o mesmo baseline tira 0,73, e os pares sem relação (`NO_RELATION`) saem de
todo par de entidades na mesma frase sem relação anotada.

## Arquivos

- `splits.csv`: divisão por artigo dos 56 casos: `train` (12, anotados no P2, em `data/train/`),
  `test` (11, este gold) e `dev` (33, livres para desenvolvimento).
- `cases/<case_id>.json`: um caso de teste por arquivo.

```json
{
  "case_id": "PMC3859158_01", "split": "test", "status": "revisado",
  "annotator": "Claude (LLM)", "reviewer": "...",
  "text": "...",
  "entities": [{"id": "T2", "type": "SYMPTOM", "text": "vague epigastric pain", "occ": 1}],
  "relations": [{"source": "T1", "target": "T2", "type": "HAS_SYMPTOM"}]
}
```

`occ` indica qual ocorrência do texto no caso é a entidade (1 = primeira). VALUEs também têm `value`, `unit` e `frequency`.

## Regras usadas na anotação

- Entidades negadas ("no fever", "denied chest pain") não são anotadas.
- Exame e valor são entidades separadas ligadas por `HAS_VALUE`; o mesmo vale para medicamento e dose.
- VALUE exige unidade. Durações, idades e datas não são VALUE.
- Um PATIENT por caso. Relações com PATIENT podem cruzar frases.
- Só relações explícitas no texto, no máximo uma por par de entidades.

## Limitações

- Relações com PATIENT quase não geram negativos (os negativos são só da mesma frase), então `HAS_SYMPTOM` e
  `UNDERWENT_PROCEDURE` são fáceis. `SUPPORTS`, `TREATED_BY` e `HAS_VALUE` são as que distinguem os modelos.
- A divisão de frases é por regra simples (pontuação).
- O "determinismo por tipos" do relatório conta os `NO_RELATION`, então fica alto mesmo sem viés; a comparação
  que importa é o Macro-F1 do `baseline_tipos`.
