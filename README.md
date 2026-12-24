# AI Review Queue

Which five answers would you review first if you only had time to check twenty percent of a batch? This Python experiment trains logistic regression to rank numerical answers from a local language model by their risk of being wrong.

## Try it

Use Python 3.12 in a virtual environment. The included model responses let you reproduce the experiment on a CPU.

```sh
python -m pip install -r requirements.txt
python triage.py --budget 0.20 --queue queue.csv
python -m unittest -v
```

Open the CSV and read from the top. Each row includes both model answers, the grounded prompt's citations, the handbook text, and a reference answer for scoring.

## Experiment

Fifteen fictional student handbooks cover borrowing, grants, transport and other campus activities. Each contains two rules and five questions. The answers include quantities, exceptions, arithmetic, and missing information. The authored key uses `NONE` when a handbook leaves the answer unspecified.

For each handbook, Gemma 3 4B answered the same five questions under two prompts. One asks for a short answer. The second requires source citations and allows abstention. Source rules and questions are sent to the model. The reference answer stays in the evaluation code. The target is an incorrect final answer from the second prompt. Citation correctness is a separate issue.

Eight whole handbooks form the training split (40 answers), two the validation split (10), and five the test split (25). The score combines disagreement, abstention, citation coverage, numerical evidence, exceptions and calculation cues. It is a ranking score. For the random comparison, the expected number of errors found equals review slots times the fraction of answers containing errors.

| Split | Reviewed | Errors present | Caught | Missed | Expected from random review |
| --- | ---: | ---: | ---: | ---: | ---: |
| Validation | 2 / 10 | 3 | 2 | 1 | 0.6 |
| Test | 5 / 25 | 7 | 3 | 4 | 1.4 |

The test queue achieved 60% precision and 43% recall at that budget. The plain prompt made 6 answer errors on the same 25 questions and the grounded prompt made 7. These small samples describe this run only.

## Three failure modes

1. **Handbook leakage.** A handbook belongs to a single split. A test checks that a duplicated handbook ID is rejected and that the ranker can order candidates with their labels removed.
2. **Agreement on a wrong number.** The ranker receives citation validity and numerical evidence even when both prompts agree. Calculated answers may be absent from a correct citation. This feature is evidence for review, and four test errors still escaped the queue.
3. **Misleading overall accuracy.** The report always includes review budget, missed errors, precision, recall and the expected random result. Correct-answer ranking uses no reference labels at inference.

The corpus is synthetic, in English, and limited to short numerical answers. A held-out set of independently collected handbooks would be needed to estimate deployment performance.

## Re-run local inference

Install Ollama, download `gemma3:4b` and start its local service. Generate to a new file to keep the published run available for comparison.

```sh
ollama pull gemma3:4b
python generate.py --model gemma3:4b --out data/fresh.json
python triage.py --responses data/fresh.json
```

The generator checkpoints each handbook/prompt pair. Use the same model and prompt definitions when resuming an interrupted run. GitHub Actions runs the tests and evaluates the cached responses on pushes and pull requests.
