# AI Review Queue

A student buys three items for 15, 16 and 15 tokens. Only purchases **over** 15 need a receipt. Asked how many receipts are required, Gemma answered **3** with a short prompt and **2** when asked to cite the rule. The correct answer is **1**.

That question, `grants-2`, came first in the review queue. This project tests whether a small classifier can help someone who only has time to check a few answers.

## Review the first five

With Python 3.12 in a virtual environment, run

```sh
python -m pip install -r requirements.txt
python triage.py --budget 0.20 --queue queue.csv --blind
```

Open `queue.csv` and check the five rows marked `review_first`. Compare `answer` with the numbered rules. The `plain` column shows the other prompt's answer. Leave off `--blind` to include the answer key, supporting rule numbers and error labels. The CSV always contains the full ranked test set.

The [recorded responses](data/responses.json) are included. Replaying the experiment needs no model download or API key.

## What the reviewer catches

The first five reviews caught **3 of 7 errors**. Picking five answers at random would catch 1.4 errors on average. This comparison covers only 25 test questions from fictional student handbooks.

| Set | Questions | Reviewed | Errors found | Errors missed | Random expectation |
| --- | ---: | ---: | ---: | ---: | ---: |
| Validation | 10 | 2 | 2 | 1 | 0.6 |
| Test | 25 | 5 | 3 | 4 | 1.4 |

One miss was `grants-3`. Both prompts said the difference between the 120-token team grant and the 80-token individual grant was 60. Agreement hid a subtraction error. The queue put it in 17th place.

### Did citations help?

On the test questions the plain prompt made six mistakes. The second prompt asked for citations, mentioned exceptions and explicitly allowed `NONE` for missing information. It fixed one answer and introduced two errors. Five answers were wrong both times. Several instructions changed together, so this run cannot isolate the effect of citations.

## How ranking works

Each of the [15 handbooks](data/handbooks.json) has two rules and five questions. Eight entire handbooks go to training, two to validation and five to testing. The answer key stays out of the prompts.

A logistic regression model learns from 40 training answers. It uses disagreement, abstention, citation problems, numbers in the cited text and words that suggest exceptions or arithmetic. A calculation can produce a number absent from the text, so that signal alone cannot establish an error. Scores set the order of review. Ties go to the lower question ID.

The target is a wrong final answer under the second prompt. A correct number with a bad citation still counts as a correct answer. Random expectation is the review budget multiplied by the error rate.

## Collect another run

Start [Ollama](https://ollama.com/) locally, then run

```sh
ollama pull gemma3:4b
python generate.py --model gemma3:4b --out data/fresh.json
python triage.py --responses data/fresh.json
```

[Both prompts](generate.py) run once per handbook. Repeating the command resumes completed batches if their inputs match. Use a new output path after changing a prompt, a handbook or the model. The original run stays in `data/responses.json`.

Run `python -m unittest -v` to check the scoring, CSV export and checkpoint logic without starting Ollama.
