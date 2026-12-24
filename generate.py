"""Collect paired answers from Ollama, one handbook at a time."""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import Request, urlopen

DATA = Path(__file__).resolve().parent / "data"
PROMPTS = {
    "plain": (
        "Answer from the handbook. Give your best short numerical answer. "
        "You may cite the rule."
    ),
    "grounded": (
        "Use only the numbered rules. Apply exceptions and calculations. "
        "If information is missing use NONE. Cite the supporting rule numbers "
        "in the sources field."
    ),
}


def request_body(book, prompt, model):
    rules = "\n".join(f"[{i}] {rule}" for i, rule in enumerate(book["rules"], 1))
    questions = "\n".join(f"{i}. {case[0]}" for i, case in enumerate(book["cases"], 1))
    instruction = (
        f"{PROMPTS[prompt]}\nRules:\n{rules}\nQuestions:\n{questions}\n"
        f"Return a JSON object keyed by question number 1 through {len(book['cases'])}. "
        'Each value is an object with "answer" (number or NONE, as a string) and '
        '"sources" (array of rule numbers or empty). No prose.'
    )
    return {
        "model": model,
        "prompt": instruction,
        "stream": False,
        "format": "json",
        "options": {"temperature": 0, "seed": 7, "num_predict": 500, "num_ctx": 2048},
    }


def request_id(payload):
    return sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def ask_ollama(payload):
    request = Request(
        "http://127.0.0.1:11434/api/generate",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urlopen(request, timeout=600) as response:
        result = json.load(response)
    return {
        "model": result["model"],
        "answers": json.loads(result["response"]),
        "request_id": request_id(payload),
    }


def check_answers(answers, count, key):
    if not isinstance(answers, dict):
        raise ValueError(f"Expected numbered answers for {key}")
    for n in range(1, count + 1):
        item = answers.get(str(n))
        if not isinstance(item, dict) or "answer" not in item:
            raise ValueError(f"Missing answer for {key}, question {n}")


def save_checkpoint(path, cache):
    # A stopped run should leave the previous complete batch readable.
    with NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", delete=False) as out:
        temp = Path(out.name)
        json.dump(cache, out, indent=2)
        out.write("\n")
    try:
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def collect(books, model, path):
    if path.exists() and any(path.samefile(DATA / name) for name in ("handbooks.json", "responses.json")):
        raise ValueError("Choose a new JSON file to preserve the published experiment.")
    cache = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    pending = []
    for book in books:
        for prompt in PROMPTS:
            key = f"{book['id']}/{prompt}"
            payload = request_body(book, prompt, model)
            count = len(book["cases"])
            if key not in cache:
                pending.append((key, payload, count))
                continue
            if cache[key].get("request_id") != request_id(payload):
                raise ValueError(f"Cannot reuse {key}. Use a new --out file for this run.")
            check_answers(cache[key].get("answers"), count, key)

    for key, payload, count in pending:
        result = ask_ollama(payload)
        check_answers(result["answers"], count, key)
        cache[key] = result
        save_checkpoint(path, cache)
        print(f"Saved {key}", flush=True)
    if not pending:
        print(f"All {len(cache)} batches are already in {path}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="gemma3:4b")
    parser.add_argument("--out", type=Path, default=DATA / "fresh.json")
    args = parser.parse_args()
    books = json.loads((DATA / "handbooks.json").read_text(encoding="utf-8"))
    try:
        collect(books, args.model, args.out)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
