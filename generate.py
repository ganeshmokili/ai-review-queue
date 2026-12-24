"""Generate paired answers with a free model served by local Ollama."""
import argparse
import json
from pathlib import Path
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parent
PROMPTS = {
    "plain": "Answer from the handbook. Give your best short numerical answer. You may cite the rule.",
    "grounded": "Use only the numbered rules. Apply exceptions and calculations. If information is missing use NONE. Cite the supporting rule numbers in the sources field.",
}


def generate(book, prompt, model):
    rules = "\n".join(f"[{i}] {rule}" for i, rule in enumerate(book["rules"], 1))
    questions = "\n".join(f"{i}. {case[0]}" for i, case in enumerate(book["cases"], 1))
    instruction = (f"{PROMPTS[prompt]}\nRules:\n{rules}\nQuestions:\n{questions}\n"
                   'Return a JSON object keyed by question number 1 through 5. Each value is '
                   'an object with "answer" (number or NONE, as a string) and "sources" '
                   '(array of rule numbers or empty). No prose.')
    payload = {"model": model, "prompt": instruction, "stream": False, "format": "json",
               "options": {"temperature": 0, "seed": 7, "num_predict": 500, "num_ctx": 2048}}
    req = Request("http://127.0.0.1:11434/api/generate", data=json.dumps(payload).encode(),
                  headers={"Content-Type": "application/json"})
    with urlopen(req, timeout=600) as response:
        result = json.load(response)
    parsed = json.loads(result["response"])
    if not isinstance(parsed, dict) or not all(isinstance(parsed.get(str(i)), dict)
             and "answer" in parsed[str(i)] for i in range(1, len(book["cases"]) + 1)):
        raise ValueError(f"Unexpected response for {book['id']}/{prompt}: {parsed}")
    return {"model": result["model"], "answers": parsed}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="gemma3:4b")
    parser.add_argument("--out", type=Path, default=ROOT / "data" / "responses.json")
    args = parser.parse_args()
    books = json.loads((ROOT / "data" / "handbooks.json").read_text(encoding="utf8"))
    cache = json.loads(args.out.read_text(encoding="utf8")) if args.out.exists() else {}
    for book in books:
        for prompt in PROMPTS:
            key = f"{book['id']}/{prompt}"
            if key in cache:
                if cache[key]["model"] != args.model:
                    raise ValueError("Choose a fresh output file when switching model.")
                continue
            cache[key] = generate(book, prompt, args.model)
            tmp = args.out.with_suffix(".tmp")
            tmp.write_text(json.dumps(cache, indent=2) + "\n", encoding="utf8")
            tmp.replace(args.out)
            print(f"Saved {key}", flush=True)


if __name__ == "__main__":
    main()
