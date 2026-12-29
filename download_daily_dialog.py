"""Optional helper: download DailyDialog and export adjacent turns as JSONL."""
import json
from pathlib import Path
from datasets import load_dataset


def main():
    dataset = load_dataset("daily_dialog")
    output = Path("data/daily_dialog.jsonl")
    output.parent.mkdir(exist_ok=True)
    count = 0
    with output.open("w", encoding="utf-8") as f:
        for split in dataset:
            for row in dataset[split]:
                turns = row.get("dialog", [])
                for i in range(len(turns) - 1):
                    prompt, response = turns[i].strip(), turns[i + 1].strip()
                    if prompt and response:
                        f.write(json.dumps(
                            {"prompt": prompt, "response": response},
                            ensure_ascii=False
                        ) + "\n")
                        count += 1
    print(f"Wrote {count} prompt-response pairs to {output}")


if __name__ == "__main__":
    main()
