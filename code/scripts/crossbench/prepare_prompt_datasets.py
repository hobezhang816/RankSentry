"""Download prompt data for IFEval, AIME or GPQA from Hugging Face."""

import argparse

import pandas as pd
from huggingface_hub import hf_hub_download

from ranksentry.data.loaders import DATA_STORE

SOURCES = {
    "ifeval": ("google/IFEval", "966cd89545d6b6acfd7638bc708b98261ca58e84",
               "ifeval_input_data.jsonl", "ifeval/ifeval.parquet"),
    "aime": ("di-zhang-fdu/AIME_1983_2024", "3e2cc86390666c5c756622afc0eeb9e6194496bc",
             "AIME_Dataset_1983_2024.csv", "reasoning/aime_1983_2024.parquet"),
    "gpqa": ("Idavidrein/gpqa", "83022cefff930aea54f654c0b282e74b9eeda5c6",
             "gpqa_diamond.csv", "reasoning/gpqa_diamond.parquet"),
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("benchmark", choices=SOURCES)
    args = parser.parse_args()
    repo_id, revision, filename, relative_output = SOURCES[args.benchmark]
    source = hf_hub_download(repo_id, filename, revision=revision, repo_type="dataset")
    if args.benchmark == "ifeval":
        frame = pd.read_json(source, lines=True)
    else:
        frame = pd.read_csv(source, dtype={"Answer": str})

    output = DATA_STORE / relative_output
    output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(output, index=False)
    print(f"[{args.benchmark}] {len(frame)} prompts -> {output}")


if __name__ == "__main__":
    main()
