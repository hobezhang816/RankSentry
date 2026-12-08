"""IFEval weak-oracle scoring: run the OFFICIAL Google instruction-following verifier on
each model's responses -> per-instruction strict-follow, then per-(model,prompt) Y (all
instructions satisfied). This is the WEAK ORACLE: a deterministic program that checks
*form* (>=300 words, no commas, 3 highlights) and can be fooled by form-satisfying-but-
semantically-empty answers -- the false positives the 72B audit (run_ifeval_audit.py)
later detects -> u^+.

Writes ifeval/scored/<model>.parquet (key, follow, per-instruction list) for every gen.
"""
from __future__ import annotations

import sys

import pandas as pd

from ranksentry.data.loaders import DATA_STORE

# Google's verifier package must live at ranksentry/ifeval_lib/instruction_following_eval/
# (a checkout of google-research/instruction_following_eval, keeping its package name).
sys.path.insert(0, "ranksentry/ifeval_lib")
import nltk  # noqa: E402
for _pk in ("punkt", "punkt_tab"):
    try:
        nltk.download(_pk, quiet=True)
    except Exception:
        pass
from instruction_following_eval import instructions_registry as R  # noqa: E402

DS = DATA_STORE / "ifeval"
GEN = DS / "gen"
SCORED = DS / "scored"; SCORED.mkdir(parents=True, exist_ok=True)


def check_one(prompt, iid_list, kwargs_list, response):
    """Official strict check: every listed instruction must be satisfied."""
    res = []
    for iid, kw in zip(iid_list, kwargs_list):
        cls = R.INSTRUCTION_DICT[iid]
        inst = cls(iid)
        kw = {k: v for k, v in kw.items() if v is not None}
        # parquet stores ints as floats; the official verifier indexes lists with some
        # of these (e.g. nth_paragraph) and requires real ints.
        for k in ("num_highlights", "num_words", "num_placeholders", "num_bullets",
                  "num_sections", "num_paragraphs", "num_sentences", "nth_paragraph",
                  "frequency", "let_frequency", "capital_frequency"):
            if k in kw and isinstance(kw[k], float):
                kw[k] = int(kw[k])
        try:
            inst.build_description(**kw)
        except Exception:
            inst.build_description()
        try:
            args = inst.get_instruction_args()
            if args and "prompt" in args:
                inst.build_description(prompt=prompt)
        except Exception:
            pass
        ok = bool(response.strip()) and bool(inst.check_following(response))
        res.append(ok)
    return res


def main():
    gens = sorted(GEN.glob("*.parquet"))
    for g in gens:
        name = g.stem
        d = pd.read_parquet(g)
        rows = []
        for _, r in d.iterrows():
            res = check_one(r["prompt"], list(r["instruction_id_list"]),
                            list(r["kwargs"]), r["response"])
            rows.append({"key": int(r["key"]), "follow": int(all(res)),
                         "n_inst": len(res), "per_inst": res})
        sdf = pd.DataFrame(rows)
        sdf.to_parquet(SCORED / f"{name}.parquet")
        print(f"[ifeval-score] {name:28s} prompt-level strict-follow = {sdf['follow'].mean():.3f} "
              f"(n={len(sdf)})", flush=True)


if __name__ == "__main__":
    main()
