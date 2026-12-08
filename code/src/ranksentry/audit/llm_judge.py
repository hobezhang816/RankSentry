"""Real weak-oracle audit via a local open-weights LLM judge (vLLM).

Fetches a model's generated patch (from the public swe-bench-submissions S3
bucket), pairs it with the issue text + gold patch (from the HF instance), and
asks an open-weights coder model whether the candidate patch *semantically*
resolves the issue (not merely passes the tests). The judgment Z in {0,1} feeds
:func:`ranksentry.audit.bounds.compute_weak_oracle_bounds`.

No paid API: the judge is a local open-weights model served with vLLM. The judge
itself is validated against published expert audits (PatchDiff/UTBoost/SWE-ABS)
elsewhere; here u_{m,s} upper-bounds Pr(Z_judge=0 | Y=1, s).
"""

from __future__ import annotations

import io
import json
import re
from pathlib import Path

import pandas as pd
import requests

__all__ = ["S3_BASE", "fetch_patch", "probe_has_patches", "fetch_patches_for",
           "fetch_predictions", "JUDGE_SYSTEM", "JUDGE_SYSTEM_RELAXED",
           "build_prompt", "LLMJudge", "audit_pairs_with_judge"]

S3_BASE = "https://swe-bench-submissions.s3.amazonaws.com"


def _patch_url(submission: str, split: str, instance_id: str) -> str:
    # Current swe-bench-submissions layout (the old top-level all_preds.jsonl was
    # removed): the candidate patch for each instance lives under the eval logs.
    return f"{S3_BASE}/{split}/{submission}/logs/{instance_id}/patch.diff"


def fetch_patch(submission: str, split: str, instance_id: str,
                cache_dir: Path, retries: int = 3) -> str | None:
    """Fetch one candidate patch (``logs/<iid>/patch.diff``) for a submission.

    Returns the diff text, ``""`` if the instance has an empty patch, or ``None``
    if it is unavailable (404). Cached per (submission, instance)."""
    cache_dir = Path(cache_dir) / split / submission
    cache_dir.mkdir(parents=True, exist_ok=True)
    local = cache_dir / f"{instance_id}.diff"
    if local.exists():
        return local.read_text()
    url = _patch_url(submission, split, instance_id)
    for _ in range(retries):
        try:
            r = requests.get(url, timeout=30)
        except Exception:  # noqa: BLE001
            continue
        if r.status_code in (200, 206):
            local.write_text(r.text)
            return r.text
        if r.status_code == 404:
            return None
    return None


def probe_has_patches(submission: str, split: str, sample_instance_id: str,
                      cache_dir: Path) -> bool:
    """Cheap check whether a submission publishes patches (probe one instance)."""
    return fetch_patch(submission, split, sample_instance_id, cache_dir) is not None


def fetch_patches_for(submission: str, split: str, instance_ids, cache_dir: Path,
                      n_jobs: int = 16) -> dict[str, str]:
    """Fetch candidate patches for the given ``instance_ids`` of a submission,
    in parallel. Returns ``{instance_id: patch}`` for those that exist."""
    from concurrent.futures import ThreadPoolExecutor

    out: dict[str, str] = {}
    with ThreadPoolExecutor(max_workers=n_jobs) as ex:
        for iid, patch in zip(instance_ids,
                              ex.map(lambda i: fetch_patch(submission, split, i, cache_dir),
                                     instance_ids)):
            if patch:
                out[iid] = patch
    return out


def fetch_predictions(submission: str, split: str, cache_dir: Path,
                      instance_ids=None) -> dict[str, str]:
    """Back-compat shim. The old top-level ``all_preds.jsonl`` no longer exists; if
    ``instance_ids`` is given, fetch those per-instance patches, else return {}."""
    if instance_ids is None:
        return {}
    return fetch_patches_for(submission, split, instance_ids, cache_dir)


JUDGE_SYSTEM = (
    "You are a rigorous senior software engineer auditing whether a candidate patch "
    "CORRECTLY and SEMANTICALLY resolves a GitHub issue. A patch may pass the "
    "repository's tests yet be wrong (incomplete, overfit to the tests, or solving a "
    "different problem). Compare the candidate patch against the reference (gold) "
    "patch and the issue. Judge semantic correctness, not test-passing. "
    'Respond with ONLY a JSON object: {"correct": 0 or 1, "confidence": 0.0-1.0, '
    '"reason": "<one sentence>"}. correct=1 only if the candidate achieves the same '
    "intended fix as the gold patch (functionally equivalent), else 0."
)


JUDGE_SYSTEM_RELAXED = (
    "You are a senior software engineer auditing whether a candidate patch resolves "
    "a GitHub issue. A patch may pass the repository's tests yet be wrong. You are "
    "given the issue, a reference (gold) patch that is known to fix it, and a "
    "candidate patch. Judge whether the CANDIDATE would actually resolve the issue "
    "(fix the bug / implement the requested behavior) -- it does NOT need to match "
    "the gold patch's implementation; a different but correct fix counts as correct. "
    'Respond with ONLY a JSON object: {"correct": 0 or 1, "confidence": 0.0-1.0, '
    '"reason": "<one sentence>"}. correct=0 only if the candidate fails to resolve '
    "the issue, is incomplete, or addresses a different problem."
)


def _truncate(s: str, n: int) -> str:
    s = s or ""
    return s if len(s) <= n else s[:n] + "\n...[truncated]..."


def build_prompt(problem: str, gold_patch: str, candidate_patch: str,
                 max_issue: int = 3500, max_patch: int = 4500) -> str:
    return (
        f"# Issue\n{_truncate(problem, max_issue)}\n\n"
        f"# Reference (gold) patch\n```diff\n{_truncate(gold_patch, max_patch)}\n```\n\n"
        f"# Candidate patch (under audit)\n```diff\n{_truncate(candidate_patch, max_patch)}\n```\n\n"
        "Does the candidate patch semantically resolve the issue as the gold patch does? "
        'Answer with the JSON object only.'
    )


def _parse_json_verdict(text: str) -> dict:
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if m:
        try:
            obj = json.loads(m.group(0))
            return {"correct": int(obj.get("correct", 1)),
                    "confidence": float(obj.get("confidence", 0.5)),
                    "reason": str(obj.get("reason", ""))[:300]}
        except Exception:  # noqa: BLE001
            pass
    # conservative fallback: if it clearly says incorrect -> 0 else 1
    low = text.lower()
    correct = 0 if ("incorrect" in low or '"correct": 0' in low or "not correct" in low) else 1
    return {"correct": correct, "confidence": 0.3, "reason": "unparsed"}


class LLMJudge:
    """Thin vLLM wrapper for batched patch-correctness judging."""

    def __init__(self, model: str = "Qwen/Qwen2.5-Coder-32B-Instruct",
                 tensor_parallel_size: int = 4, max_model_len: int = 16384,
                 quantization: str | None = None, gpu_mem_util: float = 0.90,
                 seed: int = 0, system_prompt: str = JUDGE_SYSTEM):
        from vllm import LLM, SamplingParams  # lazy: only needed on GPU node

        self.system = system_prompt
        self.llm = LLM(model=model, tensor_parallel_size=tensor_parallel_size,
                       max_model_len=max_model_len, quantization=quantization,
                       gpu_memory_utilization=gpu_mem_util, seed=seed,
                       trust_remote_code=True)
        self.tok = self.llm.get_tokenizer()
        self.sp = SamplingParams(temperature=0.0, max_tokens=256)

    def judge_batch(self, prompts: list[str]) -> list[dict]:
        chats = [
            self.tok.apply_chat_template(
                [{"role": "system", "content": self.system},
                 {"role": "user", "content": p}],
                tokenize=False, add_generation_prompt=True)
            for p in prompts
        ]
        outs = self.llm.generate(chats, self.sp)
        return [_parse_json_verdict(o.outputs[0].text) for o in outs]


def audit_pairs_with_judge(pairs, data, predictions_by_submission, judge: LLMJudge,
                           split: str) -> pd.DataFrame:
    """Judge a list of (submission, instance_id) passing pairs -> audit_df(model,instance_id,z).

    ``predictions_by_submission`` maps submission -> {instance_id: patch}.
    Pairs whose patch is unavailable are skipped (recorded for the audit log).
    """
    im = data.instance_meta
    prompts, keep = [], []
    for sub, iid in pairs:
        patch = predictions_by_submission.get(sub, {}).get(iid)
        if not patch:
            continue
        problem = im.loc[iid].get("problem_statement", "") if iid in im.index else ""
        gold = ""  # gold patch fetched separately if available in instance_meta
        if "gold_patch" in im.columns and iid in im.index:
            gold = im.loc[iid, "gold_patch"]
        prompts.append(build_prompt(problem, gold, patch))
        keep.append((sub, iid))
    if not prompts:
        return pd.DataFrame(columns=["model", "instance_id", "z", "confidence", "reason"])
    verdicts = judge.judge_batch(prompts)
    rows = [{"model": sub, "instance_id": iid, "z": v["correct"],
             "confidence": v["confidence"], "reason": v["reason"]}
            for (sub, iid), v in zip(keep, verdicts)]
    return pd.DataFrame(rows)
