#!/usr/bin/env python3
"""fill_response_cache.py - Step 2 of the calibrated-learner revision: fill the response-cache grid.

Why this script exists
----------------------
The response cache (``outputs/checkpoints/r1r2_response_cache.pkl``) stores the tutor's
final, ethically-validated reply for each ``(learner_id, query_text, strategy)`` cell. It
was filled only for the cells the earlier runs happened to visit (2,993 of 13,860). The
calibrated E2/E4 re-runs and the intent-aware routing analysis will visit
cells the earlier runs never did, so this script generates every missing cell once. After
that, those experiments run fully offline and every routing policy sees the *same* reply
for the same cell (routing differences are not confounded by LLM sampling).

How each missing cell is filled (identical to ``run_r1r2_online._response_text``)
---------------------------------------------------------------------------------
1. The specialist/generalist agent for the cell's strategy answers the cell's query for
   the cell's learner profile (same prompt builder, model, temperature 0.7, max_tokens 512);
   empty replies are retried up to 6 times (``run_r1r2_online._respond_nonempty``).
2. The ``EthicalAgent`` validates the reply; if it is not approved and returns a non-empty
   revision, the revision is stored, otherwise the original reply is stored.
Nothing is estimated or synthesised: every stored text is a real model output produced by
the same pipeline as the existing entries.

Grid
----
90 population learners (``sample_population(30, seed=GLOBAL_SEED)`` - the same population
the cache was built on) x 22 queries (the R3 bank; the 10-query base bank is a subset) x
7 strategies. Base-bank cells are generated FIRST, so an interrupted run still completes the
grid the calibrated E2/E4 needs before moving on to the harder-tier queries.

Safety and resumability
-----------------------
* A one-time backup of the original cache is written before anything else
  (``r1r2_response_cache.pre_gapfill_backup.pkl``) and is never overwritten.
* Existing entries are never regenerated or modified - only missing cells are filled.
* The cache is saved atomically (temp file + rename) every ``--save-every`` new entries and
  on exit, including Ctrl-C; re-running the script simply continues from where it stopped.
* Cells that fail (after the pipeline's own retries) are logged and left empty; a re-run
  retries them. The run aborts early on a run of consecutive failures (e.g. an invalid key
  or exhausted credit), saving everything generated so far.

Usage (on your Mac, from this folder, after regenerating the OpenRouter key in .env)
-----------------------------------------------------------------------------------
    conda activate ai_env
    python fill_response_cache.py --dry-run          # counts + cost estimate, 0 API calls
    python fill_response_cache.py --limit 3 --show   # smoke test: 3 cells, prints them
    python fill_response_cache.py                    # full fill (resumable)
    python fill_response_cache.py --bank base        # only the 10-query base bank

Second reply set (language-model sampling variability)
-------------------------------------------------------
    python fill_response_cache.py --reply-set 2 --bank base

writes an INDEPENDENT second draw of every base-bank cell (90 x 10 x 7 = 6,300) to a
separate file ``r1r2_response_cache_rep2.pkl``, using the identical procedure (temperature
0.7, no API seed, so each draw is a fresh sample). Reply set 1 (the original cache) is never
read or modified by this mode. The offline runners take ``--reply-set`` to choose which set
to replay, so E2/E4 can be repeated under a different LLM sample path.
"""
from __future__ import annotations

import argparse
import os
import pickle
import shutil
import signal
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

# sen_pipeline resolves its output paths from the current working directory, so pin the
# working directory to this script's folder BEFORE importing it.
HERE = Path(__file__).resolve().parent
os.chdir(HERE)
sys.path.insert(0, str(HERE))

import run_r1r2_online as r1r2  # noqa: E402  (also loads .env into the environment)
import sen_pipeline as sp  # noqa: E402
import r3_saturation as r3  # noqa: E402
from r4_population import sample_population  # noqa: E402

CACHE_NAME = "r1r2_response_cache"
TOKENS_IN_PER_CELL, TOKENS_OUT_PER_CELL = 950, 720      # measured 2026-11-06, incl. retry overhead
PRICE_IN_PER_M, PRICE_OUT_PER_M = 0.05, 0.08             # USD, upper common OpenRouter rate
SECONDS_PER_CELL_SERIAL = 6.0                            # rough: two sequential LLM calls


def set_reply_set(n: int) -> None:
    """Point the module at reply set ``n`` (1 = original cache, k>1 = ``..._rep<k>``).

    Parameters
    ----------
    n : int
        Reply-set number.
    """
    global CACHE_NAME
    CACHE_NAME = "r1r2_response_cache" if n == 1 else f"r1r2_response_cache_rep{n}"


def cache_path() -> Path:
    """Return the on-disk path of the response-cache checkpoint.

    Returns
    -------
    Path
        ``outputs/checkpoints/r1r2_response_cache.pkl`` under this folder.
    """
    return sp.CHECKPOINT_DIR / f"{CACHE_NAME}.pkl"


def load_cache() -> dict:
    """Load the existing response cache.

    Returns
    -------
    dict
        ``{(learner_id, query_text, strategy_value): validated_text}``.

    Raises
    ------
    FileNotFoundError
        If reply set 1 does not exist (nothing to extend - stop rather than silently
        starting a new, unrelated cache). A missing reply set k>1 starts empty.
    """
    if CACHE_NAME != "r1r2_response_cache" and not cache_path().exists():
        return {}
    with open(cache_path(), "rb") as f:
        return pickle.load(f)["cache"]


def backup_once() -> Path:
    """Write a one-time backup of the original cache; never overwrite an existing backup.

    Returns
    -------
    Path
        Path of the backup file.
    """
    bak = sp.CHECKPOINT_DIR / f"{CACHE_NAME}.pre_gapfill_backup.pkl"
    if not cache_path().exists():
        print(f"New reply set - nothing to back up ({cache_path().name} will be created).")
        return bak
    if not bak.exists():
        shutil.copy2(cache_path(), bak)
        print(f"Backup of original cache written: {bak.name}")
    else:
        print(f"Backup already present (kept untouched): {bak.name}")
    return bak


def save_cache_atomic(cache: dict) -> None:
    """Save the cache atomically and record it in the checkpoint manifest.

    Writes to a temporary file in the same folder and renames it over the cache, so an
    interruption mid-write can never leave a truncated cache behind. The manifest entry
    mirrors what ``sen_pipeline.save_checkpoint`` records.

    Parameters
    ----------
    cache : dict
        The full response cache to persist.
    """
    target = cache_path()
    tmp = target.with_suffix(".pkl.tmp")
    with open(tmp, "wb") as f:
        pickle.dump({"cache": cache}, f)
    os.replace(tmp, target)
    try:
        from datetime import datetime, timezone
        manifest = sp._load_manifest()
        manifest[CACHE_NAME] = {"saved_at": datetime.now(timezone.utc).isoformat(),
                                "object_type": "dict", "label": f"{len(cache)} responses (gap-fill)",
                                "file_size_bytes": target.stat().st_size}
        sp._save_manifest(manifest)
    except Exception as exc:  # the manifest is bookkeeping only; never lose data over it
        print(f"    (manifest note: {type(exc).__name__}: {exc})")


def build_missing(cache: dict, bank: str) -> tuple[list[tuple], dict]:
    """List every missing grid cell, base-bank cells first.

    Parameters
    ----------
    cache : dict
        The current response cache.
    bank : {"full", "base"}
        ``"full"`` = all 22 R3 queries; ``"base"`` = the 10-query base bank only.

    Returns
    -------
    tuple[list[tuple], dict]
        (missing cells as ``(learner_id, query_text, TutoringStrategy)``, and a mapping
        ``learner_id -> LearnerProfile``).
    """
    population = sample_population(30, seed=sp.GLOBAL_SEED)
    profiles = {pl.learner_id: pl.profile for pl in population}
    base_q = [q for _, q in sp._SIMULATED_QUERY_BANK]
    extra_q = [q[1] for q in r3._R3_QUERY_BANK if q[1] not in base_q]
    query_order = base_q if bank == "base" else base_q + extra_q
    missing = [(lid, q, s) for q in query_order for lid in sorted(profiles)
               for s in sp.ACTION_SPACE if (lid, q, s.value) not in cache]
    return missing, profiles


def generate_cell(learner_id: int, query: str, strategy, profile) -> tuple[tuple, str]:
    """Generate one cell exactly as ``run_r1r2_online._response_text`` does.

    Parameters
    ----------
    learner_id : int
        Population learner id.
    query : str
        Query text.
    strategy : TutoringStrategy
        Routing strategy (selects the agent).
    profile : LearnerProfile
        That learner's sampled profile (drives the prompt and the validator).

    Returns
    -------
    tuple[tuple, str]
        (cache key, final validated text).

    Raises
    ------
    LLMQueryError
        If the tutor call fails after the pipeline's retries (the validator, by design,
        falls back to the original text on its own failures).
    """
    resp = r1r2._respond_nonempty(sp.get_agent_for_strategy(strategy), query, profile)
    val = sp.EthicalAgent().validate(resp, profile)
    text = val.final_text if (not val.approved and val.final_text and val.final_text.strip()) else resp.text
    return (learner_id, query, strategy.value), text


def main() -> None:
    """Parse arguments, report the scope, and fill the missing cells concurrently."""
    ap = argparse.ArgumentParser(description="Fill the missing (learner, query, strategy) response-cache cells.")
    ap.add_argument("--bank", choices=["full", "base"], default="full")
    ap.add_argument("--reply-set", type=int, default=1, help="1 = original cache; 2+ = independent extra draws")
    ap.add_argument("--workers", type=int, default=8, help="concurrent cells (each = 2 sequential API calls)")
    ap.add_argument("--limit", type=int, default=None, help="generate at most N cells (smoke test)")
    ap.add_argument("--save-every", type=int, default=50)
    ap.add_argument("--max-consecutive-failures", type=int, default=15)
    ap.add_argument("--dry-run", action="store_true", help="report counts and estimates; no API calls")
    ap.add_argument("--show", action="store_true", help="print each generated text (use with --limit)")
    args = ap.parse_args()

    set_reply_set(args.reply_set)
    sp.bootstrap(with_llm_client=not args.dry_run, verbose=False)
    cache = load_cache()
    missing, profiles = build_missing(cache, args.bank)
    todo = missing[: args.limit] if args.limit else missing
    n = len(todo)
    cost = n * (TOKENS_IN_PER_CELL * PRICE_IN_PER_M + TOKENS_OUT_PER_CELL * PRICE_OUT_PER_M) / 1e6
    hours = n * SECONDS_PER_CELL_SERIAL / max(1, args.workers) / 3600
    print(f"Reply set {args.reply_set} ({CACHE_NAME}.pkl): {len(cache)} entries | bank={args.bank} | missing cells: {len(missing)} | this run: {n}")
    print(f"Estimate: ~{2 * n} API calls, ~${cost:.2f}, ~{hours:.1f} h with {args.workers} workers "
          f"(model {sp.LLM_CONFIG.model}, T={sp.LLM_CONFIG.temperature})")
    if args.dry_run or n == 0:
        return
    key = os.environ.get("OPENROUTER_API_KEY", "")
    if not key or key.startswith("your") or len(key) < 20:
        sys.exit("OPENROUTER_API_KEY missing or placeholder in .env - set the regenerated key first.")

    backup_once()
    done = failed = consec_fail = since_save = 0
    t0 = time.time()
    stop = False

    def _sigint(_sig, _frm):
        nonlocal stop
        stop = True
        print("\nInterrupt received - finishing in-flight cells, then saving ...")
    signal.signal(signal.SIGINT, _sigint)

    pool = ThreadPoolExecutor(max_workers=args.workers)
    try:
        it = iter(todo)
        inflight = {}
        for _ in range(args.workers * 2):            # keep a bounded queue so Ctrl-C is quick
            cell = next(it, None)
            if cell is None:
                break
            inflight[pool.submit(generate_cell, *cell, profiles[cell[0]])] = cell
        while inflight:
            fut = next(as_completed(list(inflight)))
            cell = inflight.pop(fut)
            try:
                k, text = fut.result()
                cache[k] = text                       # main thread only: no shared-state races
                done += 1; since_save += 1; consec_fail = 0
                if args.show:
                    print(f"\n--- learner {k[0]} | {k[2]} | {k[1]}\n{text}\n")
            except Exception as exc:
                failed += 1; consec_fail += 1
                print(f"    FAILED learner {cell[0]} | {cell[2].value} | {cell[1][:40]!r}: "
                      f"{type(exc).__name__}: {str(exc)[:160]}")
                if consec_fail >= args.max_consecutive_failures:
                    print(f"Aborting: {consec_fail} consecutive failures (check key / credit / network).")
                    stop = True
            if since_save >= args.save_every:
                save_cache_atomic(cache); since_save = 0
                rate = done / max(1e-9, time.time() - t0)
                left = (n - done - failed) / max(rate, 1e-9) / 3600
                print(f"    saved | {done}/{n} done, {failed} failed | {rate * 3600:.0f} cells/h | ~{left:.1f} h left")
            if not stop:
                nxt = next(it, None)
                if nxt is not None:
                    inflight[pool.submit(generate_cell, *nxt, profiles[nxt[0]])] = nxt
    finally:
        pool.shutdown(wait=True)
        save_cache_atomic(cache)
        remaining = len(build_missing(cache, args.bank)[0])
        print(f"\nSaved cache: {len(cache)} entries. This run: {done} generated, {failed} failed, "
              f"{(time.time() - t0) / 60:.1f} min. Still missing ({args.bank} bank): {remaining}.")
        if remaining:
            print("Re-run the same command to continue / retry failures.")


if __name__ == "__main__":
    main()
