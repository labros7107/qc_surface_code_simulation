"""Logical error rate per merge-parity observable vs sub-patch distance, for the repeater
circuit family circuits/unrotated_z_{4d}x{4d}_repeater.stim (sub-patch d = 3, 5, ..., 13).

Each circuit is decoded with HeraldDecoder (lib/erasure_decoder.py) in batches. Every batch
runs in its own child process and is saved to disk as soon as it is done, so:
  - a crash (this machine segfaults at random, see the erasure_decoder crash note) loses at
    most one batch, and the batch is retried automatically with the same seed;
  - re-running the same command resumes: finished batches are skipped.

The CSV has the layout of results/distance_scale_10k.csv: a header row, then one row per
sub-patch distance, `d, rate_0, ..., rate_14`. It is rewritten after each circuit finishes.
Batches live next to it in <out stem>_batches/, with a meta file per circuit that records the
circuit file's hash and erasure rate; if a circuit file changes, the run stops instead of
mixing batches from two different circuits.

Usage (from anywhere; run it alone, with no other heavy jobs, because of the crashes):
    python experiments/run_distance_scale.py                       # 10k shots, d = 3..13
    python experiments/run_distance_scale.py --sizes 3,5 --shots 2000 --out results/test.csv
    nohup python experiments/run_distance_scale.py > results/distance_scale.log 2>&1 &
"""
import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def circuit_path(d):
    return os.path.join(ROOT, "circuits", f"unrotated_z_{4*d}x{4*d}_repeater.stim")


def batch_seed(seed, d, b):
    """A distinct, reproducible seed for batch b of sub-patch distance d."""
    return int(np.random.SeedSequence([seed, d, b]).generate_state(1)[0])


def child(circuit, shots, seed, out):
    """Decode one batch and save its failures, shape (shots, observables)."""
    sys.path.insert(0, ROOT)
    import stim
    from lib.erasure_decoder import HeraldDecoder
    failures = HeraldDecoder(stim.Circuit.from_file(circuit)).sample_and_decode(shots, seed=seed)
    tmp = out + ".tmp.npy"
    np.save(tmp, failures)
    os.replace(tmp, out)                  # never leave a half-written batch behind


def circuit_meta(path):
    text = open(path, "rb").read()
    erasure = sorted({float(p) for p in re.findall(rb"HERALDED_ERASE\(([^)]*)\)", text)})
    depol = sorted({float(p) for p in re.findall(rb"DEPOLARIZE1\(([^)]*)\)", text)})
    return {"sha256": hashlib.sha256(text).hexdigest(), "erasure": erasure, "transit_depol": depol}


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def write_csv(out, rows):
    n_obs = len(next(iter(rows.values())))
    lines = ["sub_patch_d, " + ", ".join(str(j) for j in range(n_obs))]
    lines += [f"{d}, " + ", ".join(f"{r:.8f}" for r in rows[d]) for d in sorted(rows)]
    tmp = out + ".tmp"
    with open(tmp, "w") as f:
        f.write("\n".join(lines) + "\n")
    os.replace(tmp, out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--shots", type=int, default=10_000, help="shots per circuit (default 10000)")
    ap.add_argument("--batch", type=int, default=500, help="shots per batch / checkpoint (default 500)")
    ap.add_argument("--seed", type=int, default=69, help="base seed (default 69)")
    ap.add_argument("--sizes", default="3,5,7,9,11,13", help="sub-patch distances (default 3,5,7,9,11,13)")
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "distance_scale_n10000.csv"),
                    help="output CSV (default results/distance_scale_n10000.csv)")
    ap.add_argument("--retries", type=int, default=5, help="attempts per batch before giving up (default 5)")
    ap.add_argument("--child", nargs=4, metavar=("CIRCUIT", "SHOTS", "SEED", "OUT"), help=argparse.SUPPRESS)
    args = ap.parse_args()

    if args.child:
        circuit, shots, seed, out = args.child
        child(circuit, int(shots), int(seed), out)
        return

    sizes = [int(s) for s in args.sizes.split(",")]
    out = os.path.abspath(args.out)
    bdir = os.path.splitext(out)[0] + "_batches"
    os.makedirs(bdir, exist_ok=True)
    n_batches = -(-args.shots // args.batch)
    sizes_of = [args.batch] * (args.shots // args.batch) + ([args.shots % args.batch] if args.shots % args.batch else [])
    # every circuit must exist and still match any batches already on disk, before any work starts
    metas = {}
    for d in sizes:
        path = circuit_path(d)
        if not os.path.exists(path):
            sys.exit(f"missing circuit for d={d}: {path}")
        meta = dict(circuit_meta(path), shots=args.shots, batch=args.batch, seed=args.seed)
        mfile = os.path.join(bdir, f"meta_d{d}.json")
        if os.path.exists(mfile):
            old = json.load(open(mfile))
            if old != meta:
                changed = [k for k in meta if old.get(k) != meta[k]]
                sys.exit(f"d={d}: {', '.join(changed)} changed since its batches in {bdir} were made. "
                         f"Delete that folder's d{d} files or pick another --out.")
        else:
            json.dump(meta, open(mfile, "w"), indent=1)
        metas[d] = meta
        log(f"d={d}: {os.path.relpath(path, ROOT)}, erasure {meta['erasure']}, transit depol {meta['transit_depol']}")

    rows = {}
    for d in sizes:
        t_d = time.time()
        for b, n in enumerate(sizes_of):
            bfile = os.path.join(bdir, f"d{d}_b{b:03d}.npy")
            if os.path.exists(bfile):
                continue
            cmd = [sys.executable, os.path.abspath(__file__), "--child", circuit_path(d), str(n),
                   str(batch_seed(args.seed, d, b)), bfile]
            for attempt in range(1, args.retries + 1):
                t = time.time()
                code = subprocess.run(cmd).returncode
                if code == 0 and os.path.exists(bfile):
                    log(f"d={d} batch {b + 1}/{n_batches}: {n} shots in {time.time() - t:.0f}s "
                        f"({1000*(time.time() - t)/n:.0f} ms/shot incl. decoder build)")
                    break
                log(f"d={d} batch {b + 1}/{n_batches}: child exited with {code} (attempt {attempt}/{args.retries}), retrying")
            else:
                sys.exit(f"d={d} batch {b + 1} failed {args.retries} times; re-run the same command to resume")
        failures = np.concatenate([np.load(os.path.join(bdir, f"d{d}_b{b:03d}.npy")) for b in range(n_batches)])
        assert len(failures) == args.shots
        rows[d] = failures.mean(axis=0)
        write_csv(out, rows)
        log(f"d={d} done ({time.time() - t_d:.0f}s this run): rates {np.round(rows[d], 4).tolist()} -> {out}")
    log("all done")


if __name__ == "__main__":
    main()
