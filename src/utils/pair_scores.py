import argparse
import concurrent.futures
import os
import pickle
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from utils.parser import (check_muti_level_homolog, get_origin_prot_id,
                          get_seq_label_map, load_sequence)
from utils.metric_utils import run_pairewise_TMalign, run_pairewise_seq_identity_score

SUFFIX = "_mut60prd"        # mutant query id = origin id + SUFFIX
BATCH_SIZE = 100000
# One ASTRAL entry whose coordinates break TM parsing; excluded from both arms.
BAD_IDS = {"d6a1ia1"}


def batch_iterable(iterable, batch_size):
    for i in range(0, len(iterable), batch_size):
        yield iterable[i:i + batch_size]


def _run_batch(fn, tasks, save_url, workers, label):
    """tasks: [(qid, tid, arg1, arg2)] -> {qid: {tid: value}}, cached to save_url."""
    if os.path.exists(save_url):
        with open(save_url, "rb") as f:
            scores = pickle.load(f)
        print(f"  {label} cached ({sum(len(v) for v in scores.values())} pairs): {save_url}")
        return scores

    scores = {}
    done = 0
    for batch in batch_iterable(tasks, BATCH_SIZE):
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex:
            futs = {ex.submit(fn, t[2], t[3]): t for t in batch}
            for fut in concurrent.futures.as_completed(futs):
                qid, tid, _, _ = futs[fut]
                try:
                    v = fut.result()
                    if isinstance(v, tuple):      # seq identity returns (score, alignment)
                        v = v[0]
                    if v is not None:
                        scores.setdefault(qid, {})[tid] = v
                except Exception as e:
                    print(f"    {label} failed {qid}-{tid}: {type(e).__name__}")
                done += 1
                if done % 10000 == 0:
                    print(f"    {done}/{len(tasks)} {label} pairs", flush=True)
    os.makedirs(os.path.dirname(save_url), exist_ok=True)
    with open(save_url, "wb") as f:
        pickle.dump(scores, f)
    print(f"  {label} written ({sum(len(v) for v in scores.values())} pairs): {save_url}")
    return scores


def build_tasks(a):
    """The candidate pair lists for both arms."""
    mut_seqs = load_sequence(a.mut_fasta)
    tgt_seqs = load_sequence(a.target_fasta)
    label = get_seq_label_map(a.target_fasta)

    tm_mut, tm_ori, sq_mut, sq_ori = [], [], [], []
    skipped_no_struct, skipped_no_target = set(), set()

    for mut_qid in mut_seqs:
        oid = get_origin_prot_id(mut_qid)
        if oid in BAD_IDS or oid not in label:
            continue
        mut_pdb = os.path.join(a.mut_pdb_dir, oid, f"{oid}{SUFFIX}.pdb")
        ori_pdb = os.path.join(a.origin_pdb_dir, f"{oid}.pdb")
        if not (os.path.exists(mut_pdb) and os.path.exists(ori_pdb)):
            skipped_no_struct.add(oid)
            continue

        for tid in tgt_seqs:
            if tid in BAD_IDS:
                continue
            if check_muti_level_homolog(label[oid], label[tid]) not in (1, 2):
                continue
            tgt_pdb = os.path.join(a.target_pdb_dir, f"{tid}.pdb")
            if not os.path.exists(tgt_pdb):
                skipped_no_target.add(tid)    # pdbstyle ships no coordinates for this target
                continue
            # target second => TM normalised by the target
            tm_mut.append((mut_qid, tid, mut_pdb, tgt_pdb))
            tm_ori.append((oid, tid, ori_pdb, tgt_pdb))
            sq_mut.append((mut_qid, tid, mut_seqs[mut_qid], tgt_seqs[tid]))
            sq_ori.append((oid, tid, tgt_seqs[oid], tgt_seqs[tid]))

    print(f"candidate pairs: {len(tm_mut)} per arm over "
          f"{len({t[0] for t in tm_mut})} queries")
    if skipped_no_struct:
        print(f"  {len(skipped_no_struct)} queries skipped: no query structure")
    if skipped_no_target:
        print(f"  {len(skipped_no_target)} targets skipped: no staged structure "
              f"(run utils/stage_targets.py)")
    return tm_mut, tm_ori, sq_mut, sq_ori


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mut-fasta", default="../data/db/astral_mutrosetta.fa")
    ap.add_argument("--target-fasta", default="../data/db/astral.fa")
    ap.add_argument("--mut-pdb-dir", default="../data/rosetta_mut/mutant",
                   help="<dir>/<id>/<id>_mut60prd.pdb")
    ap.add_argument("--origin-pdb-dir", default="../data/rosetta_mut/crystal",
                   help="<dir>/<id>.pdb")
    ap.add_argument("--target-pdb-dir", default="../data/pdbs_targets",
                   help="<dir>/<id>.pdb, staged by utils/stage_targets.py")
    ap.add_argument("--out-dir", default="../data/db/tmp")
    ap.add_argument("--workers", type=int, default=28)
    ap.add_argument("--tm-only", action="store_true",
                   help="build only the TM tables; skip the much slower identity tables")
    a = ap.parse_args()

    if not os.path.isdir(a.target_pdb_dir):
        sys.exit(f"staged target structures not found: {a.target_pdb_dir}\n"
                 f"Run `python utils/stage_targets.py` first.")

    tm_mut, tm_ori, sq_mut, sq_ori = build_tasks(a)
    if not tm_mut:
        sys.exit("no candidate pairs; check the fasta and structure paths above.")

    print("\nTMalign, mutant arm:")
    _run_batch(run_pairewise_TMalign, tm_mut,
               os.path.join(a.out_dir, "homo_tmalign_mutrosetta.pkl"), a.workers, "TM")
    print("TMalign, origin arm:")
    _run_batch(run_pairewise_TMalign, tm_ori,
               os.path.join(a.out_dir, "homo_tmalign_origin.pkl"), a.workers, "TM")

    if a.tm_only:
        print("\n--tm-only: identity tables not built")
        return

    print("sequence identity, mutant arm:")
    _run_batch(run_pairewise_seq_identity_score, sq_mut,
               os.path.join(a.out_dir, "homo_seqid_mutrosetta.pkl"), a.workers, "seqID")
    print("sequence identity, origin arm:")
    _run_batch(run_pairewise_seq_identity_score, sq_ori,
               os.path.join(a.out_dir, "homo_seqid_origin.pkl"), a.workers, "seqID")

    print(f"\npair tables -> {a.out_dir}")


if __name__ == "__main__":
    main()
