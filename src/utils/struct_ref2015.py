#!/usr/bin/env python3
"""
Usage (PyRosetta env, from src/)
  python utils/struct_ref2015.py --workers 28
  cp ../data/rosetta_mut/astral_mutrosetta.fa ../data/rosetta_mut/astral_originrosetta.fa ../data/db/
"""
import argparse
import os
import re
import subprocess
import time
import zlib
from multiprocessing import Pool
from statistics import median

TMALIGN = "../libs/TMalign"
RM = "../data/rosetta_mut"

_TM_RE = re.compile(r"TM-score\s*=\s*([\d.]+)")

STANDARD_AA_1 = "ACDEFGHIKLMNPQRSTVWY"


def tmalign(mob, ref):
    """TM-score of `mob` vs reference `ref`, normalised by `ref`.

    The reference goes second and we read the chain_2-normalised value: that is TM-align's
    documented default ("normalized by second structure").
    """
    out = subprocess.run([TMALIGN, mob, ref], stdout=subprocess.PIPE,
                         stderr=subprocess.DEVNULL, text=True).stdout
    m = _TM_RE.findall(out)
    if not m:
        return None
    return float(m[1]) if len(m) > 1 else float(m[0])


def build_one(args):
    try:
        return _build_one(args)
    except Exception as e:
        return dict(id=args[0], status=f"error:{type(e).__name__}: {e}")


def _build_one(args):
    pid, opt = args
    import pyrosetta
    from pyrosetta.rosetta.core.pack.task import TaskFactory
    from pyrosetta.rosetta.core.pack.task import operation as op
    from pyrosetta.rosetta.core.select.residue_selector import (
        ResidueIndexSelector, NeighborhoodResidueSelector, NotResidueSelector)
    from pyrosetta.rosetta.protocols.minimization_packing import PackRotamersMover
    from pyrosetta.rosetta.protocols.relax import FastRelax
    from pyrosetta.rosetta.core.scoring import ScoreType as S

    src = f"{opt['src_dir']}/{pid}.pdb"            # MC-perturbed backbone (stage 1)
    origin = f"{opt['origin_dir']}/{pid}.pdb"      # origin crystal, for the TM audit
    mut_pdb = f"{opt['out_dir']}/{pid}/{pid}_{opt['suffix']}.pdb"
    fr_pdb = f"{opt['relax_dir']}/{pid}/{pid}_{opt['suffix']}_fullrelax.pdb"
    os.makedirs(os.path.dirname(mut_pdb), exist_ok=True)
    os.makedirs(os.path.dirname(fr_pdb), exist_ok=True)

    if not os.path.exists(src):
        return dict(id=pid, status="missing_backbone")

    t0 = time.time()
    sfxn = pyrosetta.create_score_function(opt["scorefxn"])
    src_pose = pyrosetta.pose_from_pdb(src)
    n_res = src_pose.total_residue()

    # Candidate positions: every standard amino acid in the pose.
    cand = [i for i in range(1, n_res + 1) if src_pose.residue(i).name1() in STANDARD_AA_1]
    if len(cand) < 5:
        return dict(id=pid, status=f"too_few_positions:{len(cand)}")

    # crc32, not hash(): Python salts string hashing per process, so hash(pid) would give a
    # different mutation set on every invocation.
    rng = __import__("random").Random(zlib.crc32(pid.encode()) & 0xFFFFFFFF)
    order = cand[:]
    rng.shuffle(order)
    k = max(1, int(round(opt["mut_pct"] * len(cand) / 100.0)))

    # ---- 1. design -------------------------------------------------------------------
    if os.path.exists(mut_pdb) and not opt["overwrite"]:
        pose = pyrosetta.pose_from_pdb(mut_pdb)
        design_status = "cached"
    else:
        pose = src_pose.clone()
        # the RNG only picks WHICH positions mutate; ref2015 picks the residue at each one
        for posi in order[:k]:
            try:
                orig_aa = pose.residue(posi).name1()
                # design this one position, let its 8 A neighbourhood repack,
                # hold everything else fixed.
                mut_posi = ResidueIndexSelector()
                mut_posi.set_index(posi)
                nbr = NeighborhoodResidueSelector()
                nbr.set_focus_selector(mut_posi)
                nbr.set_include_focus_in_subset(True)
                not_design = NotResidueSelector(mut_posi)

                tf = TaskFactory()
                tf.push_back(op.InitializeFromCommandline())
                tf.push_back(op.IncludeCurrent())
                tf.push_back(op.NoRepackDisulfides())
                # flip_subset=True -> prevent repacking everything OUTSIDE the neighbourhood
                tf.push_back(op.OperateOnResidueSubset(op.PreventRepackingRLT(), nbr, True))
                tf.push_back(op.OperateOnResidueSubset(op.RestrictToRepackingRLT(), not_design))
                # Designable over the 19 non-native residues: ref2015 picks the lowest-energy
                # one, and excluding the native guarantees the position really mutates
                aa_to_design = op.RestrictAbsentCanonicalAASRLT()
                aa_to_design.aas_to_keep("".join(a for a in STANDARD_AA_1 if a != orig_aa))
                tf.push_back(op.OperateOnResidueSubset(aa_to_design, mut_posi))

                packer = PackRotamersMover(sfxn)
                packer.task_factory(tf)
                packer.apply(pose)
            except Exception:
                continue
        pose.dump_pdb(mut_pdb)
        design_status = "ok"

    seq = pose.sequence()
    seq_src = src_pose.sequence()
    n_changed = sum(1 for a, b in zip(seq_src, seq) if a != b)

    # ---- 2. unconstrained full relax ---------------------------------------------------
    if os.path.exists(fr_pdb) and not opt["overwrite"]:
        fpose = pyrosetta.pose_from_pdb(fr_pdb)
        relax_status = "cached"
    else:
        # reloaded from the PDB just written, so the relax starts from the coordinates the
        # file holds rather than from full in-memory precision
        fpose = pyrosetta.pose_from_pdb(mut_pdb)
        relax = FastRelax()
        relax.set_scorefxn(sfxn)
        relax.constrain_relax_to_start_coords(False)     # unconstrained: the backbone moves
        relax.apply(fpose)
        fpose.dump_pdb(fr_pdb)
        relax_status = "ok"

    sfxn(fpose)
    e = fpose.energies().total_energies()

    return dict(id=pid,
                status="cached" if design_status == relax_status == "cached" else "ok",
                design=design_status, relax=relax_status, seq=seq,
                n_res=n_res, n_designable=len(cand), n_requested=k, n_changed=n_changed,
                mut_rate=n_changed / max(1, n_res),
                fa_rep_per_res=e[S.fa_rep] / n_res,
                total_per_res=e[S.total_score] / n_res,
                tm_design_origin=tmalign(mut_pdb, origin),
                tm_fullrelax_origin=tmalign(fr_pdb, origin),
                tm_fullrelax_backbone=tmalign(fr_pdb, src),
                seconds=round(time.time() - t0, 1))


def init_worker():
    import pyrosetta
    pyrosetta.init("-ignore_unrecognized_res true -load_PDB_components false "
                   "-mute all -detect_disulf false", silent=True)


def read_fasta(path):
    """{id: [full header, sequence]} for a FASTA file."""
    recs, cur = {}, None
    for line in open(path):
        if line.startswith(">"):
            cur = line[1:].split()[0]
            recs[cur] = [line[1:].rstrip("\n"), ""]
        elif cur is not None:
            recs[cur][1] += line.strip()
    return recs


def write_fasta(path, records):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        for header, seq in records:
            f.write(f">{header}\n")
            for i in range(0, len(seq), 60):
                f.write(seq[i:i + 60] + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src-dir", default=f"{RM}/origin_mc80",
                    help="MC-perturbed backbones from stage 1")
    ap.add_argument("--origin-dir", default=f"{RM}/crystal",
                    help="origin crystal backbones, for the TM audit")
    ap.add_argument("--out-dir", default=f"{RM}/mutant", help="where the designs go")
    ap.add_argument("--relax-dir", default=f"{RM}/mutant_fullrelax",
                    help="where the fully relaxed models go")
    ap.add_argument("--ids-file", default="", help="the sampled domain ids, one per line; "
                    "defaults to every <id>.pdb in --src-dir")
    ap.add_argument("--astral-fasta", default="../data/db/astral.fa")
    ap.add_argument("--mut-pct", type=float, default=60.0)
    ap.add_argument("--scorefxn", default="ref2015")
    ap.add_argument("--suffix", default="mut60prd",
                    help="file/sequence id suffix; must start with 'mut' so that "
                         "utils.parser.get_origin_prot_id() strips it back to the origin id")
    ap.add_argument("--min-tm", type=float, default=0.5,
                    help="drop designs whose fully relaxed TM to the crystal is below this")
    ap.add_argument("--workers", type=int, default=28)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--ids", default="", help="comma-separated ids to run (default: all)")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--summary-tsv", default="")
    ap.add_argument("--drop-list", default="")
    a = ap.parse_args()

    assert a.suffix.startswith("mut"), "suffix must start with 'mut' (parser convention)"
    if a.ids:
        ids = [x for x in a.ids.split(",") if x]
    elif a.ids_file:
        ids = [l.strip() for l in open(a.ids_file) if l.strip()]
    else:
        # The released rosetta_mut archive ships the perturbed backbones but no id list,
        # so the default is to take the ids from the backbones themselves.
        ids = sorted(f[:-4] for f in os.listdir(a.src_dir) if f.endswith(".pdb"))
    if a.limit:
        ids = ids[:a.limit]
    # largest first, so the slowest domains do not all land at the end
    sizes = {p: os.path.getsize(f"{a.src_dir}/{p}.pdb") if os.path.exists(f"{a.src_dir}/{p}.pdb")
             else 0 for p in ids}
    ids.sort(key=lambda p: -sizes[p])

    opt = dict(src_dir=a.src_dir, origin_dir=a.origin_dir, out_dir=a.out_dir,
               relax_dir=a.relax_dir, mut_pct=a.mut_pct, scorefxn=a.scorefxn,
               suffix=a.suffix, overwrite=a.overwrite)

    print(f"building {len(ids)} mutants: {a.mut_pct}% of positions, {a.scorefxn}, "
          f"full relax, keep TM >= {a.min_tm}", flush=True)

    t0 = time.time()
    rows = []
    with Pool(a.workers, initializer=init_worker) as pool:
        for i, r in enumerate(pool.imap_unordered(build_one, [(p, opt) for p in ids], 1), 1):
            rows.append(r)
            if i % 25 == 0 or i == len(ids):
                ok = sum(1 for x in rows if x.get("status") in ("ok", "cached"))
                print(f"  {i}/{len(ids)}  ok {ok}  {(time.time()-t0)/60:.1f} min", flush=True)

    rows.sort(key=lambda r: r["id"])
    tsv = a.summary_tsv or f"{RM}/design_{a.suffix}.tsv"
    cols = ["id", "status", "design", "relax", "n_res", "n_designable", "n_requested",
            "n_changed", "mut_rate", "fa_rep_per_res", "total_per_res",
            "tm_design_origin", "tm_fullrelax_origin", "tm_fullrelax_backbone", "seconds"]
    with open(tsv, "w") as f:
        f.write("\t".join(cols) + "\n")
        for r in rows:
            f.write("\t".join("" if r.get(c) is None else (
                f"{r[c]:.4f}" if isinstance(r.get(c), float) else str(r.get(c, "")))
                for c in cols) + "\n")
    print(f"\ndone {len(rows)} domains in {(time.time()-t0)/60:.1f} min  ->  {tsv}")
    for st in sorted({r.get("status", "?").split(":")[0] for r in rows}):
        print(f"  {st:28} {sum(1 for r in rows if r.get('status', '?').split(':')[0] == st)}")

    # ---- fold check: drop the designs that did not keep the fold ------------------------
    built = [r for r in rows if r.get("status") in ("ok", "cached") and r.get("seq")]
    drop = sorted(r["id"] for r in built
                  if r["tm_fullrelax_origin"] is None or r["tm_fullrelax_origin"] < a.min_tm)
    drop_path = a.drop_list or f"{RM}/exp2_drop_tm_lt05.txt"
    with open(drop_path, "w") as f:
        f.writelines(f"{pid}\n" for pid in drop)

    # The origin arm of Exp-2 must contain exactly the domains the mutant arm contains, or
    # the two score sets are computed over different query sets and are not comparable.
    origin_seqs = read_fasta(a.astral_fasta)
    dropped = set(drop)
    for keep_all, mut_path, ori_path in (
            (True, f"{RM}/astral_mutrosetta_all.fa", f"{RM}/astral_originrosetta_all.fa"),
            (False, f"{RM}/astral_mutrosetta.fa", f"{RM}/astral_originrosetta.fa")):
        mut_records, origin_records = [], []
        for r in built:                       # sorted by id, so the order is stable
            pid = r["id"]
            if not keep_all and pid in dropped:
                continue
            desc = origin_seqs[pid][0]
            # SCOP label is carried through in the description: utils.parser.get_seq_label_map()
            # splits the header on whitespace and requires a 4-field SCOP code in field 2.
            label = desc.split()[1] if len(desc.split()) > 1 else ""
            mut_records.append((f"{pid}_{a.suffix} {label}", r["seq"]))
            origin_records.append((desc, origin_seqs[pid][1]))
        write_fasta(mut_path, mut_records)
        write_fasta(ori_path, origin_records)
        print(f"  wrote {len(mut_records):4d} queries -> {os.path.basename(mut_path)} / "
              f"{os.path.basename(ori_path)}")
    print(f"  dropped {len(drop)} designs with TM < {a.min_tm} -> {drop_path}")

    def summarize(key, label):
        vals = sorted(r[key] for r in built if r.get(key) is not None)
        if not vals:
            return
        q = lambda p: vals[int(p * (len(vals) - 1))]
        print(f"  {label:26} median {median(vals):.4f}  IQR {q(.25):.4f}-{q(.75):.4f}  "
              f"min {vals[0]:.4f}  max {vals[-1]:.4f}")

    summarize("mut_rate", "mutation rate")
    summarize("tm_design_origin", "TM design vs origin")
    summarize("tm_fullrelax_origin", "TM relaxed vs origin")
    summarize("tm_fullrelax_backbone", "TM relaxed vs backbone")


if __name__ == "__main__":
    main()
