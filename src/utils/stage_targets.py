#!/usr/bin/env python3
"""Stage clean single-model target structures from the ASTRAL pdbstyle download.

Step 0 of the Exp-2 pair-score build. Run before pair_scores.py.

**Why this step exists.** Many ASTRAL domains are NMR ensembles: the pdbstyle `.ent` file
stacks 10-30 MODEL records in one file, all sharing the same residue numbering. Read whole,
a 31-residue domain becomes a 620-residue "structure" and its TM-score is meaningless:

    d1dsva_   astral says 31 residues   ->   read whole gives 620   (20 models)
    d1y29a_   astral says 28 residues   ->   read whole gives 560   (20 models)

Symlinking the `.ent` does not help -- the file content is what matters. This keeps only the
first model, the conventional representative for an NMR ensemble.

Input is the ASTRAL pdbstyle tree, which this benchmark does not redistribute. Download it
from SCOP and unpack it to --pdbstyle (see README, Experiment 2):

    https://scop.berkeley.edu/downloads/pdbstyle/pdbstyle-sel-gs-bib-40-2.08.tgz

Usage, from `src/`:
  python utils/stage_targets.py                   # all ids in ../data/db/astral.fa
  python utils/stage_targets.py --out-dir ../data/pdbs_targets
"""
import argparse
import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from utils.parser import load_sequence


def first_model(src_path):
    """ATOM/HETATM/TER records of the first model only.

    A file with no MODEL record is single-model already and passes through whole. HETATM is
    kept because ASTRAL carries modified residues such as MSE (selenomethionine) there.
    """
    keep = []
    in_model = False
    seen_model = False
    for line in open(src_path, errors="replace"):
        tag = line[:6]
        if tag.startswith("MODEL"):
            if seen_model:
                break                 # second model: stop
            seen_model = True
            in_model = True
            continue
        if tag.startswith("ENDMDL"):
            if seen_model:
                break                 # end of the first model
            continue
        if line.startswith(("ATOM", "HETATM", "TER")):
            if seen_model and not in_model:
                continue
            keep.append(line)
    return keep


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--target-fasta", default="../data/db/astral.fa",
                   help="ids to stage; the full ASTRAL set")
    ap.add_argument("--pdbstyle", default="../data/db/astral_pdb/astral40/pdbstyle-2.08",
                   help="unpacked ASTRAL pdbstyle tree, <pdbstyle>/<id[2:4]>/<id>.ent")
    ap.add_argument("--out-dir", default="../data/pdbs_targets")
    a = ap.parse_args()

    if not os.path.isdir(a.pdbstyle):
        sys.exit(f"pdbstyle tree not found: {a.pdbstyle}\n"
                 f"Download pdbstyle-sel-gs-bib-40-2.08.tgz from SCOP and unpack it there "
                 f"(see README, Experiment 2).")

    ids = list(load_sequence(a.target_fasta))
    os.makedirs(a.out_dir, exist_ok=True)

    n_ok = n_multi = n_skip = 0
    missing = []
    for pid in ids:
        src = os.path.join(a.pdbstyle, pid[2:4], f"{pid}.ent")
        dst = os.path.join(a.out_dir, f"{pid}.pdb")
        if not os.path.exists(src):
            missing.append(pid)
            continue
        if os.path.exists(dst):
            n_skip += 1
            continue
        with open(src, errors="replace") as fh:
            if sum(1 for l in fh if l.startswith("MODEL")) > 1:
                n_multi += 1
        with open(dst, "w") as f:
            f.writelines(first_model(src))
            f.write("END\n")
        n_ok += 1

    print(f"staged {n_ok} targets into {a.out_dir} "
          f"({n_multi} were multi-model NMR ensembles, reduced to model 1; "
          f"{n_skip} already present)")
    if missing:
        # pdbstyle-2.08 ships no coordinate file for every ASTRAL sequence. A pair whose
        # target has no structure cannot be TM-filtered, so it is dropped from the positive
        # set rather than guessed at; the ids are recorded so the count is auditable.
        out = os.path.join(a.out_dir, "_missing_ids.txt")
        with open(out, "w") as f:
            f.write("\n".join(missing) + "\n")
        print(f"  {len(missing)} of {len(ids)} ids have no .ent in pdbstyle -> {out}")


if __name__ == "__main__":
    main()
