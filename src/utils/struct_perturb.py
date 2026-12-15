#!/usr/bin/env python3
"""
Usage (PyRosetta env, from src/)
  python utils/struct_perturb.py --target 0.80 --lo 0.78 --hi 0.82 --workers 30
"""
import argparse
import os
import re
import subprocess
import time
from multiprocessing import Pool
from statistics import median

TMALIGN = "../libs/TMalign"

_TM_RE = re.compile(r"TM-score\s*=\s*([\d.]+)")


def tm_of(mob, ref):
    """TM-score of the moving structure `mob` against reference `ref`, normalised by `ref`.

    **The reference goes second.** TM-align normalises by its second argument by default:
    -h says of the TMcut normalisation, "0: (default, same as F) normalized by second
    structure". It prints two values -- normalised by chain_1, then by chain_2 -- and we
    read index **1**, the chain_2 one, i.e. normalised by `ref`.

    The origin is passed second throughout, so TM is normalised by the origin, which is what
    "TM-score 0.8 to the original" means. (Passing the moving snapshot second would
    normalise by the snapshot instead; that differs for the ~17% of domains whose length
    changes during the MC.)

    TMalign's alignment is order-symmetric -- verified over 28 pairs spanning length
    ratios 25:529, max difference 0.00000 -- so reading vals[1] of (mob, ref) and vals[0]
    of (ref, mob) give the same number. The argument order here is the conventional one.
    """
    out = subprocess.run([TMALIGN, mob, ref], stdout=subprocess.PIPE,
                         stderr=subprocess.DEVNULL, text=True).stdout
    m = _TM_RE.findall(out)
    if not m:
        return None
    # TM-align prints chain_1-normalised then chain_2-normalised
    return float(m[1]) if len(m) > 1 else float(m[0])


def gap_flanks(pose):
    """1-based pose indices whose backbone torsions must stay frozen.

    A jump in PDB residue numbering means two consecutive pose residues are not really
    bonded; rotating phi/psi across that fake peptide bond is a lever arm that throws the
    downstream half of the domain across the box. 218 of the eval backbones have
    unresolved stretches, so this is the difference between a perturbed domain and a
    scattered one.
    """
    info = pose.pdb_info()
    frozen = set()
    for i in range(1, pose.total_residue()):
        if info.number(i + 1) - info.number(i) != 1:
            frozen.update((i, i + 1))
    return frozen


def perturb_one(args):
    try:
        return _perturb_one(args)
    except Exception as e:
        return args[0], None, 0, f"error:{type(e).__name__}"


def _perturb_one(args):
    pid, opt = args
    import pyrosetta
    from pyrosetta.rosetta.protocols.simple_moves import SwitchResidueTypeSetMover
    from pyrosetta.rosetta.protocols.simple_moves import SmallMover, ShearMover
    from pyrosetta.rosetta.core.scoring.dssp import Dssp
    from pyrosetta.rosetta.core.kinematics import MoveMap
    from pyrosetta.rosetta.core.scoring import CA_rmsd

    src = f"{opt['src_dir']}/{pid}.pdb"
    dst = f"{opt['out_dir']}/{pid}.pdb"
    tmp = f"{opt['tmp_dir']}/{pid}.snap.pdb"
    if os.path.exists(dst) and not opt["overwrite"]:
        return pid, tm_of(dst, src), 0, "cached"

    try:
        pose = pyrosetta.pose_from_pdb(src)
    except Exception as e:
        return pid, None, 0, f"load_failed:{type(e).__name__}"
    n = pose.total_residue()
    if n < 20:
        return pid, None, 0, f"too_short:{n}"

    Dssp(pose).insert_ss_into_pose(pose)
    to_cen = SwitchResidueTypeSetMover("centroid")
    to_fa = SwitchResidueTypeSetMover("fa_standard")
    to_cen.apply(pose)

    sfxn = pyrosetta.create_score_function("score3")

    frozen = gap_flanks(pose)
    mm = MoveMap()
    mm.set_bb(False)
    for i in range(1, n + 1):
        if i not in frozen:
            mm.set_bb(i, True)
    if sum(1 for i in range(1, n + 1) if i not in frozen) < 10:
        return pid, None, 0, "too_fragmented"

    kT = opt["kt"]
    small = SmallMover(mm, kT, 1)
    shear = ShearMover(mm, kT, 1)
    for mv in (small, shear):
        mv.angle_max("H", opt["ang_h"])   # 1 deg inside helices and strands, so the
        mv.angle_max("E", opt["ang_h"])   # secondary structure survives and it is the
        mv.angle_max("L", opt["ang_l"])   # packing *between* elements that moves

    # score3 alone pins the pose in its own energy basin -- Boltzmann rejects nearly every
    # move that would travel far, and TM stalls near 0.85. The drift has to be *driven*:
    #     E = score3(pose) + w * (CA_rmsd(pose, start) - R)^2 + Rg penalty
    # with R ramping upward. score3 still supplies vdw / rg / cenpack, so the result stays
    # compact and clash-free; the restraint only sets how far from the start it lands.
    start = pose.clone()
    work = pose.clone()
    # zlib.crc32, NOT hash(): Python salts string hashing per process (PYTHONHASHSEED), so
    # hash(pid) gave a different trajectory per invocation and the backbone set was only
    # statistically, not bit-, reproducible. crc32 is stable across processes.
    rng = __import__("random").Random(__import__("zlib").crc32(pid.encode()) & 0xFFFFFFFF)
    w = opt["w_rmsd"]
    R = opt["r0"]

    # An unguarded funnel reaches the target TM the cheap way: it unfolds. TM-score only
    # needs *some* compact substructure to superimpose, so a domain whose radius of
    # gyration doubles can still read 0.80 while being a floppy extended chain -- useless
    # as a remote-homolog stand-in and undesignable. Rg is capped just above native, which
    # forces the drift to be re-packing of intact secondary structure rather than expansion.
    def radius_gyr(p):
        m = p.total_residue()
        xs = []
        cx = cy = cz = 0.0
        for i in range(1, m + 1):
            v = p.residue(i).xyz("CA")
            xs.append((v[0], v[1], v[2]))
            cx += v[0]; cy += v[1]; cz += v[2]
        cx, cy, cz = cx / m, cy / m, cz / m
        return (sum((x - cx) ** 2 + (y - cy) ** 2 + (z - cz) ** 2 for x, y, z in xs) / m) ** 0.5

    rg_cap = opt["rg_factor"] * radius_gyr(start)
    w_rg = opt["w_rg"]

    def energy(p):
        over = radius_gyr(p) - rg_cap
        pen = w_rg * over * over if over > 0 else 0.0
        return sfxn(p) + w * (CA_rmsd(p, start) - R) ** 2 + pen

    def run_chunk(k):
        """k Metropolis moves on `pose`; returns the updated current energy."""
        nonlocal cur_E
        for _ in range(k):
            work.assign(pose)
            (small if rng.random() < 0.5 else shear).apply(work)
            new_E = energy(work)
            if new_E <= cur_E or rng.random() < 2.718281828 ** (-(new_E - cur_E) / kT):
                pose.assign(work)
                cur_E = new_E
        return cur_E

    cur_E = energy(pose)

    # d0 shrinks with chain length, so the same torsion move costs a short domain far more
    # TM than a long one. Scaling the chunk by L/150 equalises the TM travelled per chunk.
    chunk = opt["chunk"]
    if opt["adaptive_chunk"]:
        chunk = max(opt["min_chunk"], int(round(opt["chunk"] * n / 150.0)))

    best_tm, best_gap = None, 1e9
    cycles = 0
    retries = 0
    while cycles < opt["max_cycles"]:
        ckpt, ckpt_E = pose.clone(), cur_E
        run_chunk(chunk)
        cycles += chunk

        pose.dump_pdb(tmp)
        tm = tm_of(tmp, src)
        if tm is None:
            break

        # Overshot below the band and there is still room to halve: revert and retry.
        # This is a bisection on the trajectory -- a fresh, shorter random step from the
        # same checkpoint, so the walk approaches the target instead of flying past it.
        if (opt["refine"] and tm < opt["lo"] and chunk > opt["min_chunk"]
                and retries < opt["max_retries"]):
            pose.assign(ckpt)
            cur_E = ckpt_E
            chunk = max(opt["min_chunk"], chunk // 2)
            retries += 1
            continue
        retries = 0

        gap = abs(tm - opt["target"])
        if gap < best_gap:
            best_gap, best_tm = gap, tm
            fa = pose.clone()
            to_fa.apply(fa)
            fa.dump_pdb(dst)

        if gap <= opt["tol"]:        # close enough; stop paying for more cycles
            break
        if tm <= opt["target"]:      # arrived (or passed, with refine exhausted)
            break
        # not far enough yet -- open the funnel and re-seat the current energy
        R = min(R + opt["r_step"], opt["r_max"])
        cur_E = energy(pose)

    try:
        os.remove(tmp)
    except OSError:
        pass

    if best_tm is None:
        return pid, None, cycles, "no_snapshot"
    status = "ok" if opt["lo"] <= best_tm <= opt["hi"] else "out_of_band"
    return pid, best_tm, cycles, status


def init_worker():
    import pyrosetta
    pyrosetta.init("-ignore_unrecognized_res true -load_PDB_components false "
                   "-mute all -detect_disulf false", silent=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="../data/rosetta_mut/origin_mc80")
    ap.add_argument("--src-dir", default="../data/rosetta_mut/crystal",
                    help="directory of starting backbones, <id>.pdb (cleaned single-model ASTRAL domains)")
    ap.add_argument("--ids-file", default="", help="the sampled domain ids, one per line; "
                    "defaults to every <id>.pdb in --src-dir")
    ap.add_argument("--target", type=float, default=0.80)
    ap.add_argument("--lo", type=float, default=0.78)
    ap.add_argument("--hi", type=float, default=0.82)
    ap.add_argument("--tol", type=float, default=0.008,
                    help="stop once within this of --target")
    ap.add_argument("--kt", type=float, default=2.0)
    ap.add_argument("--ang-h", type=float, default=1.0, help="max torsion move in H/E")
    ap.add_argument("--ang-l", type=float, default=6.0, help="max torsion move in loops")
    ap.add_argument("--chunk", type=int, default=200, help="MC moves between TM checks")
    ap.add_argument("--min-chunk", type=int, default=10, help="floor for the bisection")
    ap.add_argument("--max-retries", type=int, default=12,
                    help="reverts allowed per chunk boundary before accepting an overshoot")
    ap.add_argument("--refine", action="store_true", default=True)
    ap.add_argument("--no-refine", dest="refine", action="store_false")
    ap.add_argument("--adaptive-chunk", action="store_true", default=True)
    ap.add_argument("--no-adaptive-chunk", dest="adaptive_chunk", action="store_false")
    ap.add_argument("--max-cycles", type=int, default=20000)
    ap.add_argument("--w-rmsd", type=float, default=4.0, help="weight of the RMSD funnel")
    ap.add_argument("--r0", type=float, default=3.0, help="initial target CA-RMSD (A)")
    ap.add_argument("--r-step", type=float, default=1.0, help="RMSD ramp per chunk (A)")
    ap.add_argument("--r-max", type=float, default=18.0, help="cap on the RMSD funnel (A)")
    ap.add_argument("--rg-factor", type=float, default=1.10,
                    help="radius of gyration ceiling, as a multiple of the native Rg")
    ap.add_argument("--w-rg", type=float, default=50.0, help="weight of the Rg ceiling")
    ap.add_argument("--workers", type=int, default=30)
    ap.add_argument("--limit", type=int, default=0, help="prototype on the first N domains")
    ap.add_argument("--ids", default="", help="comma-separated ids instead of --ids-file")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()

    os.makedirs(a.out_dir, exist_ok=True)
    tmp_dir = f"{a.out_dir}/.tmp"
    os.makedirs(tmp_dir, exist_ok=True)

    if a.ids:
        ids = [x for x in a.ids.split(",") if x]
    elif a.ids_file:
        ids = [l.strip() for l in open(a.ids_file) if l.strip()]
    else:
        # The released rosetta_mut archive ships the 1000 starting backbones but no id
        # list, so the default is to take the ids from the backbones themselves.
        ids = sorted(f[:-4] for f in os.listdir(a.src_dir) if f.endswith(".pdb"))
    if a.limit:
        ids = ids[:a.limit]

    opt = dict(out_dir=a.out_dir, tmp_dir=tmp_dir, src_dir=a.src_dir,
               target=a.target, lo=a.lo, hi=a.hi, tol=a.tol,
               kt=a.kt, ang_h=a.ang_h, ang_l=a.ang_l, chunk=a.chunk,
               min_chunk=a.min_chunk, max_retries=a.max_retries, refine=a.refine,
               adaptive_chunk=a.adaptive_chunk, max_cycles=a.max_cycles,
               overwrite=a.overwrite, w_rmsd=a.w_rmsd, r0=a.r0, r_step=a.r_step,
               r_max=a.r_max, rg_factor=a.rg_factor, w_rg=a.w_rg)

    print(f"driving {len(ids)} domains to TM-align TM={a.target} "
          f"band [{a.lo},{a.hi}] tol={a.tol} refine={a.refine} "
          f"adaptive_chunk={a.adaptive_chunk}", flush=True)

    t0 = time.time()
    rows = []
    with Pool(a.workers, initializer=init_worker) as pool:
        for i, r in enumerate(pool.imap_unordered(perturb_one, [(p, opt) for p in ids], 1), 1):
            rows.append(r)
            if i % 25 == 0 or i == len(ids):
                ok = sum(1 for x in rows if x[3] in ("ok", "cached"))
                print(f"  {i}/{len(ids)}  in-band {ok}  {time.time()-t0:.0f}s", flush=True)

    tsv = f"{a.out_dir}/../mc_perturb_{os.path.basename(a.out_dir)}.tsv"
    with open(tsv, "w") as f:
        f.write("id\ttm\tcycles\tstatus\n")
        for pid, tm, cyc, st in sorted(rows):
            f.write(f"{pid}\t{'' if tm is None else f'{tm:.4f}'}\t{cyc}\t{st}\n")

    tms = sorted(x[1] for x in rows if x[1] is not None)
    print(f"\ndone {len(rows)} domains in {time.time()-t0:.0f}s  ->  {tsv}")
    print(f"  in band [{a.lo},{a.hi}] : {sum(1 for x in rows if x[3]=='ok')}")
    for st in sorted({x[3] for x in rows}):
        print(f"  {st:16} {sum(1 for x in rows if x[3]==st)}")
    if tms:
        q = lambda p: tms[int(p * (len(tms) - 1))]
        print(f"  TM-align achieved: median {median(tms):.4f}  "
              f"IQR {q(.25):.4f}-{q(.75):.4f}  min {tms[0]:.4f}  max {tms[-1]:.4f}")


if __name__ == "__main__":
    main()
