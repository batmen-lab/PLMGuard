"""Split a FASTA file into equal-sized batches for the parallel `run_*.sh` search scripts.

Every `PLMs_cmds/run_*.sh` that fans a query set across workers globs
`$TEMP_DIR/<query_basename>_batch/*.fa` and feeds one batch per worker, so the batch
files have to glob back in a stable order: names are zero-padded, which makes the shell
glob sort numerically rather than lexicographically ("batch_10" after "batch_9").

Record order inside each batch is the record order of the input. `utils/convert_near.py`
maps NEAR's integer hit ids back to sequence ids by enumerating the FASTA, so a reorder
here would silently mislabel NEAR results -- NEAR does not split, but keeping the
guarantee costs nothing and removes the trap.

Usage
  python utils/split_fasta_batches.py --fasta_path ../data/db/astral.fa \
      --output_dir ../data/temp/astral_batch [--batch_size 100]
"""
import argparse
import os

from Bio import SeqIO
from tqdm import tqdm


def write_batch(records, output_dir, index, width):
    path = os.path.join(output_dir, f"batch_{index:0{width}d}.fa")
    with open(path, "w") as f:
        for record in records:
            f.write(f">{record.description}\n")
            seq = str(record.seq)
            for i in range(0, len(seq), 60):
                f.write(seq[i:i + 60] + "\n")
    return path


def split_fasta(fasta_path, output_dir, batch_size):
    assert os.path.exists(fasta_path), f"FASTA not found: {fasta_path}"
    records = list(SeqIO.parse(fasta_path, "fasta"))
    assert records, f"No records parsed from {fasta_path}"

    n_batches = (len(records) + batch_size - 1) // batch_size
    width = max(4, len(str(n_batches)))

    os.makedirs(output_dir, exist_ok=True)
    for index in tqdm(range(n_batches), desc="Writing batches"):
        chunk = records[index * batch_size:(index + 1) * batch_size]
        write_batch(chunk, output_dir, index, width)

    print(f"Split {len(records)} records from {fasta_path} "
          f"into {n_batches} batches of <= {batch_size} in {output_dir}")


def main():
    ap = argparse.ArgumentParser(description="Split a FASTA into batches for the run_*.sh scripts")
    ap.add_argument("--fasta_path", required=True)
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--batch_size", type=int, default=100,
                    help="records per batch (default 100)")
    a = ap.parse_args()
    split_fasta(a.fasta_path, a.output_dir, a.batch_size)


if __name__ == "__main__":
    main()

# command
# python utils/split_fasta_batches.py --fasta_path ../data/db/astral.fa --output_dir ../data/temp/astral_batch
