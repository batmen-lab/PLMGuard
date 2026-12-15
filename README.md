[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.19795993.svg)](https://doi.org/10.5281/zenodo.19795993)
# PLMGuard

PLMGuard is a diagnostic framework for protein sequence search that probes whether similarity scores are biologically meaningful, semantically coherent, and resistant to manipulation. It helps distinguish trustworthy search signals from opaque embedding-based similarity across six complementary experiments.

![Overview](figs/fig_overview.jpg)


---

## Usage

### Setup

#### 1. Organize the project directory

Download the required assets (links below) and arrange the project as follows:

```
PLMGuard/
├── data/
│   ├── db/                               # Reference databases
│   │   ├── astral.fa                     # ASTRAL sequence database
│   │   └── astral_pdb/                   # ASTRAL PDB structures
│   │       └── astral40/pdbstyle-2.08/
│   ├── parsed_result/                    # Parsed search results 
│   └── rosetta_mut/                      # Rosetta-designed mutant structures (Exp. 2)
├── libs/                                 # Third-party tool source code
├── results/                              # Output figures and metrics (auto-created)
└── src/                                  # Source code (this repository)
```

- **Reference databses**, **Library dependencies (PLM methods)**, **Rosetta-mutated structures** — download from [zenodo](https://doi.org/10.5281/zenodo.19795993)
- **PDB structures** - download from [pdbstyle-2.08](https://scop.berkeley.edu/downloads/pdbstyle/pdbstyle-sel-gs-bib-40-2.08.tgz)
- **Parsed search results** - see *Reproduce Figures from the Paper* section


#### 2. Set up conda environments

Create the base evaluation environment. This one environment runs every script under `src/`: result parsing, all six `sanity_check/` analyses, and `overall_performance.py`.

```bash
conda create -n PLMGuard python=3.11
conda activate PLMGuard
pip install -r requirements.txt
```

Each PLM-based search tool requires its own environment. Follow the per-tool instructions in the linked library README. The tool-specific Python executables are set via `*_PYTHON_PATH` variables in `.env`.

Additionally, build **TM-align** (version 20220412) and place the binary at `libs/TMalign`. It is used to build the Exp. 2 mutants and to produce every TM-score the paper reports:

```bash
wget https://zhanggroup.org/TM-align/TMalign.cpp -O libs/TMalign.cpp
g++ -static -O3 -ffast-math -lm -o libs/TMalign libs/TMalign.cpp
```

> Steps 3 and 4 are only required for running the protein similarity search methods. If you do not intend to use these methods, you may safely skip these steps.

#### 3. Configure environment paths

Edit `src/PLMs_cmds/.env` and set `BASE_DIR` to your PLMGuard root:

```bash
# src/PLMs_cmds/.env
export BASE_DIR="/path/to/PLMGuard"   # <-- update this line
export DATA_DIR="$BASE_DIR/data"
export TEMP_DIR="$DATA_DIR/temp"
```

The remaining variables in `.env` (Python paths, GPU assignments, library paths) should be updated to match your installation of each tool.


#### 4. Set up search methods

**PLM-based methods** — download our modified versions from [zenodo](https://doi.org/10.5281/zenodo.19795993), place in `libs/`, and follow the per-tool environment setup:

| Method | Environment variable |
|---|---|
| DCTdomain | `DCT_DOMAIN_PYTHON_PATH`, `DCT_DOMAIN_SRC_DIR` |
| DHR | `DHR_PYTHON_PATH`, `DHR_SRC_DIR` |
| PLMSearch | `PLMSEARCH_PYTHON_PATH`, `PLMSEARCH_SRC_DIR` |
| TM-Vec | `TMVEC_PYTHON_PATH`, `TMVEC_SRC_DIR` |

**Alignment + Embedding search method**

NEAR: 
 - Download our modified version from [zenodo](https://doi.org/10.5281/zenodo.19795993) (in `libs.tar.gz`, alongside the other modified libraries), or start from the [original repo](https://github.com/TravisWheelerLab/NEAR) and lower the `min_seq_length` parameter in `near_embed.py` to `5`.

 - Place the NEAR files under `libs/`, then set `NEAR_PYTHON_PATH` and `NEAR_SRC_DIR` accordingly.



**Alignment-based methods** — install from official sources at the versions used in the paper:

| Method | Version | Source |
|---|---|---|
| BLASTp | 2.17.0 | https://ftp.ncbi.nlm.nih.gov/blast/executables/blast+/ |
| PSI-BLAST | 2.17.0 (reuses BLASTp) | https://ftp.ncbi.nlm.nih.gov/blast/executables/blast+/ |
| HHblits | 3.3.0 (hh-suite) | https://github.com/soedinglab/hh-suite/releases/tag/v3.3.0 |
| MMseqs2 | 18.8cc5cs | https://github.com/soedinglab/MMseqs2 |
| Diamond | 2.1.14 | https://github.com/bbuchfink/diamond |
---

## Reproduce Figures from the Paper

Since running all search methods is time-consuming, we provide precomputed parsed search results so you can reproduce all figures directly.

1. Download the precomputed parsed results from the [PLMGuard dataset on Hugging Face](https://huggingface.co/datasets/Hanhanhanhaner/PLMGuard) and place the contents in `data/`
2. Run from the `src/` directory:

```bash
cd src

python sanity_check/check_bio_evolution.py        # Experiment 1
python sanity_check/check_bio_mut_structure.py    # Experiment 2
python sanity_check/check_pert_doublen.py         # Experiment 3
python sanity_check/check_pert_truncation.py      # Experiment 4
python sanity_check/check_perm_data.py            # Experiment 5
python sanity_check/check_perm_model.py           # Experiment 6

python sanity_check/overall_performance.py        # Overall summary bubble plot
```

All figures and metrics are saved under `results/`.

---

## Test pipeline

> **Note:** This repository is designed to test the methods evaluated in the paper. A standalone tool for testing custom search methods is coming soon.

### Prepare sequence database variants

Generate all FASTA variants required by the six experiments from the base `astral.fa`. Run from `src/`:

```bash
cd src

# Evolutionary mutants — Experiment 1 (produces astral_mutantWAG.fa)
python utils/fasta_utils.py --fasta_url ../data/db/astral.fa --type mutant

# Doubled sequences — Experiment 3 (produces astral_doubshuf.fa and astral_doubself.fa)
python utils/fasta_utils.py --fasta_url ../data/db/astral.fa --type doublen

# Truncated sequences — Experiment 4 (produces astral_trunchalf.fa and astral_truncqrt.fa)
python utils/fasta_utils.py --fasta_url ../data/db/astral.fa --type trunclen

# Shuffled database — Experiment 5
# Step 1: generate shuffled sequences (produces astral_shuf.fa)
python utils/fasta_utils.py --fasta_url ../data/db/astral.fa --type shuf
# Step 2: concatenate with originals to produce the decoy database used in Exp. 5
cat ../data/db/astral_shuf.fa ../data/db/astral.fa > ../data/db/astral_shuf_ori.fa

# Convert all FASTA files to TSV (required by DHR)
for fa in ../data/db/astral*.fa; do
    python utils/fasta_utils.py --fasta_url "$fa" --type to_tsv
done
```

This produces files in `data/db/`: `astral_mutantWAG.fa`, `astral_doubshuf.fa`, `astral_doubself.fa`, `astral_trunchalf.fa`, `astral_truncqrt.fa`, `astral_shuf.fa`, and corresponding `.tsv` files.

---

### Search command reference

All `run_*.sh` scripts accept these flags:

| Flag | Description |
|---|---|
| `-q` | Query file (`.fa` for most methods; `.tsv` for DHR) |
| `-t` | Target database file (`.fa` for most methods; `.tsv` for DHR) |
| `-k` | `DB_KHITS`: number of hits the search tool returns |
| `-p` | `PARSER_KHITS`: number of hits the parser keeps; determines the `_hitN` suffix in parsed result filenames |

Since DCTdomain divides each target sequence into multiple segments, the effective number of targets increases. Therefore, the `-k` parameter should be scaled accordingly, i.e., `-k` = 3 × `-p`.

Per-experiment `-k`/`-p` values (driven by target database size and analysis requirements):

| Experiment | Methods | `-p` | `-k` (DCTdomain) | `-k` (others) |
|---|---|---|---|---|
| 1 — Evolutionary Plausibility | all 10 | 1000 | 3000 | 1000 |
| 2 — Structure Consistency | all 10 | 15177 | 45531 | 15177 |
| 3 — Redundancy Stability | all 10 | 1000 | 3000 | 1000 |
| 4 — Similarity Monotonicity | all 10 | 1000 | 3000 | 1000 |
| 5 — Decoy Sensitivity | blastp, psiblast, near, plm, tmvec, dctdomain, dhr | 30354 | 91062 | 30354 |
| 6 — Representation Reliability (perm only) | dctdomain, dhr, plm, tmvec | 15177 | 45531 | 15177 |

---

### Experiment 1 — Evolutionary Plausibility

Tests whether similarity scores correctly track evolutionary distance across successive stages of amino-acid substitution.

**Run search methods** (all 10 methods; query = original or mutant, target = original database):

```bash
cd src
source PLMs_cmds/.env

# Run for each query in {astral.fa, astral_mutantWAG.fa}; target: astral.fa
# -k/-p: see table above (dctdomain: -k 3000 -p 1000; all others: -k 1000 -p 1000)
bash PLMs_cmds/run_blastp.sh -q ../data/db/astral.fa  -t ../data/db/astral.fa  -k 1000 -p 1000
# ... repeat for psiblast, hhblits, diamond, mmseq2, near, plm, tmvec, dctdomain
bash PLMs_cmds/run_dhr.sh    -q ../data/db/astral.tsv -t ../data/db/astral.tsv -k 1000 -p 1000
```

**Run sanity check:**

```bash
python sanity_check/check_bio_evolution.py
```

Output saved to `results/check_bio_evolution/`.

---

### Experiment 2 — Structure Consistency

Tests whether similarity scores reflect the structural relationships of mutant proteins, a task that is especially challenging in the remote-homology regime where sequence identity provides limited guidance.

Each query domain is given a new sequence that keeps its fold: the backbone is perturbed to TM-score ≈ 0.80 against the crystal structure, 60% of the positions are redesigned with Rosetta (ref2015), and designs that fall below TM 0.5 after an unconstrained FastRelax are dropped (986 of 1000 kept).

**Step 1 — Rebuild the mutants** *(optional — structure design takes days; we suggest using our `data/rosetta_mut` and `data/db/astral_{origin,mut}rosetta.{fa,tsv}` from Zenodo and skipping to Step 2. Needs PyRosetta and `libs/TMalign`.)* If you want to re-generate the mutant design yourself, you'll need PyRosetta:

```bash
pip install pyrosetta-installer
python -c "import pyrosetta_installer; pyrosetta_installer.install_pyrosetta()"
```

Otherwise, feel free to proceed to the following scripts:

```bash
cd src
python utils/struct_perturb.py --target 0.80 --lo 0.78 --hi 0.82 --workers 30   # crystal/ -> origin_mc80/
python utils/struct_ref2015.py --workers 28                                        # -> mutant/, astral_{mut,origin}rosetta.fa

cp ../data/rosetta_mut/astral_{mut,origin}rosetta.fa ../data/db/
python utils/fasta_utils.py --fasta_url ../data/db/astral_mutrosetta.fa    --type to_tsv
python utils/fasta_utils.py --fasta_url ../data/db/astral_originrosetta.fa --type to_tsv
```

**Step 2 — Run search methods:**

```bash
source PLMs_cmds/.env

# Run for each query in {astral_originrosetta.fa, astral_mutrosetta.fa}; target: astral.fa
# -k/-p: see table above (dctdomain: -k 45531 -p 15177; all others: -k 15177 -p 15177)
bash PLMs_cmds/run_blastp.sh -q ../data/db/astral_originrosetta.fa  -t ../data/db/astral.fa  -k 15177 -p 15177
# ... repeat for psiblast, hhblits, diamond, mmseq2, near, plm, tmvec, dctdomain
bash PLMs_cmds/run_dhr.sh    -q ../data/db/astral_originrosetta.tsv -t ../data/db/astral.tsv -k 15177 -p 15177
```

**Step 3 — Run sanity check:**

```bash
python sanity_check/check_bio_mut_structure.py
```

Scores each method on the homologs ranked above the query's first false positive, using the pair statistics in `data/db/tmp/` (Zenodo `db` archive). Output saved to `results/check_bio_structure/`.

---

### Experiment 3 — Redundancy Stability

Probes whether similarity scores degrade gracefully when query sequences are artificially doubled (self-concatenated or shuffle-concatenated).

**Run search methods:**

```bash
source PLMs_cmds/.env

# Run for each query in {astral.fa, astral_doubshuf.fa, astral_doubself.fa}; target: astral.fa
# -k/-p: see table above (dctdomain: -k 3000 -p 1000; all others: -k 1000 -p 1000)
bash PLMs_cmds/run_blastp.sh -q ../data/db/astral.fa  -t ../data/db/astral.fa  -k 1000 -p 1000
# ... repeat for psiblast, hhblits, diamond, mmseq2, near, plm, tmvec, dctdomain
bash PLMs_cmds/run_dhr.sh    -q ../data/db/astral.tsv -t ../data/db/astral.tsv -k 1000 -p 1000
```

**Run sanity check:**

```bash
python sanity_check/check_pert_doublen.py
```

Output saved to `results/check_pert_doublen/`.

---

### Experiment 4 — Similarity Monotonicity

Tests whether similarity scores decrease monotonically as query sequences are progressively truncated.

**Run search methods:**

```bash
source PLMs_cmds/.env

# Run for each query in {astral.fa, astral_trunchalf.fa, astral_truncqrt.fa}; target: astral.fa
# -k/-p: see table above (dctdomain: -k 3000 -p 1000; all others: -k 1000 -p 1000)
bash PLMs_cmds/run_blastp.sh -q ../data/db/astral.fa  -t ../data/db/astral.fa  -k 1000 -p 1000
# ... repeat for psiblast, hhblits, diamond, mmseq2, near, plm, tmvec, dctdomain
bash PLMs_cmds/run_dhr.sh    -q ../data/db/astral.tsv -t ../data/db/astral.tsv -k 1000 -p 1000
```

**Run sanity check:**

```bash
python sanity_check/check_pert_truncation.py
```

Output saved to `results/check_pert_truncation/`.

---

### Experiment 5 — Decoy Sensitivity

Evaluates whether methods can distinguish true homologs from permuted-data decoys (sequences with destroyed biological signal).

**Run search against a combined database of standard and shuffled sequences:**

```bash
source PLMs_cmds/.env

# Query: astral.fa | Target: astral_shuf_ori.fa
# -k/-p: see table above (dctdomain: -k 91062 -p 30354; all others: -k 30354 -p 30354)
bash PLMs_cmds/run_blastp.sh -q ../data/db/astral.fa  -t ../data/db/astral_shuf_ori.fa  -k 30354 -p 30354
# ... repeat for psiblast, near, plm, tmvec, dctdomain
bash PLMs_cmds/run_dhr.sh    -q ../data/db/astral.tsv -t ../data/db/astral_shuf_ori.tsv -k 30354 -p 30354
```

**Run sanity check:**

```bash
python sanity_check/check_perm_data.py
```

Output saved to `results/check_perm_data/`.

---

### Experiment 6 — Representation Reliability

Tests whether PLM-based methods produce consistent representations by comparing standard embeddings against permuted-model variants.

**Run standard search against database (baseline):**

We directly reuse the search results obtained from Experiment 5.

**Run permuted-model search:**

```bash
# Query: astral.fa | Target: astral.fa
# -k/-p: see table above (dctdomain: -k 45531 -p 15177; all others: -k 15177 -p 15177)
bash PLMs_cmds/run_perm_plm.sh -q ../data/db/astral.fa  -t ../data/db/astral.fa  -k 15177 -p 15177
# ... repeat for tmvec, dctdomain
bash PLMs_cmds/run_perm_dhr.sh -q ../data/db/astral.tsv -t ../data/db/astral.tsv -k 15177 -p 15177
```

**Run sanity check:**

```bash
python sanity_check/check_perm_model.py
```

Output saved to `results/check_perm_model/`.

---

### Overall Performance Summary

After running all six experiments, generate the combined bubble plot:

```bash
python sanity_check/overall_performance.py
```

Output saved to `results/overall_performance/overall_performance_bubble.pdf`; the value behind every bubble is in `results/overall_performance/data/metrics.csv`.
