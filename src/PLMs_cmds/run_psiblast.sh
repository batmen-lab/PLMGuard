set -e
# PSI-BLAST: iterated profile search. Modelled on run_blastp.sh -- same BLOSUM62 / Q11R1
# gap parameters and the same huge -evalue, so the only difference from BLASTp is the
# profile iteration. The parser keeps each query's final round (see parse_psiblast_data).
QUERY_FA_PATH=
TARGET_FA_PATH=
DB_KHITS=15177
PARSER_KHITS=15177
EVALUE=10000000000
NUM_ITERATIONS=${PSIBLAST_NUM_ITERATIONS:-3}

while getopts "q:t:k:p:" opt; do
    case $opt in
        q) QUERY_FA_PATH="$OPTARG" ;;
        t) TARGET_FA_PATH="$OPTARG" ;;
        k) DB_KHITS="$OPTARG" ;;
        p) PARSER_KHITS="$OPTARG" ;;
        *)
            echo "Usage: bash $0 -q <fasta_file_name> -t <query_target_fasta_path> [-k <db_khits>] [-p <parser_khits>]"
            exit 1
            ;;
    esac
done

if [[ -z "$QUERY_FA_PATH" ]]; then
    echo "Error: Missing required argument -q <fasta_file_name>"
    exit 1
fi

echo "============init env start============"
echo "Using the BASE_DIR: $BASE_DIR"
echo "Using the DATA_DIR: $DATA_DIR"
echo "Using the TEMP_DIR: $TEMP_DIR"
echo "Using the number of workers: $PSIBLAST_NUM_PARALLEL"
echo "Using iterations: $NUM_ITERATIONS"
if [ -z "$BASE_DIR" ]; then
    echo "Error: Data paths are not set. Please set it by 'source PLMs_cmds/.env' before running the script."
fi

export PATH="$(dirname $PSIBLAST_PYTHON_PATH):$PATH"
echo "Python executable: $(which python)"
echo "=============init env end ==========="

query_basename="$(basename "$QUERY_FA_PATH" .fa)"
target_basename="$(basename "$TARGET_FA_PATH" .fa)"

TEMP_DATA_SPLIT_DIR="$TEMP_DIR/${query_basename}_batch"
OUTPUT_DIR="$TEMP_DIR/result_psiblast_${query_basename}_to_${target_basename}"
if [ "$DB_KHITS" -lt "$PARSER_KHITS" ]; then
    echo "Assertion failed: DB_KHITS ($DB_KHITS) must be >= PARSER_KHITS ($PARSER_KHITS)" >&2
    exit 1
fi

set_psiblast_target_db_path() {
    echo "============start generating target DB path ============"
    target_basename=$(basename "${TARGET_FA_PATH%.fa}")
    # Same BLAST database as run_blastp.sh -- reused rather than rebuilt.
    PSIBLAST_TARGET_DB_DIR="$BASE_DIR/data/db/db_${target_basename}_blastp"
    PSIBLAST_TARGET_DB_PATH="${PSIBLAST_TARGET_DB_DIR}/${target_basename}_db"
    if [ ! -d "$PSIBLAST_TARGET_DB_DIR" ]; then
        echo "Creating BLAST database for ${target_basename}..."
        mkdir -p "$PSIBLAST_TARGET_DB_DIR"
        makeblastdb -in $TARGET_FA_PATH -parse_seqids -dbtype prot -out "$PSIBLAST_TARGET_DB_PATH" \
        || { echo "makeblastdb failed"; exit 1; }
    else
        echo "Database for ${target_basename} already exists. Skipping creation."
    fi
}

set_psiblast_target_db_path

echo "============start splitting============"
if [ ! -d ${TEMP_DATA_SPLIT_DIR} ]; then
    python $BASE_DIR/src/utils/split_fasta_batches.py --fasta_path $QUERY_FA_PATH --output_dir $TEMP_DATA_SPLIT_DIR \
    || { echo "Batch split failed"; exit 1; }
else
    echo "FASTA already split into batches. Skipping this step."
fi

echo "============start psiblast batch query============"
N=0
BATCHES=("$TEMP_DATA_SPLIT_DIR"/*.fa)
mkdir -p "$OUTPUT_DIR"

for batch in "${BATCHES[@]}"; do
    out="$OUTPUT_DIR/$(basename "${batch%.fa}").out"
    if [ -s "$out" ]; then echo "skip done batch: $batch"; continue; fi
    {
        echo "Processing batch: $batch"
        psiblast \
            -num_iterations $NUM_ITERATIONS \
            -num_alignments 0 \
            -num_descriptions $DB_KHITS \
            -gapopen 11 \
            -gapextend 1 \
            -evalue $EVALUE \
            -matrix BLOSUM62 \
            -comp_based_stats 1 \
            -db $PSIBLAST_TARGET_DB_PATH \
            -query "$batch" \
            -max_hsps 1 \
            > "$out" || { echo "psiblast failed: ${batch}"; exit 1; }
    } &

    let N=N+1
    if [[ $N -ge ${PSIBLAST_NUM_PARALLEL:-10} ]]; then
        wait
        N=0
    fi
done
wait

echo "============parse query target scores from original output files============"
python $BASE_DIR/src/utils/parser.py --data_type psiblast --input_path $OUTPUT_DIR --save_path $DATA_DIR --max_hits $PARSER_KHITS \
|| { echo "Parsing info failed"; exit 1; }
echo "============psiblast query completed============"
