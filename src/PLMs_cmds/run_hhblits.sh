set -e
# HHblits: iterated HMM-HMM profile search.

QUERY_FA_PATH=
TARGET_FA_PATH=
DB_KHITS=15177
PARSER_KHITS=15177
EVALUE=10000000000
NUM_ITERATIONS=${HHBLITS_NUM_ITERATIONS:-2}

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
echo "Using the number of workers: $HHBLITS_NUM_PARALLEL"
echo "Using iterations: $NUM_ITERATIONS"
if [ -z "$BASE_DIR" ]; then
    echo "Error: Data paths are not set. Please set it by 'source PLMs_cmds/.env' before running the script."
fi

export HHLIB="${HHLIB:?HHLIB must point at the hh-suite install (contains data/cs219.lib)}"
export PATH="$(dirname $HHBLITS_PYTHON_PATH):$PATH"
echo "HHLIB: $HHLIB"
echo "=============init env end ==========="

query_basename="$(basename "$QUERY_FA_PATH" .fa)"
target_basename="$(basename "$TARGET_FA_PATH" .fa)"

TEMP_DATA_SPLIT_DIR="$TEMP_DIR/${query_basename}_batch"
OUTPUT_DIR="$TEMP_DIR/result_hhblits_${query_basename}_to_${target_basename}"

set_hhblits_target_db_path() {
    echo "============start generating target DB ============"
    HHBLITS_TARGET_DB_DIR="$BASE_DIR/data/db/db_${target_basename}_hhblits"
    HHBLITS_TARGET_DB_PATH="${HHBLITS_TARGET_DB_DIR}/${target_basename}"
    if [ ! -f "${HHBLITS_TARGET_DB_PATH}_cs219.ffdata" ]; then
        echo "Building hh-suite database for ${target_basename}..."
        mkdir -p "$HHBLITS_TARGET_DB_DIR"
        
        awk '/^>/{id=substr($1,2); gsub(/\./,"-",id); print ">"id; next}{print}' "$TARGET_FA_PATH" \
            > "${HHBLITS_TARGET_DB_DIR}/${target_basename}_ids.fa"
        ffindex_from_fasta -s "${HHBLITS_TARGET_DB_PATH}_a3m.ffdata" \
            "${HHBLITS_TARGET_DB_PATH}_a3m.ffindex" \
            "${HHBLITS_TARGET_DB_DIR}/${target_basename}_ids.fa" \
            || { echo "ffindex_from_fasta failed"; exit 1; }
        cstranslate -f -x 0.3 -c 4 -I a3m \
            -i "${HHBLITS_TARGET_DB_PATH}_a3m" \
            -o "${HHBLITS_TARGET_DB_PATH}_cs219" \
            -A "$HHLIB/data/cs219.lib" -D "$HHLIB/data/context_data.lib" \
            || { echo "cstranslate failed"; exit 1; }
        echo "hh-suite database built at $HHBLITS_TARGET_DB_PATH"
    else
        echo "Database for ${target_basename} already exists. Skipping creation."
    fi
}

set_hhblits_target_db_path

echo "============start splitting============"
if [ ! -d ${TEMP_DATA_SPLIT_DIR} ]; then
    python $BASE_DIR/src/utils/split_fasta_batches.py --fasta_path $QUERY_FA_PATH --output_dir $TEMP_DATA_SPLIT_DIR \
    || { echo "Batch split failed"; exit 1; }
else
    echo "FASTA already split into batches. Skipping this step."
fi

echo "============start hhblits batch query============"
mkdir -p "$OUTPUT_DIR"
# hhblits takes one query per invocation, so each batch file is walked sequence by
# sequence and its hits are concatenated into one .tab per batch.
N=0
BATCHES=("$TEMP_DATA_SPLIT_DIR"/*.fa)
WORK="$OUTPUT_DIR/.work"
mkdir -p "$WORK"

for batch in "${BATCHES[@]}"; do
    bname="$(basename "${batch%.fa}")"
    out="$OUTPUT_DIR/${bname}.tab"
    if [ -s "$out" ]; then echo "skip done batch: $bname"; continue; fi
    {
        tmp_out="$WORK/${bname}.partial"
        : > "$tmp_out"
        # split the batch into single-sequence files
        bdir="$WORK/$bname"
        rm -rf "$bdir"; mkdir -p "$bdir"
        awk -v d="$bdir" '/^>/{n=substr($1,2); f=d"/"n".fa"} {print > f}' "$batch"
        for q in "$bdir"/*.fa; do
            hhblits -i "$q" -d "$HHBLITS_TARGET_DB_PATH" \
                -o /dev/null -blasttab "$q.tab" \
                -n $NUM_ITERATIONS -e $EVALUE -E $EVALUE \
                -B $DB_KHITS -Z $DB_KHITS -b 1 -z 1 \
                -cpu 1 -v 0 2>/dev/null || true
            # Undo the '.'->'-' DB-key substitution on the target column so the parser sees
            # real ASTRAL ids. Only column 2 is touched: query ids never contain '-'.
            [ -s "$q.tab" ] && awk 'BEGIN{OFS="\t"} {gsub(/-/,".",$2); print}' "$q.tab" >> "$tmp_out"
        done
        mv "$tmp_out" "$out"
        rm -rf "$bdir"
        echo "done batch: $bname"
    } &

    let N=N+1
    if [[ $N -ge ${HHBLITS_NUM_PARALLEL:-14} ]]; then
        wait
        N=0
    fi
done
wait
rm -rf "$WORK"

echo "============parse query target scores from original output files============"
python $BASE_DIR/src/utils/parser.py --data_type hhblits --input_path $OUTPUT_DIR --save_path $DATA_DIR --max_hits $PARSER_KHITS \
|| { echo "Parsing info failed"; exit 1; }
echo "============hhblits query completed============"
