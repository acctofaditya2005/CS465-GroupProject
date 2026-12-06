#!/usr/bin/env bash
set -euo pipefail
export LC_ALL=C

cd "$(dirname "${BASH_SOURCE[0]}")"

TRIALS="${1:-20}"
WARMUPS="${2:-1}"
THREAD_COUNTS=(1 2 4 8 16)
MATRIX_SIZE="${N:-1024}"
if (( $# > 2 )); then
    BLOCK_SIZES=("${@:3}")
else
    BLOCK_SIZES=(8 16 32 64 128)
fi
SOURCE="openmp_blocked.c"
EXECUTABLE="./openmp_blocked"
CSV="openmp_blocked_results.csv"
NODE="$(hostname -s)"

if ! [[ "$TRIALS" =~ ^[1-9][0-9]*$ && "$WARMUPS" =~ ^[0-9]+$ ]]; then
    echo "Usage: bash $0 [positive_trials] [nonnegative_warmups] [block_size ...]" >&2
    exit 1
fi

if ! [[ "$MATRIX_SIZE" =~ ^[1-9][0-9]*$ ]]; then
    echo "N must be a positive integer." >&2
    exit 1
fi

for block in "${BLOCK_SIZES[@]}"; do
    if ! [[ "$block" =~ ^[1-9][0-9]*$ ]] || (( block > MATRIX_SIZE )); then
        echo "Each block size must be an integer between 1 and $MATRIX_SIZE." >&2
        exit 1
    fi
done

if [[ "$NODE" != "zeus-1" && "$NODE" != "zeus-2" ]]; then
    echo "WARNING: Running on $NODE, not zeus-1 or zeus-2." >&2
fi

if [[ ! -f "$SOURCE" ]]; then
    echo "ERROR: Cannot find $SOURCE in $(pwd)." >&2
    exit 1
fi

echo "Compiling $SOURCE with -O0 and OpenMP (matrix size ${MATRIX_SIZE}x${MATRIX_SIZE})..."
make -B N="$MATRIX_SIZE" openmp_blocked

# Verify every tile size with one thread, then verify each thread count using
# the first tile size. This avoids recalculating the expensive reference matrix
# for every possible combination while checking both tile boundaries and
# OpenMP's parallel work distribution.
first_block="${BLOCK_SIZES[0]}"
for block in "${BLOCK_SIZES[@]}"; do
    echo "Checking correctness with block size $block and 1 thread..."
    verify_output="$("$EXECUTABLE" 1 "$block" --verify)"
    if ! grep -Fq 'Reference validation: PASS (0 mismatches)' <<< "$verify_output"; then
        echo "$verify_output" >&2
        echo "ERROR: Verification failed for block size $block; no CSV was written." >&2
        exit 1
    fi
done
for threads in "${THREAD_COUNTS[@]:1}"; do
    echo "Checking correctness with block size $first_block and $threads thread(s)..."
    verify_output="$("$EXECUTABLE" "$threads" "$first_block" --verify)"
    if ! grep -Fq 'Reference validation: PASS (0 mismatches)' <<< "$verify_output"; then
        echo "$verify_output" >&2
        echo "ERROR: Verification failed for $threads threads; no CSV was written." >&2
        exit 1
    fi
done
echo "Correctness verification passed for the selected block sizes and thread counts."

# Warm up every block-size/thread-count configuration.
for block in "${BLOCK_SIZES[@]}"; do
    for threads in "${THREAD_COUNTS[@]}"; do
        for ((w=1; w<=WARMUPS; w++)); do
            "$EXECUTABLE" "$threads" "$block" >/dev/null
        done
    done
done

# Store every block-size/thread-count combination in each trial round.
printf 'trial,block_size,threads,execution_time_seconds,checksum,node\n' > "$CSV"
expected_checksum=""
configurations=()
for block in "${BLOCK_SIZES[@]}"; do
    for threads in "${THREAD_COUNTS[@]}"; do
        configurations+=("${block}:${threads}")
    done
done

measurements_per_trial="${#configurations[@]}"
echo "Starting $TRIALS trial(s): ${#BLOCK_SIZES[@]} block size(s) x ${#THREAD_COUNTS[@]} thread count(s) on $NODE..."
for ((trial=1; trial<=TRIALS; trial++)); do
    order=("${configurations[@]}")
    # Fisher-Yates shuffle of all configurations within this round.
    for ((i=${#order[@]}-1; i>0; i--)); do
        j=$((RANDOM % (i+1)))
        temp="${order[i]}"
        order[i]="${order[j]}"
        order[j]="$temp"
    done

    for configuration in "${order[@]}"; do
        IFS=: read -r block threads <<< "$configuration"
        output="$("$EXECUTABLE" "$threads" "$block")"
        actual_threads="$(awk '/^Threads:/ {print $2; exit}' <<< "$output")"
        actual_block="$(awk '/^Block size:/ {print $3; exit}' <<< "$output")"
        seconds="$(awk '/^Execution time:/ {print $3; exit}' <<< "$output")"
        checksum="$(awk '/^Checksum:/ {print $2; exit}' <<< "$output")"

        if [[ "$actual_threads" != "$threads" ||
              "$actual_block" != "$block" ||
              ! "$seconds" =~ ^[0-9]+([.][0-9]+)?$ ||
              ! "$checksum" =~ ^[0-9]+$ ]]; then
            echo "$output" >&2
            echo "ERROR: Could not parse benchmark output." >&2
            exit 1
        fi

        if [[ -z "$expected_checksum" ]]; then
            expected_checksum="$checksum"
        elif [[ "$checksum" != "$expected_checksum" ]]; then
            echo "ERROR: Checksum changed at trial $trial, block $block, $threads threads." >&2
            exit 1
        fi

        printf '%d,%d,%d,%s,%s,%s\n' \
            "$trial" "$block" "$threads" "$seconds" "$checksum" "$NODE" >> "$CSV"
        printf 'Trial %2d/%d | block %3d | %2d threads | %s seconds\n' \
            "$trial" "$TRIALS" "$block" "$threads" "$seconds"
    done
done

echo
echo "Complete: $((TRIALS * measurements_per_trial)) measurements saved in $CSV"
