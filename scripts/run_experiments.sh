#!/usr/bin/env bash
# Launch a group of experiments x seeds, N_PARALLEL at a time (each run uses ~2.5 CPU cores:
# 4 env subprocesses + 2 torch threads). Logs go to runs/<name>/seed<k>.log.
#
#   scripts/run_experiments.sh table2              # Peng Table II  (lstm_rand, ff_norand, ff_rand, ff_hist_rand)
#   scripts/run_experiments.sh lstm                # LSTM controls (memory / omniscient critic / no rand)
#   scripts/run_experiments.sh ablation            # Peng Table III (LSTM policies)
#   scripts/run_experiments.sh strategies          # Josifovski strategies
#   scripts/run_experiments.sh tasks               # other tasks: Reach + Slide x (ff_norand, ff_rand, lstm_rand)
#   scripts/run_experiments.sh tasks_reach         #   only Reach (negative control) / tasks_slide: only Slide
#   scripts/run_experiments.sh tricks              # what each RDPG stabilizer brings to lstm_rand (leave-one-out,
#                                                  # plain, plain + norm); the lstm_rand reference comes from table2
#   PROFILE=gpu N_PARALLEL=2 SEEDS="0 1" scripts/run_experiments.sh table2   # Kaggle GPU
#   SEEDS="0 1" N_PARALLEL=3 EXTRA="stages.0.timesteps=5e5" scripts/run_experiments.sh table2
#   SKIP="lstm_rand:0" scripts/run_experiments.sh table2    # skip config:seed pairs (e.g. already running)
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
SEEDS=${SEEDS:-"0 1 2 3"}
N_PARALLEL=${N_PARALLEL:-4}
export EXTRA=${EXTRA:-}
export PROFILE=${PROFILE:-}        # e.g. PROFILE=gpu
export GPUS=${GPUS:-}
SKIP=${SKIP:-}              # e.g. GPUS="0 1" on Kaggle T4 x2: jobs are spread round-robin

case "${1:-}" in
  table2)     CONFIGS="lstm_rand ff_norand ff_rand ff_hist_rand" ;;
  lstm)       CONFIGS="lstm_rand lstm_no_omniscient lstm_norand lstm_rand_plain" ;;
  ablation)   CONFIGS="ablation_fixed_timestep ablation_no_obs_noise ablation_fixed_link_mass ablation_fixed_friction" ;;
  strategies) CONFIGS="ideal2rand curriculum finetune" ;;
  tasks_reach) CONFIGS="reach_ff_norand reach_ff_rand reach_lstm_rand" ;;   # 2e5 steps each (short)
  tasks_slide) CONFIGS="slide_ff_norand slide_ff_rand slide_lstm_rand" ;;   # 2e6 steps each (long)
  tasks)      CONFIGS="reach_ff_norand reach_ff_rand reach_lstm_rand slide_ff_norand slide_ff_rand slide_lstm_rand" ;;
  tricks)     CONFIGS="lstm_rand_no_td3 lstm_rand_no_norm lstm_rand_no_randeps lstm_rand_no_clipl2 lstm_rand_no_gradclip lstm_rand_plain lstm_rand_plain_plus_norm" ;;
  *) CONFIGS="$*" ;;
esac
[ -z "$CONFIGS" ] && { echo "usage: $0 table2|lstm|ablation|strategies|tricks|tasks|tasks_reach|tasks_slide|<config names...>"; exit 1; }

read -r -a gpu_list <<< "$GPUS"
jobs=(); i=0
# Seed-major order: seed 0 of every config first, so a partial batch is already a complete comparison.
for s in $SEEDS; do for c in $CONFIGS; do
  [[ " $SKIP " == *" $c:$s "* ]] && continue
  g=""; [ ${#gpu_list[@]} -gt 0 ] && g=${gpu_list[$((i % ${#gpu_list[@]}))]}
  jobs+=("$c $s${g:+ $g}"); i=$((i + 1))   # no trailing blank: xargs -L treats it as a line continuation
done; done
printf '%s\n' "${jobs[@]}" | xargs -P "$N_PARALLEL" -L 1 bash -c '
  c=$0; s=$1; [ -n "${2:-}" ] && export CUDA_VISIBLE_DEVICES=$2; mkdir -p runs/$c
  echo "[start] $c seed$s"
  '"$PY"' scripts/train.py --config $c.yaml --seed $s ${PROFILE:+--profile $PROFILE} ${EXTRA:+--set $EXTRA} > runs/$c/seed$s.log 2>&1 \
    && echo "[done ] $c seed$s" || echo "[FAIL ] $c seed$s (see runs/$c/seed$s.log)"'
