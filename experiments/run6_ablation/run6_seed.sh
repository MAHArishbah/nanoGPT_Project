#!/usr/bin/env bash
cd "$(dirname "$0")"
mkdir -p results
seed=$1
P="$HOME/.ml_researcher/lab_venv/bin/python -I run6_ablation.py --threads 2"
D="--qk-norm --vres --opt muon --sched wsd --moe"
for arm in \
  "D:$D" \
  "D5:$D --n-layer 5" \
  "D7:$D --n-layer 7" \
  "G:$D --gated-attn" \
  "R1:$D --muon-scale rms --muon-lr 1e-3" \
  "R3:$D --muon-scale rms --muon-lr 3e-3" \
  "Lcat:$D --loop cat" \
  "Ladd:$D --loop add"; do
  n=${arm%%:*}; f=${arm#*:}
  [ -s "results/res_${n}_${seed}.json" ] && continue
  echo "$(date +%T) $n $seed $( $P $f --seed $seed --out results/res_${n}_${seed}.json.tmp 2>&1 | tail -1 )" \
    && [ -s "results/res_${n}_${seed}.json.tmp" ] && mv "results/res_${n}_${seed}.json.tmp" "results/res_${n}_${seed}.json"
done
echo "DONE $seed"
