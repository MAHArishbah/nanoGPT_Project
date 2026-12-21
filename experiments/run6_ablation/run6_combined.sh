#!/usr/bin/env bash
# Combined arms: 14-layer stand-in (5 unique layers) + looping, and its iso-depth plain control.
# Waits until every run6_seed.sh has finished, so these runs never share the CPU with the main
# ablation (keeps tok/s and wall times comparable), then runs like run6_seed.sh (skips existing results).
cd "$(dirname "$0")"
mkdir -p results
seed=$1
while pgrep -f "bash run6_seed.sh" >/dev/null; do sleep 60; done
P="$HOME/.ml_researcher/lab_venv/bin/python -I run6_ablation.py --threads 2"
D="--qk-norm --vres --opt muon --sched wsd --moe"
for arm in \
  "L5cat:$D --n-layer 5 --loop cat --prelude 1 --recur 3 --coda 1" \
  "L5add:$D --n-layer 5 --loop add --prelude 1 --recur 3 --coda 1" \
  "D10:$D --n-layer 10"; do
  n=${arm%%:*}; f=${arm#*:}
  [ -s "results/res_${n}_${seed}.json" ] && continue
  echo "$(date +%T) $n $seed $( $P $f --seed $seed --out results/res_${n}_${seed}.json.tmp 2>&1 | tail -1 )" \
    && [ -s "results/res_${n}_${seed}.json.tmp" ] && mv "results/res_${n}_${seed}.json.tmp" "results/res_${n}_${seed}.json"
done
echo "DONE combined $seed"
