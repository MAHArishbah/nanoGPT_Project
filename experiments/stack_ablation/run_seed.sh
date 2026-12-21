#!/usr/bin/env bash
cd "$(dirname "$0")"
seed=$1
P="$HOME/.ml_researcher/lab_venv/bin/python -I stack_exp.py --threads 2"
for arm in "A:" "B:--qk-norm --vres" "C:--qk-norm --vres --opt muon --sched wsd" \
           "D:--qk-norm --vres --opt muon --sched wsd --moe" "M:--opt muon --sched wsd" \
           "E:--qk-norm --vres --opt muon --sched wsd --relu2"; do
  n=${arm%%:*}; f=${arm#*:}
  [ -s "res_${n}_${seed}.json" ] && continue
  echo "$(date +%T) $n $seed $( $P $f --seed $seed --out res_${n}_${seed}.json.tmp 2>&1 | tail -1 )" \
    && [ -s "res_${n}_${seed}.json.tmp" ] && mv "res_${n}_${seed}.json.tmp" "res_${n}_${seed}.json"
done
echo "DONE $seed"
