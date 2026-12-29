#!/bin/bash
# M6 (Drones revision): rerun of the 10%-insider ns-3 cells with the delay / control-overhead columns
# (delay_mean_ms, delay_p50_ms, delay_p95_ms, ctl_bps_node). Same seeds and arguments as geo_campaign5.sh (rfc, rfcw)
# and geo_campaign6_ru.sh (rfct, rfcg); delivery is bit-identical to the archived rows. Resume-safe.
cd ~/ns-3-geotrust
export LD_LIBRARY_PATH=$HOME/ns-3-geotrust/build/lib
B=$HOME/ns-3-geotrust/build/scratch/ns3.48-geotrust_attack-optimized
OUT=~/geotrust_ns3_delay.csv
RU="--ruModel=1 --collF=2 --persist=6 --ttl=2 --fw=2"
have() {
  [ -f "$1" ] && awk -F, -v m="$2" -v a="$3" -v s="$4" 'NR>1 && $6==m && $9==a && $2==s {found=1} END {exit !found}' "$1"
}
jobs=()
for s in $(seq 1 20); do
  for a in none forge claim fakelinks stealth wormhole shrink; do
    for m in rfc rfcw; do
      have $OUT $m $a $s || jobs+=("$B --mpr=$m --fpolicy=zero --attack=$a --n=30 --seed=$s --run=$s --qmin=0 --summary=$OUT")
    done
    have $OUT rfct $a $s || jobs+=("$B --mpr=rfct $RU --fpolicy=zero --attack=$a --n=30 --seed=$s --run=$s --qmin=0 --summary=$OUT")
    have $OUT rfcg $a $s || jobs+=("$B --mpr=rfcg $RU --pendFirst=1 --fpolicy=zero --attack=$a --n=30 --seed=$s --run=$s --qmin=0 --summary=$OUT")
  done
done
echo "runs to do: ${#jobs[@]}"
printf '%s\n' "${jobs[@]}" | xargs -P 8 -I{} bash -c '{} > /dev/null 2>&1'
echo CAMPAIGN7_DONE
