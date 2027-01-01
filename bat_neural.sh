cd "$(dirname "$0")"
while ! grep -q CLASSICAL_DONE logs/battery.txt; do sleep 30; done
for spec in "aa 1" "paper 1" "gan 1" "hard0.25 1" "hard1 1" "hard4 1"; do set -- $spec; t=$1; s=$2
  while [ ! -f models/${t}_s${s}.pt ]; do sleep 30; done
  [ -f results/battery/${t}_s${s}.json ] && continue
  if [ $t = gan ]; then python3 export.py gan $s weights/gan_s$s.bin; arch=gan; else python3 export.py $t $s weights/${t}_s$s.bin; arch=anc; fi
  key=$(python3 -c "import export;print(export.key_hex(7))")
  python3 battery.py "${t}_s${s}" "./nngen $arch weights/${t}_s$s.bin $key 0" >> logs/battery.txt 2>&1
done
echo NEURAL_DONE >> logs/battery.txt
