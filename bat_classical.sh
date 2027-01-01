cd "$(dirname "$0")"
for g in "AES-128-CTR|aes:11" "MT19937|MT19937:11" "PCG64|PCG64:11" "LCG-32|lcg:11" "OS urandom|urandom:0"; do L=${g%%|*}; S=${g##*|}; python3 battery.py "$L" "python3 stream.py $S" >> logs/battery.txt 2>&1; done
echo CLASSICAL_DONE >> logs/battery.txt
