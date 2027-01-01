#!/bin/bash
cd "$(dirname "$0")"
while ! grep -q NB_DONE logs/nextblock.txt; do sleep 30; done
python3 evaluate.py nextblock chacha:0 100 >> logs/nextblock.txt 2>&1
echo CHACHA_DONE >> logs/nextblock.txt
