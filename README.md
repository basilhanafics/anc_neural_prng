# Neural PRNG training objectives: code and results

Code, result files and figure scripts for the manuscript
"Security Analysis of Adversarial Training Objectives for Neural Pseudorandom Number Generators".

## Quick start on Google Colab
Open `colab_reproduce.ipynb` in Colab, put this zip in the top folder of your Google Drive and run the cells in order.
Everything runs on the CPU. Results are written to Drive and every script skips finished runs, so an interrupted session can be resumed.

## Quick start on your own machine
```bash
pip install torch numpy scipy matplotlib cryptography
python reproduce_objectives.py            # Part A: comparison of training objectives (Tables 9-11, Figures 5-6)
python reproduce_single_network.py        # Part B: single-network ANC generators and reproductions (Tables 2-8, Figures 1-4)
```
Add `--quick` to Part A for 3 seeds per objective. For the TestU01 batteries build TestU01
(https://github.com/umontreal-simul/TestU01-2009), compile the harness and add `--smallcrush` (Part A) or `--batteries` (Part B):
```bash
gcc -O2 -o tu tu.c -I$TU/include -L$TU/lib -ltestu01 -lprobdist -lmylib -lm -Wl,-rpath,$TU/lib
gcc -O3 -o nngen nngen.c -lm
```
Trained models are not included because of their size. The scripts retrain them with fixed seeds.
The code finds its own folder automatically. Set the environment variable `ANC_ROOT` only if you run scripts from elsewhere.

## Files
| File | Purpose |
|---|---|
| `reproduce_objectives.py`, `reproduce_single_network.py` | drivers for Parts A and B (resumable) |
| `colab_reproduce.ipynb` | Colab notebook that runs both drivers and the batteries |
| `feistel/rf_train.py` | round-function architectures and training objectives (untrained, design loss, ANC, ANC + design, Bob-weight series, discriminative GAN, predictive GAN, predictive GAN + design, ANC with GAN optimiser settings) |
| `feistel/fe.py`, `feistel/diff.py`, `feistel/rf_eval.py` | Feistel generator and the consecutive-counter distinguisher (rounds needed to pass) |
| `feistel/stats.py`, `feistel/holm.py`, `feistel/figs_objectives.py` | statistics (Mann-Whitney, Cliff's delta, Spearman, Holm) and Figures 5-6 |
| `feistel/tstream.py`, `feistel/sc.sh` | stream a Feistel generator into TestU01 SmallCrush |
| `anc.py` | Alice, Bob and Eve, the ANC objective (`aa`), the Bob-only ablation (`paper`), the hardened objective (`hard`), counter-mode generator |
| `gan.py` | simplified counter-mode GAN baseline |
| `debernardi.py`, `deb_attacks.py`, `deb_repo.py` | re-implementation of the De Bernardi et al. generator, its attacks, and a port of the released repository code |
| `lstm_prng.py`, `lstm_tests.py` | re-implementation of the LSTM generator and its tests |
| `prop2.py`, `prop2b.py` | check of Proposition 2 |
| `gens.py`, `attacks.py`, `evaluate.py` | generator interface, next-block attack, gradient key recovery, post-hoc Eve, diffusion |
| `kr50.py`, `keyrec_analysis.py`, `extraction.py` | key recovery over 40 targets, scaling and key landscape, extraction rules |
| `tu.c`, `battery.py`, `stream.py`, `export.py`, `nngen.c` | TestU01 harness and C streamer for the single-network generators |
| `throughput.py`, `results_v3.py`, `summarize.py` | throughput, summaries and Figures 1-4 |

`results/` holds every result file used in the manuscript (Part A in `results/feistel/`, including the raw SmallCrush reports).
