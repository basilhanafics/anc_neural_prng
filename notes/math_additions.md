# Mathematical additions for the revised manuscript (draft for review)

## A. Formal definitions

**Keyed generator.** Let F: {0,1}^κ × {0,1}^n → {0,1}^m be a keyed function. Its counter-mode generator, with key K and start counter c₀, outputs

G_K(c₀, q) = F_K(c₀) ‖ F_K(c₀+1) ‖ … ‖ F_K(c₀+q−1).

**PRF advantage.** For a distinguisher D making q queries,

Adv^prf_F(D) = | Pr[K ← U_κ : D^{F_K} = 1] − Pr[R ← Func(n,m) : D^R = 1] |.

**PRG advantage.** For the output of length ℓ = qm,

Adv^prg_G(D) = | Pr[D(G_K(c₀,q)) = 1] − Pr[D(U_ℓ) = 1] |.

Since counters are distinct, any PRG distinguisher yields a PRF distinguisher with the same advantage. So Adv^prg_G ≤ max_D Adv^prf_F, and a PRF break is the stronger result.

**Next-bit (next-block) prediction.** A predictor P that sees the first i blocks and outputs a guess for block i+1 has advantage

ε_P = Pr[P guesses a bit of block i+1 correctly] − 1/2.

By Yao's theorem, a predictor with advantage ε gives a distinguisher with advantage ε. Conversely, a distinguisher with advantage ε gives a predictor with advantage ε/ℓ. The empirical accuracies we report are therefore direct lower bounds on the generator's insecurity.
- Plain ANC: 94%, ε ≈ 0.44.
- ANC-Feistel at 48 rounds: 50.0%, ε within ±0.001.

**Data complexity of the consecutive-counter (differential) distinguisher.** Suppose an output bit, or a bit-flip indicator, has probability p = 1/2 + δ. A one-sided test at significance α and power 1−β needs about

n ≈ (z_α + z_β)² / (4δ²) samples.

With δ = 0.02 (a typical bias for the ANC-trained round function at 48 rounds) and α = 10⁻⁶, β = 0.01, this is n ≈ 31,000 counter pairs, about 1 MB of output. This is the cost figure to report for each round count, next to the z-scores.

## B. Proposition 1 (unchanged in substance)

ANC security, meaning Eve cannot recover the message from the ciphertext without the key, does not imply that C = A(m, K) is pseudorandom as a function of m.

The one-time-pad example stays. We now also have a measured mechanism: decryptability pushes Alice toward low input sensitivity (see the dose-response experiment).

## C. Proposition 2, case (c): piecewise-analytic networks (covers the LSTM generator)

**Setting.** Let g: [0, M] → ℝ be one output word of a network, as a function of a real offset input o. The network may be recurrent, unrolled over a fixed number of steps. It is built from affine maps, analytic activations (tanh, sigmoid) and piecewise-affine activations (ReLU, leaky ReLU). The emitted word is w(o) = ⌊g(o)⌋ mod 2^b.

**Lemma C1 (finite breakpoints).** g is analytic on [0, M] outside a finite set B of breakpoints.

*Proof.* By induction over the computation graph. Every pre-activation of a piecewise-affine unit is analytic on each piece of its input. An analytic function that is not identically zero has finitely many zeros on a compact interval. So each unit adds finitely many breakpoints on each piece. If a pre-activation is identically zero on a piece, it adds no breakpoint. Analytic activations preserve analyticity. ∎

For networks that are purely ReLU or leaky ReLU, the count can be bounded explicitly. If a layer of width m receives an input that is affine on p pieces, each unit's pre-activation crosses zero at most once per piece. So the layer's output has at most p(m+1) pieces, and the network has at most ∏_l (m_l + 1) pieces.

This worst-case bound is loose: it gives 31⁴ for De Bernardi's 4 × 30 generator, more than the 2^16 offsets. The manuscript should therefore report the measured fraction of offsets near a breakpoint, not only the bound.

**Proposition 2(c).** For every offset o with [o−1, o+1] ∩ B = ∅,

w(o+1) ≡ 2w(o) − w(o−1) + e(o)  (mod 2^b),

with |e(o)| ≤ ⌈ sup_{ξ ∈ [o−1, o+1]} |g''(ξ)| ⌉ + 2.

*Proof.* On a breakpoint-free interval, g is C². By the mean-value form of the second difference, g(o+1) − 2g(o) + g(o−1) = g''(ξ) for some ξ in (o−1, o+1). Writing ⌊g⌋ = g − r with r ∈ [0, 1), the rounding terms contribute r(o+1) − 2r(o) + r(o−1), which lies in (−2, 2). Reducing mod 2^b preserves the congruence. ∎

**Corollary.** The fraction of offsets where the recurrence can fail is at most 3|B|/M. In addition, where the units saturate (large |o| for tanh or sigmoid gates), g'' → 0, so the recurrence becomes exact. This matches what we measured:
- LSTM generator: holds for 99.91% and 99.97% of offsets in range, and 100% beyond it.
- De Bernardi generator: holds for 99.98% in range, and 100% beyond it.

Cases (a) piecewise-affine and (b) C² become special cases. In (a), g'' = 0 off B, so |e| ≤ 2. In (b), B = ∅.

## D. Luby–Rackoff framing for the Feistel construction

**Theorem (Luby–Rackoff 1988).** If each round function is an independently keyed PRF, then the 3-round Feistel network is a pseudorandom permutation, and 4 rounds give a strong PRP. Security degrades with q²/2^{n/2} for n-bit blocks. Patarin (CRYPTO 2004) shows that more rounds push security toward 2^n queries.

**How to use it honestly.** The theorem needs PRF round functions. Our neural round functions are demonstrably not PRFs: a single round has bias up to 0.5 and flips only 2–8% of output bits per input-bit flip. So the theorem does not apply. Our round counts are purely empirical measurements of how many rounds of a weak, non-PRF round function a Feistel network needs before our tests stop detecting it.

The paper should say exactly this. Citing Luby–Rackoff explains why many rounds of almost anything eventually look random, and therefore why statistical passes at high round counts say little about the learning.

**References to add.**
- M. Luby, C. Rackoff, "How to construct pseudorandom permutations from pseudorandom functions," SIAM J. Comput. 17(2), 1988.
- J. Patarin, "Security of random Feistel schemes with 5 or more rounds," CRYPTO 2004, LNCS 3152.
- A. C. Yao, "Theory and applications of trapdoor functions," FOCS 1982 (next-bit test).
