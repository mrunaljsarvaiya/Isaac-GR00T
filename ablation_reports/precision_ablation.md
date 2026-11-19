# DexJoCo demonstration-precision ablation — results

**Question:** does the precision of demonstrations limit downstream policy performance, and
where does it stop mattering?

**Method:** structured, measured-magnitude error injected into the 16 hand joint targets
(action dims 9:25) of three DexJoCo single-arm tasks; per-task GR00T-N1.7 policies retrained
from scratch on the corrupted data (batch 128 x 7,500 steps, identical recipe to baseline);
closed-loop evaluation at **n=150 episodes per cell**, 4 envs, seed 0.

Noise is injected in **joint space** with a per-joint sigma vector **measured from the deployed
GeoRT retargeting checkpoint** (`results/geort_calibration/`), not assumed. Dose `s` scales that
vector: L0 = 0, L1 = 0.5 (~2.2 deg mean over the finger joints), L2 = 1.0 (~4.4 deg, ~10 mm
tracking error), L3 = 2.0 (~8.9 deg). All 9 corrupted variants were trained; L0 was re-measured.

---

## Headline result: a threshold between 2.2 and 4.4 degrees

Pooled over the three tasks (n = 450-451 per level):

| dose | mean joint error | success | 95% CI |
|---|---|---|---|
| **L0** (clean) | 0 deg | **65.2%** | [60.7, 69.4] |
| **L1** | 2.2 deg | **65.8%** | [61.3, 70.0] |
| **L2** | 4.4 deg | **54.9%** | [50.3, 59.4] |
| **L3** | 8.9 deg | **44.6%** | [40.0, 49.2] |

| comparison | delta | p |
|---|---|---|
| L0 vs L1 | **+0.6 pts** | 0.85 (no difference) |
| L1 vs L2 | **-10.9 pts** | 8.4e-04 |
| L2 vs L3 | **-10.3 pts** | 2.0e-03 |

**Demonstration error of ~2.2 deg costs nothing measurable; ~4.4 deg costs ~10 points; ~8.9 deg
costs ~20.** The curve is flat from L0 to L1 and falls from L1 onward, so the precision level
beyond which performance stops improving lies **between L1 and L2** -- in tracking-error terms,
somewhere between roughly 5 mm and 10 mm. Resolution is limited to that bracket: no dose was
tested inside it.

## Per task

| task | L0 | L1 | L2 | L3 |
|---|---|---|---|---|
| pick_bucket | 69.5% [62-76] | 68.7% [61-76] | 65.3% [57-72] | 43.3% [36-51] |
| water_plant | 80.0% [73-86] | 89.3% [83-93] | 72.7% [65-79] | 48.7% [41-57] |
| hammer_nail | 46.0% [38-54] | 39.3% [32-47] | 26.7% [20-34] | 41.7% [34-50] |

- **pick_bucket** is monotone and tolerant: flat through L2 (-4.2 pts, n.s.), then collapses at
  L3 (-26.2 pts vs L0, p<1e-4). Its threshold sits *above* L2.
- **water_plant** L1 scores **above** L0 (+9.3 pts, p=0.025), then falls sharply (L1->L2 -16.7 pts,
  p=2e-4). The L1 gain is nominally significant but is one of many comparisons made here and
  should not be read as established. It is, however, the direction DART and MimicGen report for
  small action noise, so it is worth a replication before being dismissed.
- **hammer_nail** remains the anomaly: L0 46.0 -> L1 39.3 -> L2 26.7 is a monotone decline, but
  **L3 rebounds to 41.7%**, statistically indistinguishable from L0 (p=0.45). Candidate
  explanations, neither verified: lowest clean baseline (floor effect), and the heaviest
  joint-limit reflection of any task -- the demos hold index abduction `j0` pinned at its upper
  stop for 54.7% of frames, so 30-37% of perturbations on that joint are folded rather than
  applied as drawn, and its L3 noise is the least faithful to the intended model.

Excluding hammer_nail, the two well-behaved tasks pool to 74.8% / 79.0% / 69.0% / 46.0%.

## What is and is not established

- **Established:** degradation from L1 to L2 and from L2 to L3 (pooled, both p < 0.002);
  no measurable cost at L1 (pooled).
- **Not established:** where inside the 2.2-4.4 deg bracket the knee sits; whether the
  water_plant L1 improvement is real; why hammer_nail rebounds at L3.
- **Single seed.** Every cell is one training run. Differences between cells include
  training-seed variance, which was not measured. Evaluation noise is quantified (n=150);
  training noise is not.

---

## Supporting evidence

**Training integrity.** All six variants: 7,500/7,500 steps, exit 0, **zero [ORIENT] failures**.
Final training loss is monotone in dose for every task (L0 0.052-0.063 < L2 0.066-0.073 <
L3 0.082-0.090), confirming the corruption reached the model.

**Convergence.** Open-loop MSE is flat between checkpoints 5,000 and 7,500 for every variant, so
no run was still improving at the cutoff. The fixed-step comparison is fair; "noisier data
converges more slowly" is ruled out as an explanation.

**Open-loop MSE is not evidence of degradation.** It is computed against each variant's *own*
corrupted dataset, so noisier targets are mechanically less predictable. It confirms the noise
landed; it says nothing about policy quality.

## Methodological notes

**n=25 was not sufficient and would have produced a wrong answer.** An earlier pass at n=25 gave
pooled L0 70.7% / L2 52.0% / L3 **58.7%** -- non-monotone, with L3 above L2. At n=150 the L3 cell
moved **-14.1 points**. Per-task Wilson half-widths at n=25 are ~19 points.

**L0 was re-measured at n=150 rather than reusing the earlier baselines.** This mattered: the
original 25-episode figures were pick_bucket 80% and hammer_nail 56%, versus 69.5% and 46.0% at
n=150. Reusing them would have overstated the degradation by ~10 points on two of three tasks.

**Episodes are not paired.** `rollout_policy.py:319` seeds only the initial reset (seed+i per
sub-env); later episodes autoreset unseeded, and episode length depends on the policy, so the RNG
stream diverges. Beyond the first `n_envs` episodes the dose levels do not face an identical
scenario set. Comparisons here are unpaired, and scenario variance adds to the binomial.
A paired design would need the rollout loop patched to seed every reset by episode index.

**Images were not re-rendered.** Only actions are corrupted; the recorded observations still show
the clean trajectory. This measures sensitivity to *imprecise demonstration labels*, and at L3
implies a visual/proprioceptive mismatch. Neither dataset stores sim state or seeds, so corrupted
demos cannot be re-simulated.
