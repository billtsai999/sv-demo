# Design notes and experiment results

All numbers are from one development setup (one board, one owner, a handful of colleagues as impostors,
TTS voices as extra impostors). They show trends, not product-level accuracy.

**Drop ratio** (used below) = (same-condition score − cross-condition score) / (same-condition score − impostor score).
It measures how much of the owner/impostor gap is lost when the condition changes (0 = nothing lost),
independent of the absolute score scale.

## 0. Training data of the final model

| Data | Clips | Speakers | Use |
|---|---|---|---|
| Common Voice + VoxCeleb | 157,696 | 9,393 | many real speakers (phones, studios, videos) |
| Synthetic voices, re-recorded through the board | 42,424 | 874 | the target microphone at several places and distances |
| HI-MIA (OpenSLR 85) | 47,360 | 296 | real far-field speech (1 / 3 / 5 m microphone arrays) |
| **Total** | **247,480** | **10,563** | |

The synthetic part was made with the Python scripts `gen_tts.py` → `tts_play.py` / `dmic_record.py` →
`prep_tts.py` → `merge_tts.py`: 874 Piper TTS voices (`en_US-libritts_r-medium`) say the wake word, the clips are
played through a loudspeaker and recorded **by the board's own PDM microphone** in three rooms (two places at
home, an office meeting room) and at 5 / 40 / 80 cm, plus the clean digital clips. The same voice in every room
and at every distance is one speaker class, so the model learns that room and distance are not identity.

Adding the 80 cm recordings (v1xpd → v1xpd80), tested on synthetic voices **not used in training**:

| Enrolled → test | Owner pass, without 80 cm | with 80 cm |
|---|---|---|
| 5 cm → 80 cm | 21 % | **68 %** |
| 80 cm → 5 cm | 16 % | **70 %** |
| home → 80 cm | 26 % | **65 %** |

The impostor pass rate stayed around 0.2 %.

## 1. Distance: near (5 cm) vs. far (20–40 cm)

| Model | Distance drop ratio | Worst cross-distance owner score |
|---|---|---|
| v1xpd80: Common Voice + VoxCeleb + re-recorded synthetic voices | 0.20 | 0.620 |
| v1xpd80 + NAP (k = 3) | 0.15 | 0.749 |
| + HI-MIA far-field data in training | 0.14 | — |
| **+ HI-MIA + NAP (final)** | **0.12** | **0.766** |

**NAP (Nuisance Attribute Projection):** the main directions in which the *same utterance* recorded near
vs. far moves in embedding space are learned (top-3 eigenvectors of the near–far differences), and removed
from every embedding: `e <- e - U Uᵀ e`. In firmware this is 3 × 128 floats and a few dot products.

On the board (enroll at one distance, test at the other):

| Enrolled | Test | Mean score (enrolled voiceprint only) | Board pass |
|---|---|---|---|
| 5 cm | 20 cm | 0.791 | 3/5 |
| 5 cm | 20 cm, noise | 0.710 | 1/4 |
| 20 cm | 5 cm | 0.841 | 6/6 |
| 20 cm | 5 cm, noise | 0.806 | 4/4 |

Enrolling close to the microphone is the harder case.

## 2. Place: different rooms

Cross-place loss turned out to be mostly **how the person speaks** (louder, faster, Lombard effect in
noisy places), not the background noise itself: the model was already fairly invariant to additive noise,
and denoising / a noise-specific NAP did not help.

What helps is learning the owner's voice in the new place on the device:

- **Voiceprint bank** (up to 40 entries in RRAM): an accepted attempt that the enrolled voiceprint alone
  already scores >= 0.80, with clean speech and not similar to an existing entry, is stored.
  Score = max(score against enrolled voiceprint, score against enrolled voiceprint + mean of the 3 closest entries).
- **"It's me" button learning:** a rejected attempt scoring in [0.70, 0.80) can be confirmed with a button
  within 10 s and is stored as a *confirmed* entry.

## 3. Is button learning safe? (offline replay of 1062 recorded attempts)

Worst case simulated: an impostor holds the device and presses the button **every** time it is offered,
repeating all his recordings 3 times (1953 attempts), waiting long enough that the rate limit never stops him.

| Guard: enrolled-voiceprint score needed to learn | Owner passes (of 549) | Impostor entries learned | Impostors accepted |
|---|---|---|---|
| bank only (no button) | 203 / 266 * | — | 0 |
| 0.65 | — | 9 (scores rose to 0.92) | **yes** |
| 0.70 | 231 / 292 | 0 | 0 |
| **0.72 (chosen)** | **224 / 287** | **0** | **0** |
| 0.75 | 209 / 278 | 0 | 0 |

\* two enrollment sessions. The closest impostor (a TTS voice) scores 0.699 against the enrolled voiceprint,
so 0.70 would have no margin; 0.72 keeps ~80 % of the benefit with a 0.02 margin.
Without that guard (0.65) the attack works: once a few impostor entries are learned, the bank pulls
his scores above the threshold. A "say it again" variant (learn only if the next attempt within 30 s is
accepted) was also simulated: safe, but only a quarter of the benefit.

## 4. What did not help

| Idea | Result |
|---|---|
| Training on synthetic voices only, or adding more clean (digital) synthetic voices | did not improve the owner's cross-distance or cross-place scores |
| Knowledge distillation from a large open model (ECAPA-TDNN) | no gain for the owner on the device microphone |
| Wider model, statistics / frequency pooling | no clear gain (all supported by the Axon compiler) |
| Noise NAP, denoising | no gain (see section 2) |

Lesson: synthetic voices help when they go through the **real** channel - played in real rooms and recorded
by the target microphone at several distances (section 0). More clean synthetic speech does not. Together
with real far-field speech (HI-MIA) and simple on-device adaptation, this beats more data of the same kind.

## 5. Practical lessons

- Check labels by listening: several "impostor" outliers were mislabelled owner recordings.
- Compare offline and on-board scores attempt by attempt (the board saves the audio of every attempt);
  in the final tests they agreed within 0.01.
