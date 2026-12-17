# On-device speaker verification after a wake word (nRF54LM20 + Axon NPU)

https://github.com/user-attachments/assets/f398c26e-c93d-4a35-91a5-8dd07fa25fd0

A personal demo project: after the wake word **"Hi Nordic"** is detected, a small speaker-verification
model running on the **Axon NPU** of the Nordic **nRF54LM20** decides whether the speaker is the enrolled
user — fully on the device, no cloud, no phone.

This is an independent showcase, **not an official Nordic Semiconductor project**.

## Highlights

| | |
|---|---|
| Model | small xResNet, 128-d embedding, AAM-softmax, int8, 1.6 s window of 40-band log-mel |
| Runs on | nRF54LM20 Axon NPU (NCS v3.4.1), ~70 ms per verification |
| Distance robustness | Nuisance Attribute Projection (NAP, k = 3): 3 x 128 floats in firmware |
| Place robustness | on-device voiceprint bank: learns the owner's voice in new places from accepted attempts |
| "It's me" learning | rejected-but-close attempts can be confirmed with a button, with guards against impostors |
| Viewer | `python/sv_demo.py`: live result viewer over the serial port, CSV logging, built-in simulator |

## Repository layout

```
firmware/          NCS application, based on Nordic's wake word + keyword spotting sample (ww_kws)
  src/sv/          speaker verification added on top of it:
                     sv_app.c       enrollment, verification, voiceprint bank, button learning
                     sv_bank.c      voiceprint bank in RRAM (settings / ZMS)
                     sv_frontend.c  log-mel front end (same algorithm as python/frontend.py)
                     sv_store.c     enrolled voiceprint storage
                     sv_tables.h    front-end constants (window, mel filters)
  Kconfig.sv_confirm               button-learning options
python/            training, data preparation, evaluation and the demo viewer
docs/              design notes and experiment results
```

| Python script | Purpose |
|---|---|
| `sv_demo.py` | live viewer for the board's serial output, CSV + audio logging, `--simulate` mode |
| `train_sv.py` | model training (AAM-softmax, feature-domain noise / reverb / colouration augmentation), int8 export |
| `frontend.py` | log-mel front end shared by every script (the firmware mirrors it) |
| `prep_cv.py`, `prep_vox.py`, `prep_ami.py`, `prep_himia.py` | dataset -> feature files |
| `gen_tts.py`, `tts_play.py`, `dmic_record.py`, `prep_tts.py`, `merge_tts.py` | synthetic voices (Piper TTS) played to the board and re-recorded by its microphone at several places / distances -> feature files |
| `prep_noise.py`, `prep_rir.py`, `select_musan.py`, `merge_sets.py` | augmentation data, merging feature sets |
| `nap_eval.py`, `make_sv_nap.py` | learn the NAP projection, write `sv_nap.h` for the firmware |
| `export_for_device.py`, `export_tables.py` | test vectors and `sv_tables.h` |
| `room_eval.py`, `dump_eval.py` | offline evaluation; replay of the audio the board recorded |
| `confirm_sim.py` | replay of recorded sessions with the bank / button-learning rules, incl. a worst-case attack |
| `repo_check.py` | pre-publish check for data files, names, paths and keys |

## Quick start

### Viewer (no hardware needed)
```bash
pip install numpy scipy pyserial
python python/sv_demo.py --simulate
```

### Hardware

- nRF54LM20 DK (nRF54LM20B)
- PDM MEMS microphone, tested with the [Adafruit PDM MEMS Microphone](https://www.adafruit.com/product/3492)
  (powered from the DK's 1.8 V VDD:IO)

| Microphone | nRF54LM20 DK |
|---|---|
| 3V  | VDD:IO |
| GND | GND |
| SEL | GND (left channel) |
| CLK | P1.4 |
| DAT | P1.5 |

Pins are set in `firmware/boards/nrf54lm20dk_nrf54lm20b_cpuapp.overlay`; for another microphone adapt the
PDM settings in `firmware/src/dmic.c`.
Wiring follows Nordic's wake word / keyword spotting sample:
[ww_kws documentation](https://nrfconnectdocs.nordicsemi.com/addons/addon-edge-ai/latest/applications/ww_kws/README.html).

### Firmware
1. nRF Connect SDK v3.4.1, board `nrf54lm20dk` (nRF54LM20B).
2. This repository does **not** ship model weights or generated headers. Before building, add:
   - `src/ww/nrf_edgeai_generated/` and `src/kws/nrf_edgeai_generated/`: wake word / keyword models
     generated with Nordic's Edge AI tools,
   - `src/sv/generated/nrf_axon_model_<name>_.h`: your speaker model compiled for Axon
     (and set its name in `src/sv/sv_app.c`),
   - `src/sv/sv_nap.h`: from `python/make_sv_nap.py`.
3. `west build -b nrf54lm20dk/nrf54lm20b/cpuapp firmware && west flash`
4. Run `python python/sv_demo.py`, enroll (Button 0), then say the wake word.

Main settings (`firmware/prj.conf`):

| Option | Value | Meaning |
|---|---|---|
| `CONFIG_SV_ACCEPT_THRESHOLD` | 800 | accept if score >= 0.80 |
| `CONFIG_SV_VERIFY_MIN_SNR_DB` | 10 | no decision when speech is less than 10 dB above the background |
| `CONFIG_SV_CONFIRM_GREY_LO` | 700 | rejected attempts scoring >= 0.70 may be confirmed with Button 1 |
| `CONFIG_SV_CONFIRM_ANCHOR_MIN` | 720 | ...only if the enrolled voiceprint alone gives >= 0.72 |
| `CONFIG_SV_BANK_MAX_CONFIRMED` | 10 | at most 10 confirmed entries in the bank |
| `CONFIG_SV_CONFIRM_MIN_INTERVAL_S` | 60 | at most one confirmation per minute |

### Training
The training scripts expect public datasets that you download yourself (see "Data and licenses").
See [docs/RESULTS.md](docs/RESULTS.md) for what was tried and what worked.

## Data and licenses

- Code in this repository: MIT (see `LICENSE`), except files with their own SPDX header:
  the files taken from Nordic's sample (most of `firmware/` outside `src/sv/`, and `firmware/README.rst`,
  the sample's original documentation) keep `LicenseRef-Nordic-5-Clause`.
- **No recordings, voiceprints, datasets, features or model weights are included.**
- Datasets used for training (download them yourself and follow their licenses):
  Common Voice (CC0), AMI Meeting Corpus (CC BY 4.0), HI-MIA (OpenSLR 85, Apache 2.0),
  Piper TTS voices `en_US-libritts_r-medium` (synthetic training voices; generated audio not included),
  VoxCeleb, MUSAN — check the current terms on their official pages.

## Disclaimer

A demo, not a security product. Voice biometrics can be attacked (recordings, voice cloning);
do not use this to protect anything important.
