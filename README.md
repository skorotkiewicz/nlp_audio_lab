# nlp-audio-lab

> Procedural NLP-style audio generator with a blinded, sham-controlled n-of-1 trial harness.
> Built to falsify, not to sell.

![Python](https://img.shields.io/badge/python-3.9%2B-3776AB)
![numpy](https://img.shields.io/badge/DSP-numpy-013243)
![TTS](https://img.shields.io/badge/TTS-edge--tts-0078D4)
![ffmpeg](https://img.shields.io/badge/audio-ffmpeg-007808)

One Python file. No accounts, no cloud render farm, no mystery binaries. You get
hypnosis-style audio synthesized from data, plus an experiment design that can
actually tell you whether any of it does anything for you.

---

## What this is (and what it is not)

**It is:**

- A procedural audio engine: binaural/isochronic beds, pink/brown noise, ambient
  pads, sidechain ducking, analog-marked embedded commands, all generated with
  numpy at render time. Nothing is sampled from a stock library.
- A scriptable protocol system: anchoring, swish, Milton-model focus, sleep
  down, future-pace rehearsal, defined as plain Python data.
- A single-subject randomized trial: matched sham sessions, sealed condition
  key, sha256 commitment, daily logs, permutation-test analysis.

**It is not:**

- A medical or therapeutic device.
- Evidence that NLP works. NLP's distinctive claims (eye-accessing cues,
  representational systems, swish as a mechanism) have mostly failed controlled
  tests. The plausible active ingredients are relaxation, mental rehearsal,
  implementation intentions, and expectancy. This tool exists so you can measure
  whether the NLP-flavored layer beats plain relaxation **for you**, instead of
  guessing.

The sham arm is the whole point. Same voice, same length, same music, same
relaxation open, same alerting close. Only the technique layer differs.

---

## Safety

Read this before generating anything.

- **Never listen while driving or operating machinery.** A spoken safety line is
  baked into every session.
- Headphones are required for binaural beats. Use `--iso` for isochronic pulses
  if you do not want headphones.
- Keep volume low and comfortable. Louder is not stronger.
- Stop immediately if you feel distress, panic, or dissociation.
- This is not treatment for any condition. If you have a history of psychosis,
  dissociative disorders, or epilepsy sensitive to rhythmic stimulation, talk to
  a clinician before using hypnosis-style audio or rhythmic tones.
- The shipped protocols deliberately contain **no trauma processing and no
  "memory recovery" content**. Do not add any. False-memory risk is real.

---

## Install

Requirements: Python 3.9+, numpy, and one TTS backend. Recommended stack is
edge-tts + ffmpeg.

```bash
pip install numpy edge-tts
```

ffmpeg:

```bash
# macOS
brew install ffmpeg

# Debian / Ubuntu
sudo apt install ffmpeg

# Fedora
sudo dnf install ffmpeg

# Arch
sudo pacman -S ffmpeg

# Windows
winget install Gyan.FFmpeg
# or: choco install ffmpeg
```

Verify:

```bash
python -c "import numpy; print(numpy.__version__)"
ffmpeg -version
python -m edge_tts --list-voices | head
```

---

## Quickstart

### 1. Taste one protocol (unblinded)

```bash
python nlp_audio_lab.py render --protocol swish --minutes 10
# writes single/swish.wav (+ .mp3 if ffmpeg is present)
```

### 2. Run the real experiment

```bash
python nlp_audio_lab.py init --days 14 --minutes 12 --active swish --intensity 3
```

This generates `study/` with 14 coded sessions (50% active, 50% matched sham,
randomized), a sealed key, a commitment hash, a log template, and instructions.

### 3. Daily loop

1. Open `study/daily_log.csv`.
2. Rate your primary metric `pre` (0-10).
3. Play today's file, e.g. `study/S01_a3f9c2.wav`. Headphones, eyes closed.
4. Rate `post` (0-10) immediately after.
5. Guess the condition: `active`, `sham`, or `unsure`.

### 4. Analyze, then unblind

```bash
python nlp_audio_lab.py analyze --dir study
python nlp_audio_lab.py reveal --dir study
```

`reveal` verifies the commitment hash before printing the key, so you can prove
the mapping was not altered after the fact.

---

## The protocols

| Name | Technique | Bed glide | Outro |
|---|---|---|---|
| `anchor` | Resource anchoring: elicited capability state paired with a thumb+finger kinesthetic cue, fired and tested, future-paced | 10 -> 6 Hz | alerting 1-5 |
| `swish` | Cue image (phone grab) swapped against desired self-image, 5/7/9 reps scaling with intensity, procedural stereo sweep on each swish | 10 -> 8 Hz | alerting 1-5 |
| `focus` | Milton-model induction, analog-marked embedded commands, post-hypnotic "three breaths + engage" cue, confusion line at intensity 3 | 10 -> 9 Hz | alerting 1-5 |
| `sleep` | Body scan, 20 -> 1 countdown, brown noise, long fade, explicit wake-if-needed clause | 8 -> 2.5 Hz | none, fades out |
| `rehearsal` | Dissociated screen rehearsal, coping rehearsal (a snag appears, you handle it), then associated step-in, accelerated | 10 -> 9 Hz | alerting 1-5 |
| `sham_geology` | Matched control: relaxation open + neutral basalt/volcano facts + same alerting close | constant 10 Hz | alerting 1-5 |
| `sham_metric` | Matched control: same structure, neutral metric-system/paper-size facts | constant 10 Hz | alerting 1-5 |

`--intensity {1,2,3}` scales anchor fire cycles, swish reps, and focus deepener
depth. It does not change session length; beds pad to target.

**Test one protocol per study.** `--active swish` answers "does swish beat sham
for my phone habit". Mixing protocols answers a blurrier question. Run three
sequential studies if you want per-protocol answers.

---

## The audio engine

Everything is synthesized per session from a seeded RNG:

- **Binaural beats** with phase-integrated frequency glides (default carrier
  200 Hz, configurable via `--carrier`). Theta for induction, alpha for
  rehearsal, beta ramp for the alerting close.
- **Isochronic tones** (`--iso`): raised-cosine gated carrier, works without
  headphones.
- **Pink/brown noise beds**: FFT spectral tilt (1/sqrt(f), 1/f) with smooth
  lowpass, generated in 60 s crossfaded chunks to bound memory.
- **Ambient pads**: detuned chord partials with slow per-voice LFOs and slight
  L/R detune for width.
- **Analog marking**: embedded-command lines get +1.7 dB gain and -3 Hz pitch
  shift, the classic subtle-marking trick, implemented literally.
- **Cue events**: soft chime at anchor peak, filtered-noise stereo sweep on each
  swish.
- **Sidechain ducking**: bed drops to ~30% under speech via 50 ms RMS envelope
  smoothed over 0.5 s.
- **Voice space**: pseudo-room via 19/23 ms Haas delays at 10% wet.
- **Mastering**: RMS normalize to -18.5 dBFS, tanh soft ceiling at 0.92,
  raised-cosine fades (2.5 s in, 6 s out, 45 s for sleep).
- Output: 44.1 kHz stereo 16-bit WAV, optional 192 kbps MP3 via ffmpeg.

Deterministic: same seed + same text + same backend = same audio. TTS chunks are
cached by content hash, so re-renders are fast.

---

## TTS backends

Auto-detected in this order, override with `--backend`:

| Backend | Quality | Network | Notes |
|---|---|---|---|
| `edge` | excellent | yes | Microsoft neural voices, needs ffmpeg to decode MP3 |
| `pyttsx3` | varies | no | OS voices (SAPI5/NSSpeech/eSpeak), `pip install pyttsx3` |
| `espeak` | robotic | no | `espeak-ng` CLI, fine for pipeline testing |
| `say` | good | no | macOS only |

The edge-tts call filters kwargs through `inspect.signature`, so it adapts to
whatever your installed edge-tts version accepts instead of breaking on API
drift.

Voice examples:

```bash
--voice en-US-GuyNeural      # default, deep, classic hypnosis voice
--voice en-US-JennyNeural
--voice en-GB-RyanNeural
--voice pl-PL-MarekNeural    # if you write your own Polish protocol
```

Shipped scripts are English. Custom protocols can be any language; pick a
matching voice.

---

## Study design and blinding rules

- Arms are balanced 50/50 and shuffled with `--seed`.
- Filenames are random codes (`S01_a3f9c2`), arms are never printed during
  rendering, and the mapping lives only in `sealed_key.json`.
- `commitment.txt` holds the sha256 of the key file, printed at generation time.
  `reveal` recomputes and checks it.

**Rules during the study:**

1. Do **not** open `sealed_key.json`. Ideally move it to another machine or give
   it to a friend. The commitment lets you verify integrity later.
2. Do **not** inspect `.cache/` or file metadata. Cache filenames are content
   hashes and could leak condition.
3. Same time of day, same place, headphones, eyes closed, every day.
4. One primary metric for the whole study, rated 0-10 pre and post. Examples:
   urge to grab phone, focus readiness, confidence. Higher always means "more of
   the thing you are measuring", and you interpret direction accordingly.
5. Guess the condition daily. This quantifies your blinding.
6. Pre-register before day 1. Do not edit the hypothesis afterwards.

---

## Pre-registration template

Fill this in before the first session (also in `study/INSTRUCTIONS.md`):

```text
Primary metric (0-10): ____________________
Hypothesis: active sessions will shift my post-minus-pre delta by at least
  ____ points more than sham sessions.
Minimum days before analysis: ____
Stopping rule: ____________________
```

---

## Analysis and interpretation

`analyze` joins your log to the sealed key and computes:

- Per-arm mean of `post - pre` deltas.
- Difference of means, Cohen's d (pooled SD).
- Two-sided permutation test, 20,000 shuffles, no scipy needed.
- Blinding accuracy: how often your guesses matched reality. Above 75% triggers
  an unblinding warning.
- Writes `results.json`. Requires at least 3 logged days per arm.

| Result | Reading |
|---|---|
| p < 0.05, diff > 0 | Signal favoring active over sham. Real for you. Does not validate NLP theory. |
| p < 0.05, diff < 0 | Sham won. Expectancy and relaxation may be the whole story. |
| p >= 0.05 | No detectable difference. The technique layer added nothing over relaxing audio, for you. |

A null with clean blinding is a genuine result. You stopped guessing. Either
outcome is a win.

Want to isolate the music layer too? Run a follow-up with `--no-bed` as a third
arm concept (voice only) and compare against your full-bed results.

---

## CLI reference

```text
nlp_audio_lab.py init     generate a full blinded study
  --days N          sessions (default 14)
  --seed N          randomization + DSP seed (default 42)
  --active LIST     comma list: anchor,swish,focus,sleep,rehearsal (default swish)
  --out DIR         output dir (default study)

nlp_audio_lab.py render   render one protocol, unblinded
  --protocol NAME   default anchor
  --seed N          default 42
  --out DIR         default single

nlp_audio_lab.py reveal   verify commitment, print the key
  --dir DIR         default study

nlp_audio_lab.py analyze  permutation test on your logs
  --dir DIR         default study
  --log FILE        default <dir>/daily_log.csv

Common (init, render):
  --minutes F       target session length (default 12)
  --intensity 1|2|3 protocol depth (default 2)
  --voice NAME      TTS voice (default en-US-GuyNeural)
  --backend NAME    edge | pyttsx3 | espeak | say
  --carrier F       binaural/isochronic carrier Hz (default 200)
  --iso             isochronic instead of binaural
  --no-bed          voice only, no music
  --no-mp3          skip MP3 encode
```

---

## Generated file layout

```text
study/
  S01_a3f9c2.wav        coded sessions, arm unknown to you
  S01_a3f9c2.mp3        optional, if ffmpeg present
  ...
  daily_log.csv         day,code,pre,post,guess,notes
  sealed_key.json       DO NOT OPEN until reveal
  commitment.txt        sha256 of the key, verify on reveal
  results.json          written by analyze
  INSTRUCTIONS.md       safety, rules, pre-registration
  .cache/               hashed TTS chunks, do not inspect mid-study
```

WAV is ~10.6 MB/min, MP3 ~1.4 MB/min. A 14-day study at 12 min is ~1.8 GB with
both formats, ~240 MB MP3-only (`--no-mp3` is the flag to skip MP3; delete WAVs
manually if you only want MP3s, but keep them until the study ends).

---

## justfile

```just
# taste one protocol, unblinded
taste protocol="swish":
    python nlp_audio_lab.py render --protocol {{protocol}} --minutes 10

# generate a blinded study
study days="14" protocol="swish":
    python nlp_audio_lab.py init --days {{days}} --active {{protocol}} --intensity 3

analyze:
    python nlp_audio_lab.py analyze --dir study

reveal:
    python nlp_audio_lab.py reveal --dir study
```

---

## Extending: your own protocol

Protocols are functions returning `(body_phases, outro)`. Register in
`PROTOCOLS`:

```python
def p_mine(k=2):
    body = [
        Phase([
            L("Close your eyes and breathe slowly.", 4, -16),
            L("You can begin to", 0.6, -12),
            L("do the thing now.", 3.5, -12, mark=True),   # analog-marked command
            L("Press your fingers together at the peak.", 5, -14, cue="chime"),
        ], beat=(10, 7)),
    ]
    return body, "alert"   # or "sleep" for no alerting outro

PROTOCOLS["mine"] = p_mine
```

Helpers: `L(text, pause, rate, mark, cue)`, `Phase(lines, beat=(start_hz,
end_hz), chord=(...), noise_kind="pink"|"brown", ...)`. Cues: `"chime"`,
`"sweep"`. Then `render --protocol mine` or `init --active mine`.

Keep custom scripts benign: relaxation, rehearsal, habits, focus. No trauma
work, no memory recovery, no medical claims.

---

## Troubleshooting

**"No TTS backend found"** - install `pip install edge-tts` plus ffmpeg, or one
of the offline fallbacks.

**edge-tts fails / 403 / timeout** - it is a Microsoft online service. Check
network, update the package (`pip install -U edge-tts`), or switch offline:
`--backend pyttsx3` / `--backend espeak`.

**Robotic voice** - you fell back to espeak. Install edge-tts + ffmpeg for the
neural voices.

**First render is slow** - every line is synthesized once. The `.cache/` makes
re-renders near-instant. Do not delete it mid-study.

**Huge files** - WAV is uncompressed. Keep MP3s for playback, but do not delete
anything until `reveal` has verified the commitment.

**Weird colors on Windows** - use Windows Terminal or a modern console; old
cmd.exe may print raw ANSI escapes.

**Memory** - beds are chunked at 60 s specifically so FFT filtering stays
bounded even for long sessions. If you raise chunk sizes in the code, raise RAM
expectations too.

---

## FAQ

**Does NLP actually work?**
The distinctive mechanisms have poor empirical support. Some techniques overlap
with things that do work (rehearsal, implementation intentions, relaxation).
This lab does not answer the literature question. It answers the personal one,
with a control group of one: you, on sham days.

**Why not just compare against doing nothing?**
You can, as a separate arm. But then you cannot separate "NLP technique" from
"12 minutes of calming audio and expectation". The matched sham isolates the
technique layer.

**Is my data private?**
Logs and keys are local files. edge-tts sends script text to Microsoft's TTS
service. Use `--backend pyttsx3`/`espeak`/`say` for fully offline rendering.

**Can I trust the blinding if I generated the files myself?**
Mostly, if you follow the rules: arms are never printed, filenames are coded,
and the commitment hash proves the key was not edited. For stronger blinding,
have a friend run `init` and hand you only the WAVs and the log template.

---

## Disclaimer

Self-experiment tool, not a medical device, no warranty of any kind. If a
protocol makes you feel worse, stop. If you are dealing with a real mental
health condition, work with a clinician, not a WAV file.
