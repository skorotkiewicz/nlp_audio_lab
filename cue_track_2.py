#!/usr/bin/env python3
"""
cue_track.py - consent-based action cue music generator.

Generates procedural music with explicit spoken cues placed on bars and beats.
Intended for workout, focus, games, habit rehearsal, and similar cases where
the listener knowingly agrees to follow audible instructions.

It does not attempt hidden influence or subliminal commands.

Deps: numpy required. Recommended: edge-tts + ffmpeg.
Fallback TTS: pyttsx3, espeak-ng, macOS say.
"""
from __future__ import annotations
import argparse, asyncio, hashlib, importlib.util, inspect, json, shutil, subprocess, sys, tempfile, wave
from pathlib import Path
import numpy as np

SR = 44100
GREEN, RESET, YELLOW = "\033[32m", "\033[0m", "\033[33m"

def say(msg): print(f"{GREEN}==>{RESET} {msg}")
def warn(msg): print(f"{YELLOW}warning:{RESET} {msg}")

# ---------------- audio helpers ----------------
def db(x): return 10.0 ** (x / 20.0)

def fade(x, fin=1.0, fout=3.0):
    n = len(x); x = x.copy()
    a, b = min(int(fin * SR), n), min(int(fout * SR), n)
    if a > 1: x[:a] *= (0.5 - 0.5 * np.cos(np.linspace(0, np.pi, a)))[:, None]
    if b > 1: x[-b:] *= (0.5 + 0.5 * np.cos(np.linspace(0, np.pi, b)))[:, None]
    return x

def rms(x): return float(np.sqrt(np.mean(x.astype(np.float64) ** 2) + 1e-12))

def set_rms(x, target_dbfs):
    g = db(target_dbfs) / max(rms(x), 1e-9)
    return x * g

def soft(x, ceil=0.92):
    return (np.tanh(x / ceil) * ceil).astype(np.float32)

def overlay(dst, src, at_sec, gain=1.0, pan=0.5):
    start = int(at_sec * SR)
    if start < 0 or start >= len(dst): return
    end = min(start + len(src), len(dst))
    s = src[:end - start]
    if s.ndim == 1:
        l = np.sqrt(1.0 - pan)
        r = np.sqrt(pan)
        dst[start:end, 0] += s * l * gain
        dst[start:end, 1] += s * r * gain
    else:
        dst[start:end] += s * gain

def spec_shape(x, tilt=0.0, lp=None, hp=None):
    X = np.fft.rfft(x); f = np.fft.rfftfreq(len(x), 1 / SR)
    if tilt: X *= 1.0 / np.maximum(f, 1.0) ** tilt
    if lp: X *= 1.0 / (1.0 + (f / lp) ** 4)
    if hp: X *= (f ** 2) / (f ** 2 + hp ** 2)
    y = np.fft.irfft(X, len(x))
    return y / (np.max(np.abs(y)) + 1e-9)

def midi_hz(m): return 440.0 * (2.0 ** ((m - 69.0) / 12.0))

# ---------------- instruments ----------------
def make_kick(rng):
    dur = 0.32
    n = int(dur * SR)
    t = np.arange(n) / SR
    f = 150.0 * np.exp(-t * 22.0) + 47.0
    phase = 2.0 * np.pi * np.cumsum(f) / SR
    x = np.sin(phase) * np.exp(-t * 14.0)
    click_n = min(int(0.003 * SR), n)
    click = rng.standard_normal(click_n) * 0.4 * np.exp(-np.arange(click_n) * 250.0)
    x[:click_n] += click
    return (x / (np.max(np.abs(x)) + 1e-9)).astype(np.float32)

def make_clap(rng):
    dur = 0.20
    n = int(dur * SR)
    t = np.arange(n) / SR
    x = rng.standard_normal(n)
    x = spec_shape(x, hp=700, lp=5200)
    env = np.exp(-t * 32.0)
    env += 0.5 * np.exp(-(((t - 0.014) * 90.0) ** 2))
    x *= env
    return (x / (np.max(np.abs(x)) + 1e-9)).astype(np.float32)

def make_hat(rng):
    dur = 0.07
    n = int(dur * SR)
    t = np.arange(n) / SR
    x = rng.standard_normal(n)
    x = spec_shape(x, hp=6500)
    x *= np.exp(-t * 80.0)
    return (x / (np.max(np.abs(x)) + 1e-9)).astype(np.float32)

def make_bass(freq, dur):
    n = int(dur * SR)
    t = np.arange(n) / SR
    x = np.sign(np.sin(2.0 * np.pi * freq * t))
    x = spec_shape(x, lp=850, hp=28)
    env = np.minimum(t / 0.004, 1.0) * np.exp(-t * 6.0)
    x *= env
    return (x / (np.max(np.abs(x)) + 1e-9)).astype(np.float32)

def make_pad(chord, dur):
    n = int(dur * SR)
    t = np.arange(n) / SR
    L = np.zeros(n); R = np.zeros(n)
    for i, m in enumerate(chord):
        f = midi_hz(m)
        lfo = 0.75 + 0.25 * np.sin(2.0 * np.pi * 0.18 * t + i * 1.3)
        L += (np.sin(2.0 * np.pi * f * t) + 0.30 * np.sin(2.0 * np.pi * 2.0 * f * t)) * lfo
        R += (np.sin(2.0 * np.pi * f * 1.004 * t) +
              0.30 * np.sin(2.0 * np.pi * 2.0 * f * 1.004 * t + 0.4)) * lfo
    x = np.column_stack([L, R])
    att = min(0.3, dur / 4.0)
    rel = min(0.3, dur / 4.0)
    env = np.ones(n)
    a = int(att * SR); r = int(rel * SR)
    if a > 1: env[:a] *= np.linspace(0, 1, a)
    if r > 1: env[-r:] *= np.linspace(1, 0, r)
    x *= env[:, None]
    return (x / (np.max(np.abs(x)) + 1e-9)).astype(np.float32)

CHORD_MAP = {
    "Am": [57, 60, 64],
    "F": [53, 57, 60],
    "C": [60, 64, 67],
    "G": [55, 59, 62],
    "Dm": [50, 53, 57],
    "Em": [52, 55, 59],
    "A": [57, 61, 64],
    "E": [52, 56, 59],
}

def parse_chords(raw):
    chords = []
    for c in raw:
        if isinstance(c, (list, tuple)) and len(c) >= 2:
            chords.append([int(m) for m in c])
        elif isinstance(c, str) and c in CHORD_MAP:
            chords.append(CHORD_MAP[c])
        else:
            warn(f"unknown chord {c!r}, using Am")
            chords.append(CHORD_MAP["Am"])
    return chords or [CHORD_MAP["Am"]]

# ---------------- music renderer ----------------
def render_music(schedule, total_bars, total_n, beat_dur, beats_per_bar, rng):
    drums = np.zeros((total_n, 2), dtype=np.float32)
    harm = np.zeros((total_n, 2), dtype=np.float32)

    kick_s = make_kick(rng)
    clap_s = make_clap(rng)
    hat_s = make_hat(rng)

    chords = parse_chords(schedule.get("chords", ["Am", "F", "C", "G"]))
    intensity = int(schedule.get("intensity", 2))
    bar_dur = beat_dur * beats_per_bar
    kick_times = []

    for bar in range(total_bars):
        start = bar * bar_dur
        chord = chords[bar % len(chords)]

        overlay(harm, make_pad(chord, bar_dur), start, gain=0.24)

        root = max(28, int(chord[0]) - 12)
        for beat in range(beats_per_bar):
            bt = start + beat * beat_dur

            if beat in (0, 2):
                overlay(harm, make_bass(midi_hz(root), beat_dur * 0.92), bt, gain=0.40)
            if intensity >= 3:
                overlay(harm, make_bass(midi_hz(root + 12), beat_dur * 0.45),
                        bt + beat_dur / 2.0, gain=0.15)

            overlay(drums, kick_s, bt, gain=0.92)
            kick_times.append(bt)

            if beat in (1, 3):
                overlay(drums, clap_s, bt, gain=0.32)

            if intensity >= 1:
                overlay(drums, hat_s, bt, gain=0.10)
            if intensity >= 2:
                overlay(drums, hat_s, bt + beat_dur / 2.0, gain=0.07)
            if intensity >= 3:
                overlay(drums, hat_s, bt + beat_dur / 4.0, gain=0.035)
                overlay(drums, hat_s, bt + 3.0 * beat_dur / 4.0, gain=0.035)

    if kick_times:
        env = np.ones(total_n, dtype=np.float32)
        dip_n = int(0.18 * SR)
        rec = np.arange(dip_n) / SR
        dip = 1.0 - 0.62 * np.exp(-rec / 0.045)
        for t in kick_times:
            a = int(t * SR)
            b = min(a + dip_n, total_n)
            if b > a:
                env[a:b] = np.minimum(env[a:b], dip[:b - a])
        harm *= env[:, None]

    return drums + harm

# ---------------- TTS ----------------
def pick_backend(pref):
    ff = shutil.which("ffmpeg")
    avail = []
    if importlib.util.find_spec("edge_tts") and ff: avail.append("edge")
    if importlib.util.find_spec("pyttsx3"): avail.append("pyttsx3")
    if shutil.which("espeak-ng"): avail.append("espeak")
    if shutil.which("say"): avail.append("say")
    if pref:
        if pref not in avail: sys.exit(f"backend '{pref}' unavailable. available: {avail or 'none'}")
        return pref
    if not avail: sys.exit("No TTS backend found. Install: pip install numpy edge-tts, plus ffmpeg.")
    return avail[0]

class TTS:
    def __init__(self, backend, voice, cache: Path):
        self.backend, self.voice, self.cache = backend, voice, cache
        self.ffmpeg = shutil.which("ffmpeg")
        cache.mkdir(parents=True, exist_ok=True)

    def synth(self, text, rate=0, pitch=0, vol=0):
        key = hashlib.sha1(json.dumps([self.backend, self.voice, text, rate, pitch, vol]).encode()).hexdigest()[:20]
        f = self.cache / f"{key}.f32"
        if f.exists(): return np.fromfile(f, dtype=np.float32)
        raw = getattr(self, f"_{self.backend}")(text, rate, pitch, vol)
        raw = (raw / (np.max(np.abs(raw)) + 1e-9) * 0.9).astype(np.float32)
        raw.tofile(f)
        return raw

    def _decode(self, path):
        if self.ffmpeg:
            p = subprocess.run([self.ffmpeg, "-v", "error", "-i", str(path),
                                "-f", "f32le", "-ac", "1", "-ar", str(SR), "-"], capture_output=True)
            if p.returncode != 0: raise RuntimeError(p.stderr.decode()[:300])
            return np.frombuffer(p.stdout, dtype=np.float32).copy()
        with wave.open(str(path), "rb") as w:
            x = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768
            r = w.getframerate()
        if r != SR:
            x = np.interp(np.linspace(0, len(x) - 1, int(len(x) * SR / r)), np.arange(len(x)), x).astype(np.float32)
        return x

    def _edge(self, text, rate, pitch, vol):
        import edge_tts
        async def run(out):
            desired = dict(text=text, voice=self.voice, rate=f"{rate:+d}%",
                           pitch=f"{pitch:+d}Hz", volume=f"{vol:+d}%")
            sig = inspect.signature(edge_tts.Communicate)
            kw = {k: v for k, v in desired.items() if k in sig.parameters}
            await edge_tts.Communicate(**kw).save(str(out))
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "a.mp3"
            asyncio.run(run(out))
            return self._decode(out)

    def _pyttsx3(self, text, rate, pitch, vol):
        import pyttsx3
        eng = pyttsx3.init()
        eng.setProperty("rate", max(90, int(175 * (1 + rate / 100))))
        eng.setProperty("volume", min(1.0, max(0.1, 1.0 + vol / 100)))
        if self.voice:
            for v in eng.getProperty("voices"):
                if self.voice.lower() in (v.id + v.name).lower():
                    eng.setProperty("voice", v.id)
                    break
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "a.wav"
            eng.save_to_file(text, str(out))
            eng.runAndWait()
            return self._decode(out)

    def _espeak(self, text, rate, pitch, vol):
        wpm = max(90, int(175 * (1 + rate / 100)))
        p = min(99, max(0, 50 + pitch * 2))
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "a.wav"
            subprocess.run(["espeak-ng", "-v", self.voice or "en-us", "-s", str(wpm),
                            "-p", str(p), "-w", str(out), text], check=True, capture_output=True)
            return self._decode(out)

    def _say(self, text, rate, pitch, vol):
        wpm = max(90, int(175 * (1 + rate / 100)))
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "a.wav"
            cmd = ["say", "-r", str(wpm), "--file-format", "WAVE", "-o", str(out)]
            if self.voice: cmd += ["-v", self.voice]
            subprocess.run(cmd + [text], check=True, capture_output=True)
            return self._decode(out)

# ---------------- voice cues ----------------
DEFAULT_CONSENT = ("This track contains explicit action cues. "
                   "Follow them only if you choose to. You can stop at any time.")

def cue_time(c, beat_dur, beats_per_bar):
    bar = max(1, int(c.get("bar", 1))) - 1
    beat = float(c.get("beat", 0))
    offset = float(c.get("offset", 0.0))
    return bar * beats_per_bar * beat_dur + beat * beat_dur + offset

def render_voice(tts, schedule, total_n, beat_dur, beats_per_bar):
    voice = np.zeros((total_n, 2), dtype=np.float32)
    lead = float(schedule.get("lead", 0.8))
    events = []

    if bool(schedule.get("consent", True)):
        events.append((0.35, schedule.get("intro_text", DEFAULT_CONSENT), -2, 0, 1.0))

    for c in schedule.get("cues", []):
        text = str(c.get("text", "")).strip()
        if not text: continue
        t = max(0.0, cue_time(c, beat_dur, beats_per_bar) - lead)
        events.append((t, text, int(c.get("rate", 4)), int(c.get("pitch", 0)), float(c.get("gain", 1.0))))

    for t, text, rate, pitch, gain in sorted(events, key=lambda e: e[0]):
        a = tts.synth(text, rate=rate, pitch=pitch)
        overlay(voice, a, t, gain=gain)

    return voice

def voice_duck(voice, depth=0.80):
    if not np.any(voice):
        return np.zeros((len(voice), 1), dtype=np.float32)
    mono = np.mean(voice.astype(np.float64) ** 2, axis=1)
    win = SR // 20
    k = max(len(mono) // win, 1)
    e = np.sqrt(mono[:k * win].reshape(k, win).mean(1))

    out = np.empty_like(e)
    acc = 0.0
    for i, v in enumerate(e):
        if v > acc: acc = v
        else: acc *= 0.88
        out[i] = acc

    if out.max() > 0: out /= out.max()
    up = np.repeat(out, win)[:len(mono)]
    if len(up) < len(mono):
        up = np.pad(up, (0, len(mono) - len(up)), mode="edge")
    return (np.clip(up * 1.5, 0, 1) * depth)[:, None].astype(np.float32)

def master(music, voice):
    duck = voice_duck(voice, depth=0.80)
    mix = music * (1.0 - duck) + voice * 1.15
    mix = set_rms(mix, -16.0)
    mix = soft(mix)
    return fade(mix, 1.0, 3.0)

def write_wav(path, x):
    xi = (np.clip(x, -1, 1) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(xi.tobytes())

# ---------------- generation ----------------
def generate_from_schedule(schedule, out_path, args):
    bpm = float(schedule.get("bpm", 120))
    beats_per_bar = int(schedule.get("beats_per_bar", 4))
    beat_dur = 60.0 / bpm
    bar_dur = beat_dur * beats_per_bar

    cues = schedule.get("cues", [])
    max_bar = max([int(c.get("bar", 0)) for c in cues], default=0)
    required = max_bar + int(schedule.get("tail_bars", 2))
    bars_cfg = int(schedule.get("bars", 0))
    minutes = float(schedule.get("minutes", 0))
    bars_by_minutes = int(np.ceil(minutes * 60.0 / bar_dur)) if minutes > 0 else 0
    total_bars = max(8, required, bars_cfg, bars_by_minutes)
    total_n = int(total_bars * bar_dur * SR)

    say(f"rendering {total_bars} bars at {bpm:g} BPM, {total_n / SR:.1f} seconds")
    rng = np.random.default_rng(args.seed)

    music = render_music(schedule, total_bars, total_n, beat_dur, beats_per_bar, rng)
    tts = TTS(pick_backend(args.backend), args.voice, Path(args.cache_dir))
    voice = render_voice(tts, schedule, total_n, beat_dur, beats_per_bar)
    mix = master(music, voice)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    write_wav(out_path, mix)
    say(f"wrote {out_path}")

    if not args.no_mp3 and shutil.which("ffmpeg"):
        mp3 = out_path.with_suffix(".mp3")
        subprocess.run([shutil.which("ffmpeg"), "-v", "error", "-y", "-i", str(out_path),
                        "-b:a", "192k", str(mp3)], check=True)
        say(f"wrote {mp3}")

DEMO_SCHEDULE = {
    "bpm": 126,
    "bars": 16,
    "beats_per_bar": 4,
    "intensity": 2,
    "chords": ["Am", "F", "C", "G"],
    "consent": True,
    "lead": 0.8,
    "intro_text": "Welcome to the action track. Follow the cues only if you choose to. Stop anytime.",
    "cues": [
        {"bar": 2, "beat": 0, "text": "Stand up and stretch your arms overhead."},
        {"bar": 4, "beat": 0, "text": "Ten squats. Go."},
        {"bar": 6, "beat": 0, "text": "March in place. Keep breathing."},
        {"bar": 8, "beat": 0, "text": "Shake it out and reset."},
        {"bar": 10, "beat": 0, "text": "Plank position for eight seconds."},
        {"bar": 12, "beat": 0, "text": "Reach for your toes and hold."},
        {"bar": 14, "beat": 0, "text": "Sit down, breathe, and finish strong."}
    ]
}

def cmd_generate(args):
    schedule = json.loads(Path(args.schedule).read_text())
    generate_from_schedule(schedule, Path(args.out), args)

def cmd_demo(args):
    if not args.no_json:
        j = Path(args.out).with_suffix(".json")
        j.write_text(json.dumps(DEMO_SCHEDULE, indent=2))
        say(f"wrote example schedule: {j}")
    generate_from_schedule(DEMO_SCHEDULE, Path(args.out), args)

def add_common(p):
    p.add_argument("--voice", default="en-US-GuyNeural")
    p.add_argument("--backend", default=None, choices=["edge", "pyttsx3", "espeak", "say"])
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--no-mp3", action="store_true")
    p.add_argument("--cache-dir", default=".cache_cue_track")

def main():
    p = argparse.ArgumentParser(description="Consent-based action cue music generator")
    sub = p.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("generate", help="render from JSON schedule")
    g.add_argument("--schedule", required=True)
    g.add_argument("--out", default="cue_track.wav")
    add_common(g)
    g.set_defaults(fn=cmd_generate)

    d = sub.add_parser("demo", help="render demo track and example JSON")
    d.add_argument("--out", default="demo_cue_track.wav")
    d.add_argument("--no-json", action="store_true")
    add_common(d)
    d.set_defaults(fn=cmd_demo)

    args = p.parse_args()
    args.fn(args)

if __name__ == "__main__":
    main()
