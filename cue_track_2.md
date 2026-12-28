Try it:
```sh
python cue_track_2.py demo
```

That creates `demo_cue_track.wav`, plus `demo_cue_track.json` you can edit.

Then custom render:
```sh
python cue_track_2.py generate \
  --schedule demo_cue_track.json --out my_track.wav
```

The cues are placed slightly before the target bar, controlled by `"lead": 0.8`, so the listener hears "ten squats" just before the beat where the action starts. If you want actual sung lyrics instead of spoken cues, that needs a separate singing synth stack; this one prioritizes clear, consensual instructions.
