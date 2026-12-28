taste protocol="swish":
    python nlp_audio_lab.py render --protocol {{protocol}} --minutes 10
study days="14":
    python nlp_audio_lab.py init --days {{days}} --active swish --intensity 3
analyze:
    python nlp_audio_lab.py analyze --dir study
reveal:
    python nlp_audio_lab.py reveal --dir study
