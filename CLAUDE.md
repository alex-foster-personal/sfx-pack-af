# Notes for coding agents

- Test: `uv run --no-project --with pytest --with 'numpy>=1.26' pytest -q`
- `gen_candidates.py` is the only source of `candidates/*.wav` and
  `candidates.json`. Never edit those by hand.
- `serve.py` and `sfx_approve.py` use the standard library only.
- Keep the server on 127.0.0.1, with its Host and Content-Type checks.
- Do not commit `ratings.jsonl` or `approved.json`.
- Do not play audio or open a browser from tests.
