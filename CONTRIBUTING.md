# Contributing

Thanks for considering a contribution to `tercih`. Please open an issue before
starting a large change so the scope can be discussed first.

## Development setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

Run the checks before opening a pull request:

```bash
ruff check .
pytest -q
python examples/case_study.py
```

## Guidelines

- Keep the package focused on transparent MCDA methods and standard-library CSV
  handling in the CLI.
- Add tests with hand-computed or textbook reference values and tolerances for
  every behaviour change.
- Do not invent research results, statistics, users, or publications. Any
  example data must be clearly labelled as synthetic/illustrative.
- Keep runtime dependencies minimal and maintain Python 3.10+ compatibility.
- Follow the existing line length (100 characters) and style configured in
  `pyproject.toml`.
- Never include personal contact details of other people in issues or code.

## Reporting bugs

Use the GitHub issue template and include the Python version, a minimal
reproduction, and the expected versus actual behaviour.
