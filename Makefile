.PHONY: check lint format format-md typecheck test study-repeat-people study-referrals study-death-certificates study-crash-records study-covid-contacts study-superspreading study-presymptomatic study-contact-networks study-spread study-exit-wave study-hong-kong study-sharing study-detective-game speed-detective-game clean

# Markdown formatted by `make format` / `make format-md`. `.skills/` is deliberately absent: mdformat
# rewrites the `---` YAML frontmatter in SKILL.md files and destroys their metadata. `.claude/skills` is a
# symlink to `.skills/`, so never add `.claude/` here either.
MD_PATHS := AGENTS.md README.md docs/ research/

check: lint test

# Mirrors the CI steps, including the formatter check, so a green `make lint` is green in CI.
lint: typecheck
	uv run ruff check .
	uv run ruff format --check .
	uv run mdformat --check $(MD_PATHS)

format: format-md
	uv run ruff format .
	uv run ruff check --fix .

format-md:
	uv run mdformat $(MD_PATHS)

typecheck:
	uv run pyrefly check

test:
	uv run pytest

# About four minutes on two cores.
WORKERS ?= 2
study-repeat-people:
	uv run python research/repeat_people/repeat_people.py --workers $(WORKERS)

# Under a minute.
study-referrals:
	uv run python research/referrals/referrals.py --workers $(WORKERS)

# Under a minute.
study-death-certificates:
	uv run python research/death_certificates/death_certificates.py --workers $(WORKERS)

# A few seconds.
study-crash-records:
	uv run python research/crash_records/crash_records.py --workers $(WORKERS)

# A few seconds.
study-covid-contacts:
	uv run python research/covid_contacts/covid_contacts.py --workers $(WORKERS)

# Under a minute.
study-superspreading:
	uv run python research/superspreading/superspreading.py --workers $(WORKERS)

# About ten minutes. Without PAIRS, a copy of the published file, it uses a made-up outbreak.
study-presymptomatic:
	uv run python research/presymptomatic/presymptomatic.py --workers $(WORKERS) $(if $(PAIRS),--pairs $(PAIRS))

# About two minutes. It leaves out speed.py, which times the simulations and takes about five.
study-contact-networks:
	uv run python research/contact_networks/comparisons.py --workers $(WORKERS)
	uv run python research/contact_networks/benchmark.py
	uv run python research/contact_networks/forecasts.py --workers $(WORKERS)

# About six minutes with two workers.
study-spread:
	uv run python research/spread/spread.py --workers $(WORKERS)

# A second.
study-exit-wave:
	uv run python research/exit_wave/exit_wave.py

# Ten seconds. SURVEY holds the tables of research/hong_kong/export.py, outside this repository.
study-hong-kong:
	uv run python research/hong_kong/hong_kong.py $(SURVEY)

# Under an hour.
study-sharing:
	uv run python research/sharing/sharing.py

# For an Nvidia GPU on Linux, set CUDA to 1. It changes what is installed in .venv, and the next `uv run` changes it back.
CUDA_RUN = uv run $(if $(CUDA),--no-dev --group cuda)

# Over an hour. GAMES holds the published records, outside this repository. With BATCH, 16 for example, it uses a GPU.
study-detective-game:
	$(CUDA_RUN) python research/detective_game/detective_game.py $(GAMES) --workers $(WORKERS) $(if $(BATCH),--batch $(BATCH))

# Times the study with and without a GPU on made-up games, with a worker on each core. With AGREE, 2000 for example, it also
# compares the answers of both.
speed-detective-game:
	$(CUDA_RUN) python research/detective_game/game_speed.py $(if $(AGREE),--agree $(AGREE))

clean:
	find . -type d -name "__pycache__" -not -path "./.venv/*" -exec rm -rf {} + 2>/dev/null || true
	rm -rf .pytest_cache .ruff_cache
