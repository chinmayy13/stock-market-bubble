.PHONY: install fetch build train export run serve api test report pages

install:
	pip install -e ".[api,dev]"

fetch:
	bulbula fetch

build:
	bulbula build

train:
	bulbula train

export:
	bulbula export

run:
	bulbula run
	bulbula report --write

serve:
	bulbula serve

api:
	bulbula api

test:
	pytest

report:
	bulbula report --write

# Republish the live dashboard: the gh-pages branch holds the committed contents of web/.
pages:
	git fetch -q origin gh-pages
	@if [ "$$(git rev-parse HEAD:web)" = "$$(git rev-parse 'origin/gh-pages^{tree}')" ]; then \
		echo "the live dashboard already matches web/ at $$(git rev-parse --short HEAD)"; \
	else \
		git push origin "$$(git commit-tree HEAD:web -p origin/gh-pages -m "Publish the dashboard from $$(git rev-parse --short HEAD)")":refs/heads/gh-pages; \
	fi
