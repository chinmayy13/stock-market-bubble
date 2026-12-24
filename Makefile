.PHONY: install fetch build train export run serve api test report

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
