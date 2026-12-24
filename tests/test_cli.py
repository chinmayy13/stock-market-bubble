"""The command line: argument wiring and behaviour at the edges."""
import os
import shutil
import subprocess
import sys

import pytest

from bulbula import __version__, cli, config as cfg


def test_version_flag(capsys):
    with pytest.raises(SystemExit) as stop:
        cli.main(["--version"])
    assert stop.value.code == 0
    assert capsys.readouterr().out.strip() == __version__


def test_papers_marks_the_seven_selected_families(capsys):
    cli.main(["papers"])
    lines = capsys.readouterr().out.splitlines()
    assert lines[0].startswith("61 papers, 13 signal families")
    assert sum(line.startswith("* ") and "%" in line for line in lines) == 7


def test_servers_listen_on_this_machine_unless_told_otherwise(monkeypatch):
    seen = []
    monkeypatch.setattr(cli, "_serve", lambda args: seen.append(("serve", args.host, args.port)))
    monkeypatch.setattr(cli, "_api", lambda args: seen.append(("api", args.host, args.port)))
    cli.main(["serve"])
    cli.main(["api", "--port", "9000"])
    cli.main(["serve", "--host", "0.0.0.0"])
    assert seen == [("serve", "127.0.0.1", 8000), ("api", "127.0.0.1", 9000), ("serve", "0.0.0.0", 8000)]


@pytest.mark.skipif(shutil.which("head") is None or os.name == "nt", reason="needs a POSIX shell with head")
def test_a_closed_pipe_ends_the_command_without_a_traceback():
    # unbuffered, so the second line is written after `head` has already gone
    command = f'"{sys.executable}" -u -c "from bulbula.cli import main; main([\'papers\'])" | head -n 1'
    res = subprocess.run(command, shell=True, capture_output=True, text=True, timeout=120, cwd=cfg.ROOT)
    assert res.stdout.count("\n") == 1
    assert "Traceback" not in res.stderr and "BrokenPipe" not in res.stderr


def test_a_missing_input_is_one_line_naming_the_command_to_run(monkeypatch):
    def needs_prices(args):
        raise FileNotFoundError("data/raw/nifty50.csv missing - run `bulbula fetch` first")

    def needs_model(args):
        open(cfg.ROOT / "artifacts" / "no-such-model.joblib")

    monkeypatch.setattr(cli, "_status", needs_prices)
    with pytest.raises(SystemExit) as stop:
        cli.main(["status"])
    assert stop.value.code == "bulbula: data/raw/nifty50.csv missing - run `bulbula fetch` first"

    monkeypatch.setattr(cli, "_status", needs_model)
    with pytest.raises(SystemExit) as stop:
        cli.main(["status"])
    assert str(stop.value.code).endswith("no-such-model.joblib is missing - run `bulbula train` first")
