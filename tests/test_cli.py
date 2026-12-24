import importlib
import subprocess
import sys

import pytest

from padelcam import cli


def test_every_command_is_in_its_group():
    for name, (group, _) in cli.COMMANDS.items():
        assert name in importlib.import_module(f"padelcam.cli.{group}").COMMANDS
    for group in {g for g, _ in cli.COMMANDS.values()}:
        mod = importlib.import_module(f"padelcam.cli.{group}")
        assert {n for n, (g, _) in cli.COMMANDS.items() if g == group} == set(
            mod.COMMANDS
        )


@pytest.mark.parametrize("name", list(cli.COMMANDS))
def test_every_command_has_its_help(name, capsys):
    with pytest.raises(SystemExit) as e:
        cli.main([name, "--help"])
    assert e.value.code == 0
    assert f"padelcam {name}" in capsys.readouterr().out


def test_a_camera_command_loads_no_stage(tmp_path):
    code = (
        "import sys; from padelcam import cli; "
        f"cli.main(['probe', '{tmp_path / 'none.mp4'}']); "
        "print(sorted(m for m in sys.modules if m in "
        "('padelcam.play.hits', 'padelcam.play.rallies', 'torch')))"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert out.stdout.strip() == "[]"
