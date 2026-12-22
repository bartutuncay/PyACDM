# Running PyACDM from source

[PyACDM](../README.md) · [Command line](../PYACDM.md)

## Python setup

From the project root, use Python 3.12 in PowerShell. The following commands create a virtual environment and make the local source available for the current session.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
$env:PYTHONPATH = "$PWD\src"
python -m pyacdm --help
```

Run `python -m pyacdm gui` to open the monitor. Use `batch` or `watch` for command-line processing.

## Source layout

| Module in [src/pyacdm](../src/pyacdm) | Responsibility |
| --- | --- |
| `__main__.py`, `settings.py` | Commands and analysis parameters |
| `vic.py`, `realtime.py` | DIC input, load data and file monitoring |
| `detection.py`, `cracks.py` | Crack skeleton, branches, geometry and kinematics |
| `families.py`, `spacing.py` | Branch grouping and crack spacing |
| `processing.py` | Per-stage analysis and output files |
| `gui.py`, `ui/`, `overlays.py` | Desktop window, controls and map layers |

## Tests

In the same environment, run the [test suite](../tests) with the Qt display disabled.

```powershell
python -m pip install pytest scikit-image
$env:QT_QPA_PLATFORM = "offscreen"
python -m pytest -q tests
```

The tests cover crack analysis, file monitoring, map controls and spacing.
