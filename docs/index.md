# PyACDM

PyACDM is a Python port of [ACDM (Automated Crack Detection and Measurement)](https://gitlab.ethz.ch/ibk-kfm-public/acdm) with real-time monitoring. It detects cracks and measures their width and slip from VIC-2D or VIC-3D digital image correlation (DIC) results.

## Quick start

Install Python 3.12 and open PowerShell in the project folder.

**First time only**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

**Start PyACDM**

```powershell
$env:PYTHONPATH = "$PWD\src"
.\.venv\Scripts\python.exe -m pyacdm gui
```

## Guides

- [Analyze VIC files](analysis.md) in a batch or during a live test.
- [Read the monitor](monitor.md) to inspect cracks and compare stages.
- [Review the results](reference.md) in CSV and MATLAB files.
- [Explore the source and run tests](code.md).

## Acknowledgements

Nicola Gehri, Jaime Mata-Falcón and Walter Kaufmann developed the original ACDM at ETH Zürich. The real-time workflow follows ACDM-RT, the MATLAB extension developed by Jorge Rico Esteban, Jaime Mata-Falcón and Carlos Lázaro-Fernández at Universitat Politècnica de València.

## References

Please cite the original ACDM publications when using the method.

1. N. Gehri, J. Mata-Falcón and W. Kaufmann (2020). [Automated crack detection and measurement based on digital image correlation](https://doi.org/10.1016/j.conbuildmat.2020.119383). *Construction and Building Materials*, 256, 119383.
2. N. Gehri, J. Mata-Falcón and W. Kaufmann (2022). [Refined extraction of crack characteristics in large-scale concrete experiments based on digital image correlation](https://doi.org/10.1016/j.engstruct.2021.113486). *Engineering Structures*, 251, 113486.
