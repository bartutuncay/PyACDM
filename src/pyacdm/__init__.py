"""PyACDM - automated crack detection and measurement from DIC data, in real time.

Python implementation of ACDM-RT. Please cite the original ACDM works:
N. Gehri, J. Mata-Falcón, W. Kaufmann, Constr. Build. Mater. 256 (2020) 119383;
Eng. Struct. 251 (2022) 113486.

Modules (in processing order):

    settings    parameters (ACDM-RT defaults)
    vic         reading VIC .mat exports and VIC-Snap load data
    detection   strain field -> crack skeleton (edge detection, thinning, branch connection)
    cracks      skeleton -> branches, inclination, length, crack opening/sliding
    spacing     crack spacing field (shortest crack-to-crack paths through each point)
    processing  Processor (one file -> FrameResult), result files
    realtime    folder watcher and real-time loop
    gui         desktop interface
"""

__version__ = "0.2.0"

from .processing import FrameResult, Processor  # noqa: E402,F401
from .settings import Settings  # noqa: E402,F401
