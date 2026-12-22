"""Parameters. Defaults are those of the MATLAB ACDM-RT (``initiateProperties``,
``Menu4_restoreKMParameters``, ``Menu4_restoreCrackDetectionParameters``)."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .families import FamilyDef, families_from_dicts


@dataclass
class DICParams:
    subset: int = 29  # subset size [px] (must be entered by the user, not stored in VIC .mat)
    step: int | None = None  # step size [px]; read from the reference file if None
    strain_field: str = (
        "e1"  # name of the principal strain variable ("e1", "e1_1", ... for other filters)
    )

    @property
    def gamma_field(self) -> str:
        return "gamma" + self.strain_field[2:]


@dataclass
class DetectionParams:
    method: str = "edge"  # "edge" (edge detection) or "threshold" (high-strain areas)
    threshold_strain: float = 4.0  # THighStrainT [mm/m] for the thresholding method
    high_threshold: float = 2.0  # EHighT  [mm/m]
    low_threshold: float = 1.0  # ELowT   [mm/m]
    errors_as_high_strains: bool = True  # EErrorHStrains
    error_strain: float = 50.0  # EErrorStrain [mm/m]
    error_dilation: int = 3  # EErrorArea (odd number)


@dataclass
class KinematicParams:
    d1: float | None = None  # [px]; default sqrt(2) * subset
    d2: float | None = None  # [px]; default d1 / 2
    iw: int = 15  # inclination window (number of crack points, odd)
    reliability_threshold: float = 0.01  # max RMS residual of rigid-body fit [mm]
    m_reference_points: bool = False  # False: "2 reference points" (GUI default), True: m points
    include_reference_stage: bool = True  # ACDM-RT evaluates [reference, new]; the reference
    # column is ~0 but enters the maximum crack width

    def resolved(self, subset: int) -> tuple[float, float]:
        d1 = self.d1 if self.d1 else math.sqrt(2) * subset
        d2 = self.d2 if self.d2 else d1 / 2
        return d1, d2


@dataclass
class Thresholds:
    max_crack_width: float = 0.3  # [mm]   lamp turns red above this
    max_crack_area: float = 0.5  # [%]    lamp turns red above this


@dataclass
class RealTimeParams:
    poll_interval: float = 0.5  # [s] folder polling interval
    stable_time: float = 1.0  # [s] file size/mtime must be unchanged this long
    process_all: bool = False  # False: when files queue up, skip to the newest one
    pattern: str = "*.mat"
    save_every: int = 1  # write full per-frame results every N frames (summary always)
    delay: float = 0.0  # [s] wait this long after a file is complete before processing
    save_results: bool = True  # write summary.csv / *_acdm.mat / settings.json


@dataclass
class SpacingParams:
    enabled: bool = True  # compute the crack spacing of every processed file
    neighbours: int = 16  # 8, 16 or 32 path directions (accuracy vs. time)
    min_angle: float = 120.0  # [deg] min. angle between the two paths at a point


@dataclass
class Settings:
    dic: DICParams = field(default_factory=DICParams)
    detection: DetectionParams = field(default_factory=DetectionParams)
    kinematics: KinematicParams = field(default_factory=KinematicParams)
    thresholds: Thresholds = field(default_factory=Thresholds)
    realtime: RealTimeParams = field(default_factory=RealTimeParams)
    spacing: SpacingParams = field(default_factory=SpacingParams)
    families: list[FamilyDef] = field(default_factory=list)  # crack families (rules)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Settings":
        return cls(
            dic=DICParams(**d.get("dic", {})),
            detection=DetectionParams(**d.get("detection", {})),
            kinematics=KinematicParams(**d.get("kinematics", {})),
            thresholds=Thresholds(**d.get("thresholds", {})),
            realtime=RealTimeParams(**d.get("realtime", {})),
            spacing=SpacingParams(**d.get("spacing", {})),
            families=families_from_dicts(d.get("families", [])),
        )

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2))

    @classmethod
    def load(cls, path: str | Path) -> "Settings":
        return cls.from_dict(json.loads(Path(path).read_text()))
