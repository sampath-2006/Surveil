"""
src/detection/per_class_filter.py
Fix 4: Per-Class Confidence Threshold Filter for Class-Balanced Detection.

In CCTV surveillance, different hazard classes exhibit sharply divergent visual characteristics:
- Fire/Flame: Small, localized, high-temperature flickering; prone to severe attenuation
  at distance and high CCTV mount heights. Benefits from higher sensitivity
  (lower threshold, e.g. 0.08 - 0.12) to capture faint distant flame tongues.
- Smoke: Volumetric, diffuse, semi-transparent; prone to false positives from steam,
  fog, atmospheric haze, and industrial exhaust. Benefits from higher selectivity
  (higher threshold, e.g. 0.20 - 0.30) to eliminate environmental distractors.

This filter applies category-specific operating points rather than a blunt global cutoff,
optimizing precision and recall independently per class (NFPA/UL industrial standards).
"""

from typing import List, Dict, Any, Union, Optional
from src.utils.logger import logger


class PerClassThresholdFilter:
    """
    Filters object detections according to class-specific confidence thresholds.
    """

    def __init__(
        self,
        class_thresholds: Optional[Dict[Union[str, int], float]] = None,
        default_threshold: float = 0.15
    ):
        self.default_threshold = float(default_threshold)
        self.thresholds: Dict[str, float] = {}

        if class_thresholds:
            for k, v in class_thresholds.items():
                self.set_threshold(k, v)

    def _normalize_key(self, key: Union[str, int]) -> str:
        s = str(key).strip().lower()
        # Semantic normalization for fire and smoke aliases
        if s in ["0", "fire", "flame", "flame_visible"]:
            return "fire"
        if s in ["1", "smoke", "smoke_visible"]:
            return "smoke"
        return s

    def set_threshold(self, class_id_or_name: Union[str, int], threshold: float):
        """Sets the confidence threshold for a specific class."""
        key = self._normalize_key(class_id_or_name)
        self.thresholds[key] = float(threshold)

    def get_threshold(self, class_id_or_name: Union[str, int]) -> float:
        """Gets the configured threshold for a class, falling back to default."""
        key = self._normalize_key(class_id_or_name)
        return self.thresholds.get(key, self.default_threshold)

    def is_valid_detection(self, class_id_or_name: Union[str, int], conf: float) -> bool:
        """Returns True if the detection meets or exceeds its class threshold."""
        thresh = self.get_threshold(class_id_or_name)
        return float(conf) >= thresh

    def filter_detections(self, detections: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Filters a list of detection dictionaries based on per-class thresholds.
        Each detection should have 'conf' and one of ('class_name', 'name', 'class_id', 'cid').
        """
        filtered = []
        for det in detections:
            cls_key = (
                det.get("class_name")
                if det.get("class_name") is not None
                else det.get("name")
                if det.get("name") is not None
                else det.get("class_id")
                if det.get("class_id") is not None
                else det.get("cid")
                if det.get("cid") is not None
                else "default"
            )
            conf = float(det.get("conf", 0.0))
            if self.is_valid_detection(cls_key, conf):
                filtered.append(det)
        return filtered
