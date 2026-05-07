import numpy as np
from typing import List


def compute_iou(box_a: np.ndarray, box_b: np.ndarray) -> float:
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])
    inter_w = max(0.0, x2 - x1)
    inter_h = max(0.0, y2 - y1)
    inter = inter_w * inter_h
    area_a = max(0.0, (box_a[2] - box_a[0])) * max(0.0, (box_a[3] - box_a[1]))
    area_b = max(0.0, (box_b[2] - box_b[0])) * max(0.0, (box_b[3] - box_b[1]))
    union = area_a + area_b - inter + 1e-9
    return inter / union


class Track:
    def __init__(self, box: np.ndarray, track_id: int) -> None:
        self.box = box.astype(float)
        self.track_id = track_id
        self.time_since_update = 0


class Sort:
    """
    Minimal SORT-like tracker with IoU matching only.
    API compatible with expected usage in multi_person_tracker_yolov8.MPT8:
      - update(detections: ndarray[N,5] of [x1,y1,x2,y2,score]) -> ndarray[M,5] of [x1,y1,x2,y2,track_id]
    """

    def __init__(self, iou_threshold: float = 0.3, max_age: int = 30) -> None:
        self.iou_threshold = iou_threshold
        self.max_age = max_age
        self.next_id = 1
        self.tracks: List[Track] = []

    def _match(self, detections: np.ndarray) -> List[int]:
        matched_det_to_track = [-1] * len(detections)
        used_tracks: set = set()
        # Greedy matching by highest IoU per detection
        for det_idx, det in enumerate(detections):
            best_iou = 0.0
            best_track_idx = -1
            for t_idx, trk in enumerate(self.tracks):
                if t_idx in used_tracks:
                    continue
                iou = compute_iou(det[:4], trk.box)
                if iou > best_iou:
                    best_iou = iou
                    best_track_idx = t_idx
            if best_iou >= self.iou_threshold and best_track_idx >= 0:
                matched_det_to_track[det_idx] = best_track_idx
                used_tracks.add(best_track_idx)
        return matched_det_to_track

    def update(self, detections: np.ndarray) -> np.ndarray:
        if detections is None:
            detections = np.empty((0, 5), dtype=float)
        if detections.size == 0:
            # Age existing tracks and drop stale ones
            alive_tracks: List[Track] = []
            outputs: List[np.ndarray] = []
            for trk in self.tracks:
                trk.time_since_update += 1
                if trk.time_since_update <= self.max_age:
                    alive_tracks.append(trk)
                    outputs.append(np.array([*trk.box, trk.track_id], dtype=float))
            self.tracks = alive_tracks
            return np.vstack(outputs) if len(outputs) > 0 else np.empty((0, 5), dtype=float)

        # Match detections to existing tracks
        matches = self._match(detections)

        matched_track_indices: set = set()
        outputs: List[np.ndarray] = []

        # Update matched tracks
        for det_idx, track_idx in enumerate(matches):
            if track_idx >= 0:
                self.tracks[track_idx].box = detections[det_idx, :4].astype(float)
                self.tracks[track_idx].time_since_update = 0
                matched_track_indices.add(track_idx)

        # Create new tracks for unmatched detections
        for det_idx, track_idx in enumerate(matches):
            if track_idx == -1:
                new_track = Track(detections[det_idx, :4], self.next_id)
                self.next_id += 1
                self.tracks.append(new_track)

        # Age unmatched tracks and drop if exceeded max_age
        alive_tracks: List[Track] = []
        for idx, trk in enumerate(self.tracks):
            if idx not in matched_track_indices:
                trk.time_since_update += 1
            if trk.time_since_update <= self.max_age:
                alive_tracks.append(trk)
        self.tracks = alive_tracks

        # Prepare outputs for current frame
        for trk in self.tracks:
            outputs.append(np.array([*trk.box, trk.track_id], dtype=float))

        return np.vstack(outputs) if len(outputs) > 0 else np.empty((0, 5), dtype=float)


