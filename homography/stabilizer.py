"""Estabilización temporal con flujo óptico inter-frame + EMA geométrico sobre 4 anclas."""

from typing import Optional, Tuple
import cv2
import numpy as np

from homography.geometry import project_h
from homography.pitch_config import CONFIG


class OpticalFlowEMAStabilizer:
    """Seguimiento inter-frame por flujo óptico (Lucas-Kanade) + EMA sobre 4 anclas del viewport."""

    def __init__(self, fw: int, fh: int, max_ema_alpha: float = 0.45, lk_max_width: int = 640) -> None:
        self.fw = fw
        self.fh = fh
        self.max_ema_alpha = max_ema_alpha
        self.prev_gray: Optional[np.ndarray] = None
        self.h_ema: Optional[np.ndarray] = None
        self.frames_since_yolo: int = 0
        self.consecutive_yolo_misses: int = 0
        self.last_lk_inliers: int = 0
        self.src_anchors = np.array([
            [0.25 * fw, 0.45 * fh],
            [0.75 * fw, 0.45 * fh],
            [0.75 * fw, 0.85 * fh],
            [0.25 * fw, 0.85 * fh],
        ], dtype=np.float32)
        self.lk_w = min(fw, lk_max_width) if fw > lk_max_width else fw
        self.lk_sx = self.lk_w / float(max(fw, 1))
        self.lk_h = max(32, int(round(fh * self.lk_sx)))
        self.lk_sy = self.lk_h / float(max(fh, 1))
        self.min_lk_inliers = max(8, int(round(12 * self.lk_sx)))
        self._s_full_to_lk = np.diag([self.lk_sx, self.lk_sy, 1.0]).astype(np.float64)
        self._s_lk_to_full = np.diag([1.0 / self.lk_sx, 1.0 / self.lk_sy, 1.0]).astype(np.float64)

    def track_step(self, gray: np.ndarray) -> Optional[np.ndarray]:
        """Propaga H_ema un frame usando flujo óptico sobre la máscara de cancha (escala reducida)."""
        gray_lk = (
            cv2.resize(gray, (self.lk_w, self.lk_h), interpolation=cv2.INTER_AREA)
            if (self.lk_w != self.fw or self.lk_h != self.fh)
            else gray
        )
        if self.prev_gray is None or self.h_ema is None:
            self.prev_gray = gray_lk
            return self.h_ema

        mask = np.zeros((self.lk_h, self.lk_w), dtype=np.uint8)
        corners = np.array([
            [0.0, 0.0],
            [float(CONFIG.length), 0.0],
            [float(CONFIG.length), float(CONFIG.width)],
            [0.0, float(CONFIG.width)],
        ], dtype=np.float64)
        h_lk = self._s_full_to_lk @ self.h_ema
        c_xy, c_ok = project_h(corners, h_lk)
        if np.all(c_ok):
            cv2.fillConvexPoly(mask, np.round(c_xy).astype(np.int32), 255)
        else:
            mask[:, int(0.15 * self.lk_h):] = 255

        self.last_lk_inliers = 0
        min_dist = max(8, int(round(25 * self.lk_sx)))
        p0 = cv2.goodFeaturesToTrack(
            self.prev_gray, maxCorners=120, qualityLevel=0.01, minDistance=min_dist, mask=mask
        )
        if p0 is not None and len(p0) >= 8:
            p1, st1, _ = cv2.calcOpticalFlowPyrLK(
                self.prev_gray, gray_lk, p0, None, winSize=(15, 15), maxLevel=3
            )
            p0_back, st2, _ = cv2.calcOpticalFlowPyrLK(
                gray_lk, self.prev_gray, p1, None, winSize=(15, 15), maxLevel=3
            )
            fb_err = np.linalg.norm((p0 - p0_back).reshape(-1, 2), axis=1)
            fb_thresh = max(0.8, 1.5 * self.lk_sx)
            ok = (st1.ravel() == 1) & (st2.ravel() == 1) & (fb_err < fb_thresh)
            if ok.sum() >= 6:
                delta_h_lk, inl = cv2.findHomography(
                    p0[ok].reshape(-1, 2), p1[ok].reshape(-1, 2), cv2.RANSAC, max(1.5, 2.5 * self.lk_sx)
                )
                if delta_h_lk is not None and inl is not None and inl.sum() >= 6:
                    delta_h = self._s_lk_to_full @ delta_h_lk @ self._s_full_to_lk
                    disp = np.linalg.norm(
                        cv2.perspectiveTransform(self.src_anchors.reshape(-1, 1, 2), delta_h).reshape(-1, 2)
                        - self.src_anchors,
                        axis=1,
                    ).max()
                    if disp < 45.0 and abs(delta_h[2, 0]) < 1e-4 and abs(delta_h[2, 1]) < 1e-4:
                        self.h_ema = delta_h @ self.h_ema
                        self.h_ema /= self.h_ema[2, 2]
                        self.last_lk_inliers = int(inl.sum())

        self.prev_gray = gray_lk
        self.frames_since_yolo += 1
        return self.h_ema

    def update_ema(
        self,
        h_meas: np.ndarray,
        n_inliers: int,
        n_primary: int,
        used_frame_pts: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, bool]:
        """Actualiza H_ema mezclando las 4 anclas internas con alpha adaptativo y soporte espacial."""
        self.frames_since_yolo = 0
        self.consecutive_yolo_misses = 0
        if self.h_ema is None:
            self.h_ema = h_meas / h_meas[2, 2]
            return self.h_ema, True

        try:
            h_corr = h_meas @ np.linalg.inv(self.h_ema)
        except np.linalg.LinAlgError:
            self.h_ema = h_meas / h_meas[2, 2]
            return self.h_ema, True

        dst_anchors = cv2.perspectiveTransform(self.src_anchors.reshape(-1, 1, 2), h_corr).reshape(-1, 2)
        shift = float(np.median(np.linalg.norm(dst_anchors - self.src_anchors, axis=1)))

        is_reset = (shift > 140.0) or (self.last_lk_inliers < self.min_lk_inliers)
        if is_reset:
            alphas = np.ones((4, 1), dtype=np.float32)
        else:
            alpha_base = 0.20 if n_inliers <= 4 else (0.32 if n_primary <= 4 else 0.40)
            alpha = float(np.clip(alpha_base * (0.7 + 0.03 * shift), 0.18, self.max_ema_alpha))
            if used_frame_pts is not None and len(used_frame_pts) > 0:
                min_x = float(used_frame_pts[:, 0].min())
                max_x = float(used_frame_pts[:, 0].max())
                per_anchor = []
                for ax, _ in self.src_anchors:
                    dist_out = max(0.0, min_x - float(ax), float(ax) - max_x)
                    if dist_out <= 0.10 * self.fw:
                        per_anchor.append(alpha)
                    else:
                        support = max(0.08, 1.0 - (dist_out - 0.10 * self.fw) / (0.18 * self.fw))
                        per_anchor.append(alpha * support)
                alphas = np.asarray(per_anchor, dtype=np.float32)[:, None]
            else:
                alphas = np.full((4, 1), alpha, dtype=np.float32)

        blended = ((1.0 - alphas) * self.src_anchors + alphas * dst_anchors).astype(np.float32)
        h_step = cv2.getPerspectiveTransform(self.src_anchors, blended)
        self.h_ema = h_step @ self.h_ema
        self.h_ema /= self.h_ema[2, 2]
        return self.h_ema, is_reset
