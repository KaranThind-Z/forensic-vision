import os
import json
import uuid
import numpy as np
import cv2
from PIL import Image
from pathlib import Path
from typing import Tuple, Optional, Dict, Any

from app.core.config import settings
from app.core.logging_config import logger
from app.schemas.analysis import (
    MediaType,
    AuthenticityClassification,
    MediaMetadata,
    QualityMetrics,
)
from app.services.quality_router import route_compression_profile


# Standardized Unscannable Reason Codes (Phase 52)
REASON_TOO_SMALL = "REASON_TOO_SMALL"
REASON_BLURRY = "REASON_BLURRY"
REASON_TOO_DARK = "REASON_TOO_DARK"
REASON_TOO_BRIGHT = "REASON_TOO_BRIGHT"
REASON_NO_FACE = "REASON_NO_FACE"
REASON_CORRUPT = "REASON_CORRUPT"
REASON_LOW_VARIANCE = "REASON_LOW_VARIANCE"

REASON_DESCRIPTIONS = {
    REASON_TOO_SMALL: "Image is under 128 pixels on one side.",
    REASON_BLURRY: "Image is too blurry for forensic analysis.",
    REASON_TOO_DARK: "Image has insufficient contrast.",
    REASON_TOO_BRIGHT: "Image has insufficient contrast.",
    REASON_NO_FACE: "No face detected.",
    REASON_CORRUPT: "File could not be decoded.",
    REASON_LOW_VARIANCE: "Image contains insufficient visual information.",
}


# Configure Pillow Decompression Bomb Limit
Image.MAX_IMAGE_PIXELS = settings.MAX_IMAGE_PIXELS


class MediaValidationError(Exception):
    """Custom exception raised when media fails basic validation before analysis."""
    def __init__(self, message: str, status_code: int = 400, code: str = "INVALID_FILE", retryable: bool = False):
        self.message = message
        self.status_code = status_code
        self.code = code
        self.retryable = retryable
        super().__init__(self.message)


class ValidationService:
    @staticmethod
    def log_rejection(
        filename: str,
        width: Optional[int],
        height: Optional[int],
        blur_score: Optional[float],
        brightness: Optional[float],
        reason: str,
        reason_code: Optional[str]
    ) -> None:
        """
        Logs every unscannable rejection with diagnostic metadata to daily JSONL files:
        backend/monitoring/logs/validation_rejections_YYYY-MM-DD.jsonl
        """
        try:
            from datetime import datetime, timezone
            logs_dir = settings.MONITORING_LOGS_DIR
            logs_dir.mkdir(parents=True, exist_ok=True)
            date_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
            log_path = logs_dir / f"validation_rejections_{date_str}.jsonl"

            event = {
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "filename": filename,
                "dimensions": {
                    "width": width,
                    "height": height
                } if (width is not None and height is not None) else None,
                "blur_score": round(blur_score, 2) if blur_score is not None else None,
                "brightness": round(brightness, 2) if brightness is not None else None,
                "reason": reason,
                "reason_code": reason_code
            }

            with open(log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(event) + "\n")
            logger.info(f"[ValidationService] Logged rejection for '{filename}' [{reason_code}]: {reason}")
        except Exception as e:
            logger.warning(f"[ValidationService] Failed writing validation rejection log: {e}")

    @staticmethod
    def sanitize_filename(filename: str) -> str:
        """Strip dangerous path characters to prevent directory traversal."""
        safe_name = Path(filename).name
        # Remove any null bytes or invalid characters
        safe_name = "".join(c for c in safe_name if c.isalnum() or c in "._- ")
        if not safe_name:
            safe_name = f"upload_{uuid.uuid4().hex[:8]}"
        return safe_name

    @staticmethod
    def generate_storage_path(original_filename: str, media_type: MediaType) -> Path:
        """Generate a randomized, collision-resistant storage path."""
        safe_name = ValidationService.sanitize_filename(original_filename)
        ext = Path(safe_name).suffix.lower()
        subfolder = "images" if media_type == MediaType.IMAGE else "videos"
        unique_name = f"{uuid.uuid4().hex}_{safe_name}"
        return settings.UPLOAD_DIR / subfolder / unique_name

    @staticmethod
    def validate_file_extension(filename: str, media_type: MediaType) -> str:
        """Validate that the file extension is strictly in the allowed whitelist."""
        ext = Path(filename).suffix.lower().lstrip(".")
        if not ext:
            raise MediaValidationError("File has no extension.", status_code=400, code="INVALID_FILE")
        
        if media_type == MediaType.IMAGE:
            if ext not in settings.ALLOWED_IMAGE_EXTENSIONS:
                raise MediaValidationError(
                    f"Unsupported image format: .{ext}. Allowed: {settings.ALLOWED_IMAGE_EXTENSIONS}",
                    status_code=400,
                    code="UNSUPPORTED_MEDIA"
                )
        elif media_type == MediaType.VIDEO:
            if ext not in settings.ALLOWED_VIDEO_EXTENSIONS:
                raise MediaValidationError(
                    f"Unsupported video format: .{ext}. Allowed: {settings.ALLOWED_VIDEO_EXTENSIONS}",
                    status_code=400,
                    code="UNSUPPORTED_MEDIA"
                )
        return ext

    @staticmethod
    def validate_file_signature(file_bytes: bytes, media_type: MediaType) -> str:
        """
        Validates the binary magic bytes of the uploaded file to prevent extension spoofing
        and reject disguised executables, scripts, archives, or text files.
        """
        if len(file_bytes) < 4:
            raise MediaValidationError("File content is too small or truncated.", status_code=400, code="MEDIA_CORRUPTED")

        # Explicitly reject common dangerous binary signatures
        if file_bytes.startswith(b"MZ"):  # Windows PE Executable / DLL
            raise MediaValidationError("Executable binary uploads are forbidden.", status_code=400, code="UNSUPPORTED_MEDIA")
        if file_bytes.startswith(b"\x7fELF"):  # Linux ELF Executable
            raise MediaValidationError("Executable binary uploads are forbidden.", status_code=400, code="UNSUPPORTED_MEDIA")
        if file_bytes.startswith(b"<!DOCTYPE") or file_bytes.startswith(b"<html") or file_bytes.startswith(b"<?php") or file_bytes.startswith(b"#!/"):
            raise MediaValidationError("Script or HTML document uploads are forbidden.", status_code=400, code="UNSUPPORTED_MEDIA")

        if media_type == MediaType.IMAGE:
            is_jpeg = file_bytes.startswith(b"\xff\xd8\xff")
            is_png = file_bytes.startswith(b"\x89PNG\r\n\x1a\n")
            is_webp = len(file_bytes) >= 12 and file_bytes[:4] == b"RIFF" and file_bytes[8:12] == b"WEBP"
            is_bmp = file_bytes.startswith(b"BM")

            if is_jpeg:
                return "jpeg"
            elif is_png:
                return "png"
            elif is_webp:
                return "webp"
            elif is_bmp:
                return "bmp"
            else:
                # If it cannot be identified as an image header
                raise MediaValidationError(
                    "File signature does not match any allowed image format (JPEG, PNG, WebP, BMP).",
                    status_code=400,
                    code="UNSUPPORTED_MEDIA"
                )

        elif media_type == MediaType.VIDEO:
            is_mp4_or_mov = (
                b"ftyp" in file_bytes[:32] or
                b"FTYP" in file_bytes[:32] or
                file_bytes[:4] in [b"moov", b"mdat", b"wide", b"free", b"\x00\x00\x00\x14", b"\x00\x00\x00\x18", b"\x00\x00\x00\x20"]
            )
            is_avi = len(file_bytes) >= 12 and file_bytes[:4] == b"RIFF" and file_bytes[8:12] == b"AVI "
            is_mkv_or_webm = file_bytes.startswith(b"\x1a\x45\xdf\xa3")

            if is_mp4_or_mov:
                return "mp4"
            elif is_avi:
                return "avi"
            elif is_mkv_or_webm:
                return "mkv"
            else:
                raise MediaValidationError(
                    "File signature does not match any allowed video format (MP4, MOV, AVI, MKV).",
                    status_code=400,
                    code="UNSUPPORTED_MEDIA"
                )

        raise MediaValidationError("Unsupported media type.", status_code=400, code="UNSUPPORTED_MEDIA")

    @staticmethod
    def validate_file_size(file_bytes_len: int, media_type: MediaType) -> None:
        """Validate that file size is neither empty nor exceeds max limit."""
        if file_bytes_len == 0:
            raise MediaValidationError("File is empty (0 bytes).", status_code=400, code="INVALID_FILE")

        max_mb = settings.MAX_IMAGE_SIZE_MB if media_type == MediaType.IMAGE else settings.MAX_VIDEO_SIZE_MB
        max_bytes = max_mb * 1024 * 1024
        if file_bytes_len > max_bytes:
            raise MediaValidationError(
                f"File size ({file_bytes_len / (1024*1024):.2f} MB) exceeds maximum allowed limit ({max_mb} MB).",
                status_code=413,
                code="FILE_TOO_LARGE"
            )

    @staticmethod
    def inspect_image_quality(img_array: np.ndarray, file_size: int, filename: str, raw_bytes: Optional[bytes] = None) -> Tuple[bool, str, MediaMetadata]:
        """
        Calculates width, height, channels, variance, brightness, blur estimate,
        and determines if the image contains meaningful visual content.
        """
        if img_array is None or img_array.size == 0:
            reason = "File could not be decoded."
            reason_code = REASON_CORRUPT
            ValidationService.log_rejection(
                filename=filename,
                width=None,
                height=None,
                blur_score=None,
                brightness=None,
                reason=reason,
                reason_code=reason_code
            )
            quality = QualityMetrics(
                has_meaningful_content=False,
                unscannable_reason=reason,
                unscannable_reason_code=reason_code
            )
            meta = MediaMetadata(
                filename=filename,
                file_size_bytes=file_size,
                media_type=MediaType.IMAGE,
                quality_metrics=quality
            )
            return False, reason, meta

        # Shape analysis
        if len(img_array.shape) == 2:
            height, width = img_array.shape
            channels = 1
            gray = img_array
        elif len(img_array.shape) == 3:
            height, width, channels = img_array.shape
            gray = cv2.cvtColor(img_array, cv2.COLOR_BGR2GRAY) if channels >= 3 else img_array[:, :, 0]
        else:
            reason = "Image has invalid dimensional shape: file could not be decoded."
            reason_code = REASON_CORRUPT
            ValidationService.log_rejection(
                filename=filename,
                width=None,
                height=None,
                blur_score=None,
                brightness=None,
                reason=reason,
                reason_code=reason_code
            )
            quality = QualityMetrics(
                has_meaningful_content=False,
                unscannable_reason=reason,
                unscannable_reason_code=reason_code
            )
            meta = MediaMetadata(
                filename=filename,
                file_size_bytes=file_size,
                media_type=MediaType.IMAGE,
                quality_metrics=quality
            )
            return False, reason, meta

        # Metrics calculation
        brightness = float(np.mean(gray))
        std_dev = float(np.std(gray))
        variance = float(np.var(gray))
        laplacian_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())

        is_black = (brightness < settings.BLACK_PIXEL_INTENSITY_THRESHOLD and (std_dev < 10.0 or variance < settings.MIN_IMAGE_VARIANCE))
        is_white = (brightness > settings.WHITE_PIXEL_INTENSITY_THRESHOLD and (std_dev < 10.0 or variance < settings.MIN_IMAGE_VARIANCE))
        is_low_res = width < settings.MIN_IMAGE_WIDTH or height < settings.MIN_IMAGE_HEIGHT
        is_oversized_pixels = (width * height) > settings.MAX_IMAGE_PIXELS
        is_oversized_dimension = width > settings.MAX_IMAGE_DIMENSION or height > settings.MAX_IMAGE_DIMENSION
        is_low_variance = variance < settings.MIN_IMAGE_VARIANCE
        is_severely_blurred = laplacian_var < settings.BLUR_LAPLACIAN_THRESHOLD and not is_black and not is_white

        scannable = True
        reason = None
        reason_code = None

        if is_black:
            scannable = False
            reason = "Image is completely black or has insufficient contrast (too dark)."
            reason_code = REASON_TOO_DARK
        elif is_white:
            scannable = False
            reason = "Image is completely white or has insufficient contrast (too bright)."
            reason_code = REASON_TOO_BRIGHT
        elif is_low_res:
            scannable = False
            reason = f"Image resolution is too low: image is under {settings.MIN_IMAGE_WIDTH} pixels on one side ({width}x{height}px)."
            reason_code = REASON_TOO_SMALL
        elif is_oversized_pixels or is_oversized_dimension:
            scannable = False
            reason = f"Image resolution ({width}x{height}px) exceeds safe maximum limits ({settings.MAX_IMAGE_PIXELS} total pixels or {settings.MAX_IMAGE_DIMENSION}px dimension)."
            reason_code = "REASON_TOO_LARGE"
        elif is_low_variance:
            scannable = False
            reason = "Image contains insufficient visual information."
            reason_code = REASON_LOW_VARIANCE
        elif is_severely_blurred:
            scannable = False
            reason = f"Image is too blurry for forensic analysis (Laplacian blur score: {laplacian_var:.2f})."
            reason_code = REASON_BLURRY

        if not scannable:
            ValidationService.log_rejection(
                filename=filename,
                width=width,
                height=height,
                blur_score=laplacian_var,
                brightness=brightness,
                reason=reason,
                reason_code=reason_code
            )

        tier, est_q, _ = route_compression_profile(image_bytes=raw_bytes, filename=filename)

        quality = QualityMetrics(
            variance=round(variance, 2),
            brightness=round(brightness, 2),
            blur_score=round(laplacian_var, 2),
            is_effectively_black=is_black,
            is_effectively_white=is_white,
            has_meaningful_content=scannable,
            unscannable_reason=reason,
            unscannable_reason_code=reason_code,
            compression_tier=tier,
            estimated_jpeg_quality=est_q,
        )

        meta = MediaMetadata(
            filename=filename,
            file_size_bytes=file_size,
            media_type=MediaType.IMAGE,
            width=width,
            height=height,
            channels=channels,
            quality_metrics=quality
        )

        return scannable, reason or "Media is valid and ready for forensic analysis.", meta

    @staticmethod
    def inspect_video_quality(video_path: Path, file_size: int, filename: str) -> Tuple[bool, str, MediaMetadata]:
        """
        Inspects video stream via OpenCV:
        Decodes metadata (fps, frame count, width, height, duration)
        Samples key frames to detect corrupt, zero-frame, black/white, or unusable streams.
        """
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            quality = QualityMetrics(
                has_meaningful_content=False,
                unscannable_reason="Video file could not be opened or decoded."
            )
            meta = MediaMetadata(
                filename=filename,
                file_size_bytes=file_size,
                media_type=MediaType.VIDEO,
                quality_metrics=quality
            )
            return False, "Video file could not be opened or decoded.", meta

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fourcc_val = int(cap.get(cv2.CAP_PROP_FOURCC))
        codec = "".join([chr((fourcc_val >> 8 * i) & 0xFF) for i in range(4)]).strip()

        duration = (frame_count / fps) if (fps > 0 and frame_count > 0) else 0.0

        # Read sample frames (up to 5 frames spread throughout the video)
        sampled_frames = []
        if frame_count > 0:
            sample_indices = np.linspace(0, max(0, frame_count - 1), num=min(5, frame_count), dtype=int)
            for idx in sample_indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
                ret, frame = cap.read()
                if ret and frame is not None:
                    sampled_frames.append(frame)
        else:
            # Fallback: sequential read of initial frames
            for _ in range(5):
                ret, frame = cap.read()
                if not ret or frame is None:
                    break
                sampled_frames.append(frame)

        cap.release()

        # Scannability evaluation
        scannable = True
        reason = None

        if len(sampled_frames) == 0:
            scannable = False
            reason = "Video contains zero readable frames or stream is corrupted."
        elif width <= 0 or height <= 0:
            scannable = False
            reason = f"Invalid video dimensions: {width}x{height}px."
        elif width < settings.MIN_VIDEO_WIDTH or height < settings.MIN_VIDEO_HEIGHT:
            scannable = False
            reason = f"Video resolution is too low ({width}x{height}px). Minimum is {settings.MIN_VIDEO_WIDTH}x{settings.MIN_VIDEO_HEIGHT}px."
        elif duration > 0 and duration < settings.MIN_VIDEO_DURATION_SEC:
            scannable = False
            reason = f"Video duration is too short ({duration:.3f}s)."
        elif duration > settings.MAX_VIDEO_DURATION_SECONDS:
            scannable = False
            reason = f"Video duration ({duration:.1f}s) exceeds maximum allowed limit ({settings.MAX_VIDEO_DURATION_SECONDS}s)."
        elif frame_count > settings.MAX_VIDEO_FRAMES:
            scannable = False
            reason = f"Video frame count ({frame_count}) exceeds maximum allowed limit ({settings.MAX_VIDEO_FRAMES} frames)."
        else:
            # Check frame contents across samples
            frame_variances = []
            frame_brightness = []
            all_black = True
            all_white = True

            for frame in sampled_frames:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if len(frame.shape) == 3 else frame
                b_val = float(np.mean(gray))
                var_val = float(np.var(gray))
                frame_brightness.append(b_val)
                frame_variances.append(var_val)

                if not (b_val < settings.BLACK_PIXEL_INTENSITY_THRESHOLD and np.std(gray) < 3.0):
                    all_black = False
                if not (b_val > settings.WHITE_PIXEL_INTENSITY_THRESHOLD and np.std(gray) < 3.0):
                    all_white = False

            avg_variance = float(np.mean(frame_variances)) if frame_variances else 0.0
            avg_brightness = float(np.mean(frame_brightness)) if frame_brightness else 0.0

            if all_black:
                scannable = False
                reason = "All sampled video frames are completely black."
            elif all_white:
                scannable = False
                reason = "All sampled video frames are completely white."
            elif avg_variance < settings.MIN_IMAGE_VARIANCE:
                scannable = False
                reason = "Video frames contain insufficient visual information."

        quality = QualityMetrics(
            variance=round(avg_variance, 2) if 'avg_variance' in locals() else None,
            brightness=round(avg_brightness, 2) if 'avg_brightness' in locals() else None,
            has_meaningful_content=scannable,
            unscannable_reason=reason,
            compression_tier="MILD",
            estimated_jpeg_quality=None,
        )

        meta = MediaMetadata(
            filename=filename,
            file_size_bytes=file_size,
            media_type=MediaType.VIDEO,
            width=width if width > 0 else None,
            height=height if height > 0 else None,
            fps=round(fps, 2) if fps > 0 else None,
            frame_count=frame_count if frame_count > 0 else len(sampled_frames),
            duration_seconds=round(duration, 3) if duration > 0 else None,
            codec=codec if codec else None,
            quality_metrics=quality
        )

        return scannable, reason or "Video is valid and ready for forensic analysis.", meta
