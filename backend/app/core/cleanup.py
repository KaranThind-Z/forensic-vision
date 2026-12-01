import os
import time
import shutil
from pathlib import Path
from typing import Dict, Any

from app.core.config import settings
from app.core.logging_config import logger


class CleanupManager:
    """
    Manages temporary file cleanup and retention policies for forensic media uploads and artifacts.
    """

    @staticmethod
    def cleanup_file_safely(file_path: Path) -> bool:
        """Safely removes an individual temporary file."""
        try:
            if file_path.exists() and file_path.is_file():
                file_path.unlink()
                logger.debug(f"Removed temporary file: {file_path}")
                return True
        except Exception as e:
            logger.warning(f"Could not remove temporary file '{file_path}': {e}")
        return False

    @staticmethod
    def cleanup_expired_files(retention_hours: int = 24) -> Dict[str, int]:
        """
        Scans uploads and temporary folders to remove files older than retention_hours.
        Preserves non-expired artifacts and models.
        """
        now = time.time()
        retention_seconds = retention_hours * 3600
        stats = {
            "temporary_files_removed": 0,
            "images_removed": 0,
            "videos_removed": 0,
            "forensic_dirs_removed": 0
        }

        # Clean temporary uploads folder
        temp_dir = settings.UPLOAD_DIR / "temporary"
        if temp_dir.exists():
            for item in temp_dir.iterdir():
                try:
                    if item.is_file() and (now - item.stat().st_mtime) > retention_seconds:
                        item.unlink()
                        stats["temporary_files_removed"] += 1
                    elif item.is_dir() and (now - item.stat().st_mtime) > retention_seconds:
                        shutil.rmtree(item, ignore_errors=True)
                        stats["temporary_files_removed"] += 1
                except Exception as e:
                    logger.warning(f"Error checking temp file '{item}': {e}")

        # Clean expired uploaded images
        img_dir = settings.UPLOAD_DIR / "images"
        if img_dir.exists():
            for item in img_dir.iterdir():
                try:
                    if item.is_file() and (now - item.stat().st_mtime) > retention_seconds:
                        item.unlink()
                        stats["images_removed"] += 1
                except Exception as e:
                    logger.warning(f"Error checking uploaded image '{item}': {e}")

        # Clean expired uploaded videos
        vid_dir = settings.UPLOAD_DIR / "videos"
        if vid_dir.exists():
            for item in vid_dir.iterdir():
                try:
                    if item.is_file() and (now - item.stat().st_mtime) > retention_seconds:
                        item.unlink()
                        stats["videos_removed"] += 1
                except Exception as e:
                    logger.warning(f"Error checking uploaded video '{item}': {e}")

        # Clean expired forensic artifact dirs
        forensic_dir = settings.RESULTS_DIR / "forensic"
        if forensic_dir.exists():
            for item in forensic_dir.iterdir():
                try:
                    if item.is_dir() and (now - item.stat().st_mtime) > retention_seconds:
                        shutil.rmtree(item, ignore_errors=True)
                        stats["forensic_dirs_removed"] += 1
                except Exception as e:
                    logger.warning(f"Error checking forensic result dir '{item}': {e}")

        logger.info(f"Cleanup completed: {stats}")
        return stats
