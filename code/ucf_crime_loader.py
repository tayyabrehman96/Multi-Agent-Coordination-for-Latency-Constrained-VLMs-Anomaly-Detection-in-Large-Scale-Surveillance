"""
UCF-Crime Dataset Loader for Anomaly Detection Evaluation

This module provides utilities to load the UCF-Crime dataset with temporal
annotations for computing frame-level and video-level AUROC metrics.

UCF-Crime dataset: https://www.crcv.ucf.edu/projects/real-world/
"""

import os
import re
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import numpy as np
import cv2
from dataclasses import dataclass


@dataclass
class VideoAnnotation:
    """Stores temporal annotation for a single video."""
    video_name: str
    category: str
    anomaly_start_1: int
    anomaly_end_1: int
    anomaly_start_2: int  # -1 if no second anomaly segment
    anomaly_end_2: int    # -1 if no second anomaly segment
    
    def get_anomaly_frames(self) -> List[Tuple[int, int]]:
        """Returns list of (start, end) tuples for anomaly segments."""
        segments = []
        if self.anomaly_start_1 >= 0 and self.anomaly_end_1 >= 0:
            segments.append((self.anomaly_start_1, self.anomaly_end_1))
        if self.anomaly_start_2 >= 0 and self.anomaly_end_2 >= 0:
            segments.append((self.anomaly_start_2, self.anomaly_end_2))
        return segments
    
    def is_frame_anomalous(self, frame_idx: int) -> bool:
        """Check if a specific frame is within an anomaly segment."""
        for start, end in self.get_anomaly_frames():
            if start <= frame_idx <= end:
                return True
        return False


class UCFCrimeDataset:
    """
    UCF-Crime Dataset loader with temporal annotations.
    
    Expected directory structure:
        ucf_crime_root/
        ├── Anomaly-Videos-Part-1/
        ├── Anomaly-Videos-Part-2/
        ├── Anomaly-Videos-Part-3/
        ├── Anomaly-Videos-Part-4/
        ├── Normal_Videos_for_Event_Recognition/
        ├── Temporal_Anomaly_Annotation.txt
        └── Anomaly_Test.txt (or Test_List.txt)
    
    Anomaly categories in UCF-Crime:
        Abuse, Arrest, Arson, Assault, Burglary, Explosion, Fighting,
        RoadAccidents, Robbery, Shooting, Shoplifting, Stealing, Vandalism
    """
    
    ANOMALY_CATEGORIES = [
        'Abuse', 'Arrest', 'Arson', 'Assault', 'Burglary', 'Explosion',
        'Fighting', 'RoadAccidents', 'Robbery', 'Shooting', 'Shoplifting',
        'Stealing', 'Vandalism'
    ]
    
    def __init__(self, root_dir: str, annotation_file: Optional[str] = None):
        """
        Initialize UCF-Crime dataset.
        
        Args:
            root_dir: Root directory containing UCF-Crime dataset
            annotation_file: Path to Temporal_Anomaly_Annotation.txt
                           If None, will look for it in root_dir
        """
        self.root_dir = Path(root_dir)
        
        # Find annotation file
        if annotation_file:
            self.annotation_path = Path(annotation_file)
        else:
            self.annotation_path = self.root_dir / "Temporal_Anomaly_Annotation.txt"
        
        # Parse annotations
        self.annotations: Dict[str, VideoAnnotation] = {}
        if self.annotation_path.exists():
            self._parse_annotations()
        else:
            print(f"Warning: Annotation file not found at {self.annotation_path}")
        
        # Cache video paths
        self._video_cache: Dict[str, Path] = {}
        self._build_video_cache()
    
    def _parse_annotations(self):
        """
        Parse Temporal_Anomaly_Annotation.txt
        
        Format per line:
        VideoName  AnomalyStart1  AnomalyEnd1  AnomalyStart2  AnomalyEnd2
        
        Example:
        Abuse001_x264.mp4  126  186  -1  -1
        """
        with open(self.annotation_path, 'r') as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith('#'):
                    continue
                
                parts = line.split()
                if len(parts) < 5:
                    continue
                
                video_name = parts[0]
                
                # Extract category from video name (e.g., "Abuse001_x264.mp4" -> "Abuse")
                category = self._extract_category(video_name)
                
                try:
                    annotation = VideoAnnotation(
                        video_name=video_name,
                        category=category,
                        anomaly_start_1=int(parts[1]),
                        anomaly_end_1=int(parts[2]),
                        anomaly_start_2=int(parts[3]) if len(parts) > 3 else -1,
                        anomaly_end_2=int(parts[4]) if len(parts) > 4 else -1
                    )
                    self.annotations[video_name] = annotation
                except ValueError as e:
                    print(f"Warning: Could not parse line: {line}, error: {e}")
    
    def _extract_category(self, video_name: str) -> str:
        """Extract anomaly category from video filename."""
        for cat in self.ANOMALY_CATEGORIES:
            if video_name.startswith(cat):
                return cat
        # Check if it's a normal video
        if 'Normal' in video_name:
            return 'Normal'
        return 'Unknown'
    
    def _build_video_cache(self):
        """Build cache of video name -> video path."""
        video_dirs = [
            self.root_dir / "Anomaly-Videos-Part-1",
            self.root_dir / "Anomaly-Videos-Part-2",
            self.root_dir / "Anomaly-Videos-Part-3",
            self.root_dir / "Anomaly-Videos-Part-4",
            self.root_dir / "Normal_Videos_for_Event_Recognition",
            self.root_dir / "Testing_Normal_Videos_Anomaly",
        ]
        
        # Also check root directly
        video_dirs.append(self.root_dir)
        
        for vdir in video_dirs:
            if not vdir.exists():
                continue
            for video_file in vdir.rglob("*.mp4"):
                self._video_cache[video_file.name] = video_file
            for video_file in vdir.rglob("*.avi"):
                self._video_cache[video_file.name] = video_file
    
    def get_video_path(self, video_name: str) -> Optional[Path]:
        """Get full path to a video file."""
        return self._video_cache.get(video_name)
    
    def get_frame_level_labels(self, video_name: str, num_frames: int) -> np.ndarray:
        """
        Generate frame-level binary labels for a video.
        
        Args:
            video_name: Name of video file
            num_frames: Total number of frames in video
            
        Returns:
            np.ndarray of shape (num_frames,) with 1 for anomaly, 0 for normal
        """
        labels = np.zeros(num_frames, dtype=np.int32)
        
        if video_name in self.annotations:
            annotation = self.annotations[video_name]
            for start, end in annotation.get_anomaly_frames():
                # Clip to valid frame range
                start = max(0, start)
                end = min(num_frames - 1, end)
                labels[start:end+1] = 1
        
        return labels
    
    def extract_frames(
        self,
        video_name: str,
        frame_indices: Optional[List[int]] = None,
        resize: Tuple[int, int] = (128, 128),
        sample_rate: int = 1
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Extract frames from a video with corresponding labels.
        
        Args:
            video_name: Name of video file
            frame_indices: Specific frames to extract (None = all)
            resize: Target size for frames
            sample_rate: Sample every Nth frame
            
        Returns:
            Tuple of (frames array [N,H,W,C], labels array [N])
        """
        video_path = self.get_video_path(video_name)
        if video_path is None:
            raise FileNotFoundError(f"Video not found: {video_name}")
        
        cap = cv2.VideoCapture(str(video_path))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        # Generate frame-level labels
        all_labels = self.get_frame_level_labels(video_name, total_frames)
        
        # Determine which frames to extract
        if frame_indices is None:
            frame_indices = list(range(0, total_frames, sample_rate))
        
        frames = []
        labels = []
        
        for idx in frame_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret, frame = cap.read()
            if not ret:
                continue
            
            # Resize and convert BGR to RGB
            frame = cv2.resize(frame, resize)
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(frame)
            labels.append(all_labels[idx] if idx < len(all_labels) else 0)
        
        cap.release()
        
        return np.array(frames), np.array(labels)
    
    def get_test_videos(self, test_list_file: Optional[str] = None) -> List[str]:
        """
        Get list of test videos.
        
        Args:
            test_list_file: Path to test list file (e.g., Anomaly_Test.txt)
                          If None, returns all annotated videos
        """
        if test_list_file and Path(test_list_file).exists():
            with open(test_list_file, 'r') as f:
                return [line.strip() for line in f if line.strip()]
        
        # Return all annotated videos
        return list(self.annotations.keys())
    
    def get_normal_test_videos(self) -> List[str]:
        """Get list of normal test videos (no anomalies)."""
        normal_videos = []
        normal_dir = self.root_dir / "Testing_Normal_Videos_Anomaly"
        
        if normal_dir.exists():
            for video_file in normal_dir.glob("*.mp4"):
                normal_videos.append(video_file.name)
        
        return normal_videos
    
    def iterate_test_set(
        self,
        resize: Tuple[int, int] = (128, 128),
        sample_rate: int = 1,
        include_normal: bool = True
    ):
        """
        Generator that yields (video_name, frames, labels) for test set.
        
        Args:
            resize: Target frame size
            sample_rate: Sample every Nth frame
            include_normal: Include normal videos (all frames labeled 0)
        """
        # Anomaly videos
        for video_name in self.get_test_videos():
            try:
                frames, labels = self.extract_frames(
                    video_name, resize=resize, sample_rate=sample_rate
                )
                yield video_name, frames, labels
            except Exception as e:
                print(f"Error processing {video_name}: {e}")
        
        # Normal videos
        if include_normal:
            for video_name in self.get_normal_test_videos():
                try:
                    frames, labels = self.extract_frames(
                        video_name, resize=resize, sample_rate=sample_rate
                    )
                    yield video_name, frames, labels
                except Exception as e:
                    print(f"Error processing {video_name}: {e}")


def load_ucf_crime(root_dir: str, **kwargs) -> UCFCrimeDataset:
    """Convenience function to load UCF-Crime dataset."""
    return UCFCrimeDataset(root_dir, **kwargs)


# Demo usage
if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="UCF-Crime Dataset Loader")
    parser.add_argument("--root", type=str, required=True, help="UCF-Crime root directory")
    parser.add_argument("--video", type=str, help="Specific video to test")
    args = parser.parse_args()
    
    dataset = UCFCrimeDataset(args.root)
    print(f"Loaded {len(dataset.annotations)} video annotations")
    print(f"Found {len(dataset._video_cache)} video files")
    
    if args.video:
        if args.video in dataset.annotations:
            ann = dataset.annotations[args.video]
            print(f"\nAnnotation for {args.video}:")
            print(f"  Category: {ann.category}")
            print(f"  Anomaly segments: {ann.get_anomaly_frames()}")
        else:
            print(f"Video {args.video} not found in annotations")
