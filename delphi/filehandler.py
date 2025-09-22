"""
Binary File Operations Module for Large File Processing

This module provides binary file operations for the large file processing system,
enabling reliable and efficient handling of large files up to 50MB with proper
encoding support and boundary preservation.
"""

import os

from typing import Tuple, Dict, Any


class FileHandlerError(Exception):
    """Custom exception for file handling errors."""
    pass

class FileHandler:
    """
    Handles binary file operations for large document processing in Docker environment.

    Provides:
    - Docker volume path mapping (/data for relative filenames)
    - Binary file existence and permission validation
    - Encoding compatibility testing with small buffer reading
    - File size calculation and limit enforcement
    - File modification detection (hash + timestamp)
    - Binary file reading with position accuracy
    - Content chunk extraction with holdback
    - Resource cleanup and error handling
    """

    # Default encodings to try in order of preference
    DEFAULT_ENCODINGS = ['utf-8', 'utf-16', 'latin-1', 'cp1252', 'iso-8859-1']
    MAX_FILE_SIZE = 50_000_000  # 50MB
    DOCKER_DATA_PATH = "/data"  # Mounted volume path for container
    PROCESS_BUFFER = 1_000_000

    def __init__(self, 
                 filename: str,
                 encoding: str = None,
                 max_file_size: int = MAX_FILE_SIZE,
                 file_size: int = None,
                 modification_time: str = None
                 ):

        self.file_path = FileHandler.resolve_docker_filename(filename)
        if not self.file_path.startswith("/data/"):
            raise FileHandlerError("File must be in the /data mounted partition")

        self.encoding = encoding or FileHandler.detect_encoding(self.file_path)["detected_encoding"]

        if not FileHandler.file_exists(self.file_path):
            raise FileNotFoundError(f"File '{self.file_path}' does not exist!")

        errors = []
        self.size = os.path.getsize(self.file_path)
        if self.size > max_file_size:
            errors.append(f"Filesize {self.size} is greater than allowed {max_file_size}!")
        elif file_size and self.size != file_size:
            errors.append(f"Filesize {file_size} does not match {self.size}!")

        self.modification_time = str(os.path.getmtime(self.file_path))
        if modification_time and self.modification_time != modification_time:
            errors.append(f"File modification time changed! {self.modification_time} != {modification_time}")

        if errors:
            raise FileHandlerError("\n".join(errors))

    @staticmethod
    def resolve_docker_filename(filename: str) -> str:
        """
        Resolve relative filenames to Docker data volume path.

        Args:
            filename: Input filename (relative or absolute)

        Returns:
            str: Resolved absolute path in Docker environment
        """
        if os.path.isabs(filename):
            # Already absolute, return as-is
            return filename

        # Relative path - map to Docker data volume
        return os.path.join(FileHandler.DOCKER_DATA_PATH, filename)

    @staticmethod
    def file_exists(filepath: str) -> bool:
        """
        Check if file exists and is readable.

        Args:
            filepath: Path to the file to validate

        Returns:
            bool: True if file exists and is readable
        """
        try:
            if not os.path.exists(filepath):
                return False

            if not os.path.isfile(filepath):
                return False

            # Check read permissions
            if not os.access(filepath, os.R_OK):
                return False

        except Exception:
            return False

        return True
            
    @staticmethod
    def detect_encoding(filepath: str, max_sample: int = 1024) -> Dict[str, Any]:
        """
        Detect file encoding by trying multiple encodings on a small sample.

        Args:
            filepath: Path to the file
            max_sample: Maximum bytes to sample for encoding detection

        Returns:
            Dict with encoding detection results
        """
        file_size = os.path.getsize(filepath)
        sample_size = min(max_sample, file_size)

        # Read sample bytes in binary mode
        with open(filepath, 'rb') as f:
            sample_bytes = f.read(sample_size)

        detected_encoding = None
        confidence = 0
        errors = []

        for encoding in FileHandler.DEFAULT_ENCODINGS:
            try:
                # Try to decode the sample
                decoded = sample_bytes.decode(encoding)
                detected_encoding = encoding

                # Calculate confidence based on decoded length and content
                ratio = len(decoded) / len(sample_bytes)
                if 0.5 < ratio < 2.0:  # Reasonable ratio for text content
                    confidence = min(100, int(ratio * 100))
                else:
                    confidence = 50

                break  # First successful encoding is good enough

            except (UnicodeDecodeError, LookupError) as e:
                errors.append(f"{encoding}: {e}")
                continue

        return {
            "detected_encoding": detected_encoding,
            "confidence": confidence,
            "sample_size": sample_size,
            "total_size": file_size,
            "errors": errors
        }

    def read_encoded_chunk(self, start_byte: int, length: int) -> Tuple[str, int]:
        """
        Read a specific byte range from file and decode to text.

        Args:
            filepath: Path to the file
            start_byte: Starting byte position
            length: Number of bytes to read
            encoding: Text encoding for decoding

        Returns:
            Tuple of (decoded_text, actual_bytes_read)

        Raises:
            FileHandlerError: If reading or decoding fails
        """
        try:
            with open(self.file_path, 'rb') as f:
                f.seek(start_byte)
                raw_bytes = f.read(length)

        except (OSError, IOError) as e:
            raise FileHandlerError(f"File read error: {e}")

        # Decode with specified encoding
        try:
            return raw_bytes.decode(self.encoding), len(raw_bytes)
        except UnicodeDecodeError as e:
            raise FileHandlerError(f"Decoding failed with {self.encoding}: {e}")
