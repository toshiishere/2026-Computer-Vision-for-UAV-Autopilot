"""Write timestamped MP4 previews at a fixed playback frame rate."""
from datetime import datetime
import sys

import cv2

from .config import RECORD_DIRECTORY, RECORD_FPS


class RunRecording:
    def __init__(self, prefix='final'):
        timestamp = datetime.now().strftime('%Y-%m-%d_%H-%M-%S_%f')
        self.path = RECORD_DIRECTORY / f'{prefix}_{timestamp}.mp4'
        self.writer = None
        self.failed = False

    def write(self, frame, now, last=False):
        if self.failed:
            return
        if self.writer is None:
            self.size = (frame.shape[1], frame.shape[0])
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                self.writer = cv2.VideoWriter(str(self.path), cv2.VideoWriter_fourcc(*'mp4v'),
                                              RECORD_FPS, self.size)
                if not self.writer.isOpened():
                    raise OSError('MP4 encoder could not be opened')
            except (OSError, cv2.error) as error:
                self.close()
                self.failed = True
                print(f'Recording unavailable: {error}', file=sys.stderr)
                return
            self.started = now
            self.frames_written = 0
            self.previous = None
            print(f'Recording: {self.path}')

        if (frame.shape[1], frame.shape[0]) != self.size:
            frame = cv2.resize(frame, self.size)
        # Fill elapsed recording time with the last view when the UI stalls.
        frame_index = int((now - self.started) * RECORD_FPS)
        try:
            while self.frames_written < frame_index:
                self.writer.write(self.previous)
                self.frames_written += 1
            if last or self.frames_written == frame_index:
                self.writer.write(frame)
                self.frames_written += 1
        except cv2.error as error:
            self.close()
            self.failed = True
            print(f'Recording stopped: {error}', file=sys.stderr)
        self.previous = frame

    def close(self):
        if self.writer is not None:
            self.writer.release()
            self.writer = None
