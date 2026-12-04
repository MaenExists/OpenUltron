"""RealWorld: Ultron's first contact with reality, through the laptop webcam.

The live camera image is the world. It is downsampled to a coarse scene grid (default 32×24 cells) and each cell is
quantized to 4 brightness levels using per-frame quartiles, which makes it robust to lighting. These are the same
4 "cell types" the gridworld uses, so the senses, cortex, memory and planner work unchanged.

Each sibling is a gaze: a 5×5 window on the scene. Its actions move the gaze (stay/up/down/left/right), so it acts
in the real world by choosing where to look. The world also changes by itself (people, light), and
predicting that is the real learning problem.

Time is real: one step per new camera frame. There is no hunger (energy stays 1), so curiosity, novelty and
information gain drive where Ultron looks.

Privacy: frames live only in RAM. Only 5×5 four-level glimpses enter Ultron's memory; no image is written to disk.
"""
from __future__ import annotations

import subprocess
import threading
import time

import numpy as np

from ultron.world.gridworld import ACTIONS


class Camera:
    def __init__(self, device="/dev/video0", w=32, h=24, fps=15):
        self.w, self.h = w, h
        self.proc = subprocess.Popen(
            ["ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "v4l2", "-framerate", str(fps),
             "-video_size", "320x240", "-i", device, "-vf", f"scale={w}:{h},format=gray", "-f", "rawvideo", "-"],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        self.frame = None
        self.count = 0
        self.lock = threading.Condition()
        self.alive = True
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        n = self.w * self.h
        while self.alive:
            buf = self.proc.stdout.read(n)
            if len(buf) < n:
                self.alive = False
                break
            with self.lock:
                self.frame = np.frombuffer(buf, np.uint8).reshape(self.h, self.w)
                self.count += 1
                self.lock.notify_all()

    def next_frame(self, after: int, timeout=5.0):
        with self.lock:
            self.lock.wait_for(lambda: self.count > after or not self.alive, timeout)
            if self.frame is None:
                raise RuntimeError("camera produced no frames")
            return self.frame.copy(), self.count

    def close(self):
        self.alive = False
        self.proc.terminate()


class Microphone:
    """Hearing: a live, scrolling log-spectrogram (bands × recent time slices) as the scene.
    Raw audio stays in RAM; only coarse band energies are kept."""

    def __init__(self, w=32, h=24, fps=15, rate=8000, device="default"):
        self.w, self.h, self.rate = w, h, rate
        self.hop = rate // fps
        self.proc = subprocess.Popen(["arecord", "-q", "-D", device, "-f", "S16_LE", "-r", str(rate), "-c", "1", "-t", "raw"],
                                     stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        n_fft = 1024
        freqs = np.fft.rfftfreq(n_fft, 1 / rate)
        edges = np.geomspace(60, rate / 2, h + 1)
        self.bands = [(freqs >= lo) & (freqs < hi) for lo, hi in zip(edges[:-1], edges[1:])]
        self.bands = [b if b.any() else (np.abs(freqs - lo) == np.abs(freqs - lo).min()) for b, lo in zip(self.bands, edges[:-1])]
        self.n_fft = n_fft
        self.window = np.hanning(n_fft)
        self.spec = np.zeros((h, w), np.float32)
        self.buf = np.zeros(n_fft, np.float32)
        self.frame = None
        self.count = 0
        self.lock = threading.Condition()
        self.alive = True
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        while self.alive:
            raw = self.proc.stdout.read(self.hop * 2)
            if len(raw) < self.hop * 2:
                self.alive = False
                break
            x = np.frombuffer(raw, np.int16).astype(np.float32) / 32768.0
            self.buf = np.concatenate([self.buf[len(x):], x])
            mag = np.abs(np.fft.rfft(self.buf * self.window))
            col = np.log1p(np.array([mag[b].mean() for b in self.bands]) * 100)[::-1]  # high frequencies on top
            with self.lock:
                self.spec = np.concatenate([self.spec[:, 1:], col[:, None]], 1)
                self.frame = self.spec
                self.count += 1
                self.lock.notify_all()

    next_frame = Camera.next_frame
    close = Camera.close


def quantize(frame: np.ndarray) -> np.ndarray:
    q = np.quantile(frame, [0.25, 0.5, 0.75])
    if q[0] == q[2]:  # flat frame (e.g. covered camera): everything one level
        return np.zeros(frame.shape, np.int8)
    return np.digitize(frame, q).astype(np.int8)  # 0..3


class RealWorld:
    def __init__(self, cfg, n_envs: int, seed: int = 0, camera: Camera | None = None):
        self.cfg = cfg
        self.B = n_envs
        self.r = cfg.view // 2
        self.rng = np.random.default_rng(seed)
        if camera is None:
            src = Microphone if getattr(cfg, "real_source", "camera") == "mic" else Camera
            camera = src(w=cfg.size, h=max(cfg.view, cfg.size * 3 // 4))
        self.cam = camera
        self.H, self.W = self.cam.h, self.cam.w
        self.S = max(self.H, self.W)
        self.gaze = np.zeros((n_envs, 2), np.int64)
        self.energy = np.ones(n_envs, np.float32)
        self.seen = 0
        self.scene = None
        self._bidx = np.arange(n_envs)
        self._ar = np.arange(cfg.view)

    def reset(self):
        frame, self.seen = self.cam.next_frame(0)
        self.scene = quantize(frame)
        self.gaze[:, 0] = self.rng.integers(self.r, self.H - self.r, self.B)
        self.gaze[:, 1] = self.rng.integers(self.r, self.W - self.r, self.B)
        return self.observe()

    def step(self, actions):
        actions = np.asarray(actions, np.int64)
        target = self.gaze + ACTIONS[actions]
        ok = ((target[:, 0] >= self.r) & (target[:, 0] < self.H - self.r) &
              (target[:, 1] >= self.r) & (target[:, 1] < self.W - self.r))
        bumped = (actions != 0) & ~ok
        self.gaze = np.where(ok[:, None], target, self.gaze)
        frame, self.seen = self.cam.next_frame(self.seen)   # real time: wait for the next frame
        self.scene = quantize(frame)
        z = np.zeros(self.B, bool)
        return self.observe(), {"ate": z, "died": z.copy(), "bumped": bumped, "new_map": z.copy()}

    def observe(self):
        rows = self.gaze[:, 0:1] - self.r + self._ar[None]
        cols = self.gaze[:, 1:2] - self.r + self._ar[None]
        view = self.scene[rows[:, :, None], cols[:, None, :]]
        return {"view": view.astype(np.int64), "energy": self.energy.copy()}

    def free_cells(self, b):
        return (self.H - 2 * self.r) * (self.W - 2 * self.r)

    def state_dict(self):
        return {"gaze": self.gaze.copy()}

    def load_state_dict(self, s):
        self.gaze = np.array(s["gaze"])
