"""The link between the window (explorer.py) and the Julia server (server.jl).

Backend starts Julia in the background, follows its progress while it starts, and then
passes requests to it from a worker thread, so that the window never waits for Julia.
Results come back through poll(), which the window calls once per frame.
"""

import collections
import queue
import socket
import subprocess
import threading
from pathlib import Path

import numpy as np

IMAGE_SIZE = (128, 128)
N_PIXELS = IMAGE_SIZE[0] * IMAGE_SIZE[1]
N_CLASSES = 4
N_HIDDEN = 512
CLASSES = ["no anomaly", "cracking", "porosity", "lack of penetration"]


class Evaluation:
    """What the classifier gives for one image."""

    def __init__(self, values):
        self.probabilities = values[:N_CLASSES].astype(np.float64)
        self.hidden = values[N_CLASSES:]
        self.predicted = int(np.argmax(self.probabilities))
        self.active_units = int(np.count_nonzero(self.hidden > 0))


class Backend:
    def __init__(self, repo_root, dataset_dir, julia="julia", threads=4):
        self.repo_root = Path(repo_root)
        self.dataset_dir = str(dataset_dir)
        self.julia = julia
        self.threads = threads
        self.status = "Starting Julia"
        self.stages = []                 # the status messages so far, oldest first
        self.ready = False
        self.error = None                # set if Julia stops or a request fails
        self.busy = None                 # the kind of request that Julia is working on
        self.log = collections.deque(maxlen=40)
        self._process = None
        self._socket = None
        self._file = None
        self._jobs = collections.deque()
        self._wake = threading.Condition()
        self._results = queue.Queue()
        self._closing = False

    # ------------------------------------------------------------------ starting and stopping

    def start(self):
        script = self.repo_root / "weld_classification" / "counterfactual_explorer" / "server.jl"
        command = [self.julia, f"--threads={self.threads}", "--project=weld_classification", str(script), self.dataset_dir]
        try:
            self._process = subprocess.Popen(command, cwd=self.repo_root, stdout=subprocess.PIPE,
                                             stderr=subprocess.STDOUT, text=True, bufsize=1)
        except OSError as err:
            self.error = f"Julia could not be started ({err})"
            return
        threading.Thread(target=self._follow_start, daemon=True).start()

    def _follow_start(self):
        for line in self._process.stdout:
            line = line.rstrip()
            if line.startswith("STATUS "):
                self.status = line[7:]
                self.stages.append(self.status)
            elif line.startswith("READY "):
                try:
                    self._socket = socket.create_connection(("127.0.0.1", int(line[6:])))
                    self._socket.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                    self._file = self._socket.makefile("rwb")
                except OSError as err:
                    self.error = f"The window could not connect to Julia ({err})"
                    return
                self.ready = True
                threading.Thread(target=self._work, daemon=True).start()
            elif line:
                self.log.append(line)
        if not self._closing and self.error is None:
            self.error = "Julia stopped. " + " ".join(list(self.log)[-3:])

    def close(self):
        self._closing = True
        try:
            if self._file is not None:
                self._file.write(b"QUIT\n")
                self._file.flush()
        except OSError:
            pass
        if self._process is not None:
            try:
                self._process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self._process.terminate()

    # ------------------------------------------------------------------ requests

    def request(self, kind, tag=None, replace=False, **arguments):
        """Queue a request. With replace, a waiting request of the same kind is dropped first,
        so that only the latest image is classified when the image changes quickly."""
        with self._wake:
            if replace:
                self._jobs = collections.deque(job for job in self._jobs if job[0] != kind)
            self._jobs.append((kind, tag, arguments))
            self._wake.notify()

    def waiting(self, kind):
        with self._wake:
            return self.busy == kind or any(job[0] == kind for job in self._jobs)

    def cancel(self, kind):
        with self._wake:
            self._jobs = collections.deque(job for job in self._jobs if job[0] != kind)

    def poll(self):
        """The results that have arrived since the last call, as (kind, tag, result)."""
        results = []
        while True:
            try:
                results.append(self._results.get_nowait())
            except queue.Empty:
                return results

    def _work(self):
        while not self._closing:
            with self._wake:
                while not self._jobs:
                    self._wake.wait()
                kind, tag, arguments = self._jobs.popleft()
                self.busy = kind
            try:
                result = getattr(self, "_" + kind)(**arguments)
            except Exception as err:                     # the socket closed, or Julia reported an error
                if not self._closing:
                    self.error = f"{kind}: {err}"
                return
            finally:
                self.busy = None
            self._results.put((kind, tag, result))

    # ------------------------------------------------------------------ the protocol (see server.jl)

    def _send(self, line, *images):
        self._file.write(line.encode() + b"\n")
        for image in images:
            self._file.write(np.ascontiguousarray(image, dtype="<f4").tobytes())
        self._file.flush()
        reply = self._file.readline().decode().split()
        if not reply or reply[0] != "OK":
            raise RuntimeError(" ".join(reply[1:]) or "no reply from Julia")
        return reply[1:]

    def _floats(self, n):
        data = self._file.read(4 * n)
        if len(data) != 4 * n:
            raise RuntimeError("the reply from Julia was cut short")
        return np.frombuffer(data, dtype="<f4").copy()

    def _image(self):
        return self._floats(N_PIXELS).reshape(IMAGE_SIZE)

    def _catalogue(self):
        (n,) = self._send("CATALOGUE")
        rows = []
        for _ in range(int(n)):
            true_class, predicted, p_true, weld, file = self._file.readline().decode().rstrip("\n").split("\t")
            rows.append({"true": int(true_class) - 1, "predicted": int(predicted) - 1,
                         "p_true": float(p_true), "weld": weld, "file": file})
        return rows

    def _load(self, index):
        self._send(f"LOAD {index + 1}")
        return self._image()

    def _evaluate(self, image):
        self._send("EVAL", image)
        return Evaluation(self._floats(N_CLASSES + N_HIDDEN))

    def _steps(self, image, target, n_steps, step_size):
        taken, largest_gradient = self._send(f"STEPS {target + 1} {n_steps} {step_size}", image)
        taken = int(taken)
        changed = self._image()
        history = self._floats(N_CLASSES * taken).reshape(taken, N_CLASSES).astype(np.float64)
        return {"image": changed, "history": history, "largest_gradient": float(largest_gradient),
                "evaluation": Evaluation(self._floats(N_CLASSES + N_HIDDEN))}

    def _saliency(self, image, class_index):
        self._send(f"SALIENCY {class_index + 1}", image)
        return {"saliency": self._image(), "grad_cam": self._image()}
