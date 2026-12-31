import os
import random

# This project runs on the CPU only. Hide every GPU from TensorFlow before it is imported, and
# silence its INFO messages.
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import tensorflow as tf


class TFRuntime:
    """Process-wide TensorFlow setup (CPU only: threads, seeds)."""

    @staticmethod
    def configure(threads: int = 0) -> None:
        """Call once, before any TensorFlow op. ``threads`` = CPU threads (0 = TF default)."""
        try:
            tf.config.set_visible_devices([], "GPU")      # belt and braces next to the env var
        except (RuntimeError, ValueError):
            pass
        if threads and threads > 0:
            try:
                tf.config.threading.set_intra_op_parallelism_threads(int(threads))
                tf.config.threading.set_inter_op_parallelism_threads(1)
            except RuntimeError:
                pass                      # TensorFlow is already initialised

    @staticmethod
    def seed(seed: int) -> None:
        random.seed(seed)
        np.random.seed(seed)
        tf.keras.utils.set_random_seed(seed)

    @staticmethod
    def reset_session() -> None:
        tf.keras.backend.clear_session()

    @staticmethod
    def describe() -> str:
        return f"TensorFlow {tf.__version__} (CPU)"
