from typing import List, Tuple

import numpy as np
import tensorflow as tf

from learning.batch import Batch
from learning.checkpoint import Checkpoint
from learning.checkpoint_meta import CheckpointMeta
from learning.config import TrainConfig
from learning.learn_result import LearnResult
from learning.network import QNetwork
from learning.network_spec import NetworkSpec
from learning.q_agent import QAgent
from game.masking import allowed_from_obs


class DQNAgent(QAgent):
    """Double / Dueling DQN agent (TensorFlow 2.x, tf.keras + tf.function).

    Holds the online network, the target network and the optimizer.
    The target network follows the online one by soft (Polyak) updates, or by a hard copy
    every ``target_update_interval`` gradient steps when that is > 0.
    """

    def __init__(self, spec: NetworkSpec, learning_rate: float = 3e-4, double: bool = True,
                 grad_clip: float = 10.0, huber_delta: float = 1.0, tau: float = 0.005,
                 target_update_interval: int = 0, masked_targets: bool = False):
        super().__init__(spec)
        self.masked_targets = bool(masked_targets)
        self.double = bool(double)
        self.grad_clip = float(grad_clip)
        self.huber_delta = float(huber_delta)
        self.target_update_interval = int(target_update_interval)
        self._soft_update = self.target_update_interval <= 0
        self._tau = np.float32(tau if self._soft_update else 0.0)
        self._updates = 0

        self.online = QNetwork.create(spec)
        self.target = QNetwork.create(spec)
        self.target.set_weights(self.online.get_weights())
        self.optimizer = tf.keras.optimizers.Adam(learning_rate=float(learning_rate))
        if hasattr(self.optimizer, "build"):
            # Keras >= 2.11 / 3: create the optimizer's variables now, not inside tf.function.
            self.optimizer.build(self.online.trainable_variables)
        self._forward = self._build_forward()
        self._train_step = self._build_train_step()

    # ----------------------------------------------------------- construction
    @classmethod
    def from_config(cls, cfg: TrainConfig) -> "DQNAgent":
        tf.keras.backend.clear_session()
        tf.keras.utils.set_random_seed(cfg.seed)
        return cls(cfg.network_spec(), cfg.lr, cfg.double, cfg.grad_clip, cfg.huber_delta,
                   cfg.tau, cfg.target_update_interval, cfg.action_mask)

    @classmethod
    def from_checkpoint(cls, path: str) -> Tuple["DQNAgent", CheckpointMeta]:
        weights, meta = Checkpoint.load(path)
        agent = cls(meta.spec)
        agent.set_weights(weights)
        return agent, meta

    # ------------------------------------------------------------------ QAgent
    def q_values(self, obs_batch) -> np.ndarray:
        return self._forward(np.asarray(obs_batch, dtype=np.float32)).numpy()

    def learn(self, batch: Batch) -> LearnResult:
        loss, td_abs, q_mean = self._train_step(
            batch.obs, batch.act, batch.rew, batch.next_obs, batch.done, batch.disc,
            batch.weights, self._tau)
        self._updates += 1
        if not self._soft_update and self._updates % self.target_update_interval == 0:
            self.target.set_weights(self.online.get_weights())
        return LearnResult(float(loss), float(q_mean), td_abs.numpy())

    def set_learning_rate(self, lr: float) -> None:
        """Change the learning rate between steps. The optimizer keeps it in a variable, so the
        compiled train step is not retraced (the setter works on Keras 2 and Keras 3)."""
        self.optimizer.learning_rate = float(lr)

    def get_weights(self) -> List[np.ndarray]:
        return self.online.get_weights()

    def set_weights(self, weights: List[np.ndarray]) -> None:
        self.online.set_weights(weights)
        self.target.set_weights(weights)

    # ------------------------------------------------------- compiled functions
    def _build_forward(self):
        online = self.online

        @tf.function(input_signature=[tf.TensorSpec([None, self.spec.obs_dim], tf.float32)])
        def forward(x):
            return online(x)

        return forward

    def _build_train_step(self):
        online, target, optimizer = self.online, self.target, self.optimizer
        double, clip, delta = self.double, self.grad_clip, self.huber_delta
        masked = self.masked_targets
        f32 = tf.float32
        signature = [
            tf.TensorSpec([None, self.spec.obs_dim], f32),   # state
            tf.TensorSpec([None], tf.int64),                 # action
            tf.TensorSpec([None], f32),                      # n-step return
            tf.TensorSpec([None, self.spec.obs_dim], f32),   # next state
            tf.TensorSpec([None], f32),                      # done
            tf.TensorSpec([None], f32),                      # gamma ** n
            tf.TensorSpec([None], f32),                      # importance weight
            tf.TensorSpec([], f32),                          # tau (0 = no soft update)
        ]

        @tf.function(input_signature=signature)
        def train_step(s, a, r, s2, d, disc, w, tau):
            q_target_all = target(s2)
            penalty = 0.0           # forbidden next moves can never be chosen, so never bootstrap on them
            if masked:
                allowed = allowed_from_obs(
                    s2, lambda b: tf.cast(b, f32), lambda x: tf.reduce_max(x, axis=1, keepdims=True))
                penalty = (allowed - 1.0) * 1e9
            if double:      # online net picks the action, target net evaluates it
                best = tf.argmax(online(s2) + penalty, axis=1, output_type=tf.int64)
                q_next = tf.gather(q_target_all, best, batch_dims=1)
            else:
                q_next = tf.reduce_max(q_target_all + penalty, axis=1)
            y = r + disc * (1.0 - d) * q_next
            with tf.GradientTape() as tape:
                q = tf.gather(online(s), a, batch_dims=1)
                td = y - q
                abs_td = tf.abs(td)
                huber = tf.where(abs_td < delta, 0.5 * tf.square(td) / delta, abs_td - 0.5 * delta)
                loss = tf.reduce_mean(w * huber)
            grads = tape.gradient(loss, online.trainable_variables)
            if clip > 0:
                grads, _ = tf.clip_by_global_norm(grads, clip)
            optimizer.apply_gradients(zip(grads, online.trainable_variables))
            for t_var, o_var in zip(target.variables, online.variables):
                t_var.assign(t_var * (1.0 - tau) + o_var * tau)
            return loss, abs_td, tf.reduce_mean(q)

        return train_step
