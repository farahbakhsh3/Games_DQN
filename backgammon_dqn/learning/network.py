import tensorflow as tf

from learning.network_spec import NetworkSpec


class QNetwork(tf.keras.Model):
    """MLP Q-network with an optional dueling head (V(s) + A(s,a) - mean A)."""

    def __init__(self, spec: NetworkSpec):
        super().__init__()
        self.spec = spec
        self.trunk = tf.keras.Sequential(
            [tf.keras.layers.Dense(h, activation="relu") for h in spec.hidden])
        head_units = max(32, spec.hidden[-1] // 2)
        if spec.dueling:
            self.value = tf.keras.Sequential([
                tf.keras.layers.Dense(head_units, activation="relu"),
                tf.keras.layers.Dense(1)])
            self.advantage = tf.keras.Sequential([
                tf.keras.layers.Dense(head_units, activation="relu"),
                tf.keras.layers.Dense(spec.n_actions)])
        else:
            self.q_out = tf.keras.layers.Dense(spec.n_actions)

    def call(self, x):
        z = self.trunk(x)
        if not self.spec.dueling:
            return self.q_out(z)
        adv = self.advantage(z)
        return self.value(z) + adv - tf.reduce_mean(adv, axis=1, keepdims=True)

    @classmethod
    def create(cls, spec: NetworkSpec) -> "QNetwork":
        """Create the network and its variables.

        (Deliberately not called ``build``: that name belongs to ``tf.keras.layers.Layer.build``,
        which Keras itself calls on the first forward pass.)
        """
        net = cls(spec)
        net(tf.zeros((1, spec.obs_dim), tf.float32))
        return net
