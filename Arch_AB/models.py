"""Candidate trunks for the speed-matched A/B. Heads match Quoridor/Build_Model.py (policy + value only).

spec keys:
    blocks, filters, gp (tuple of block ids with global pooling), act ("relu" | "mish" | "swish"),
    block ("res" | "nbt"), inner (nbt inner width), se (bool), rep (bool), pool_filters
"""
import tensorflow as tf

from Net.ResNet.ResNet_Block import ResNet_Block, Global_Pool_Block

BN_MOMENTUM = 0.9


def activation(name):
    return tf.keras.layers.Activation({"relu": "relu", "mish": "mish", "swish": "silu"}[name])


class RepConv(tf.keras.layers.Layer):
    """3x3 conv trained as 3x3 + 1x1 branches, run as one 3x3 conv with the 1x1 folded into the centre tap."""

    def __init__(self, filters, **kwargs):
        super().__init__(**kwargs)
        self.filters = filters

    def build(self, input_shape):
        cin = input_shape[-1]
        self.k3 = self.add_weight(shape=(3, 3, cin, self.filters), initializer="he_normal", name="k3")
        self.k1 = self.add_weight(shape=(1, 1, cin, self.filters), initializer="he_normal", name="k1")

    def call(self, x):
        kernel = self.k3 + tf.pad(self.k1, [[1, 1], [1, 1], [0, 0], [0, 0]])
        return tf.nn.conv2d(x, tf.cast(kernel, x.dtype), 1, "SAME")


def conv3(filters, rep):
    if rep:
        return RepConv(filters)
    return tf.keras.layers.Conv2D(filters, 3, padding="same", use_bias=False, kernel_initializer="he_normal")


def bn():
    return tf.keras.layers.BatchNormalization(momentum=BN_MOMENTUM)


def squeeze_excite(x, filters, act):
    s = tf.keras.layers.GlobalAveragePooling2D()(x)
    s = tf.keras.layers.Dense(filters // 4, kernel_initializer="he_normal")(s)
    s = activation(act)(s)
    s = tf.keras.layers.Dense(filters, activation="sigmoid")(s)
    return x * tf.keras.layers.Reshape((1, 1, filters))(s)


def global_bias(x, filters, pool_filters, act):
    p = tf.keras.layers.Conv2D(pool_filters, 3, padding="same", use_bias=False, kernel_initializer="he_normal")(x)
    p = activation(act)(bn()(p))
    p = tf.keras.layers.Concatenate()([tf.keras.layers.GlobalAveragePooling2D()(p),
                                       tf.keras.layers.GlobalMaxPooling2D()(p)])
    p = tf.keras.layers.Dense(filters, use_bias=False, kernel_initializer="he_normal")(p)
    return tf.keras.layers.Reshape((1, 1, filters))(p)


def res_block(x, filters, act, gp=False, se=False, rep=False, pool_filters=32):
    h = activation(act)(bn()(x))
    bias = global_bias(h, filters, pool_filters, act) if gp else None
    h = conv3(filters, rep)(h)
    if bias is not None:
        h = h + bias
    h = activation(act)(bn()(h))
    h = conv3(filters, rep)(h)
    if se:
        h = squeeze_excite(h, filters, act)
    return x + h


def nbt_block(x, filters, inner, act, gp=False, se=False, rep=False, pool_filters=32):
    h = activation(act)(bn()(x))
    h = tf.keras.layers.Conv2D(inner, 1, use_bias=False, kernel_initializer="he_normal")(h)
    h = res_block(h, inner, act, gp=gp, rep=rep, pool_filters=pool_filters)
    h = res_block(h, inner, act, rep=rep)
    h = activation(act)(bn()(h))
    h = tf.keras.layers.Conv2D(filters, 1, use_bias=False, kernel_initializer="he_normal")(h)
    if se:
        h = squeeze_excite(h, filters, act)
    return x + h


def build(input_shape, policy_size, spec):
    filters, act = spec["filters"], spec.get("act", "relu")
    gp, se, rep = spec.get("gp", (1, 3)), spec.get("se", False), spec.get("rep", False)
    pool_filters = spec.get("pool_filters", 32)

    input_dtype = spec.get("input_dtype", "float16" if spec.get("input_fp16") else "float32")
    inputs = tf.keras.layers.Input(shape=input_shape, name="inputs", dtype=input_dtype)
    x = inputs
    if input_dtype == "uint8":
        x = tf.keras.ops.cast(x, "float16")
        x = tf.keras.ops.where(x > 127, x - 256, x)
    elif input_dtype == "int8":
        x = tf.keras.ops.cast(x, "float16")
    x = tf.keras.layers.Conv2D(filters, 3, padding="same", kernel_initializer="he_normal")(x)
    x = activation(act)(bn()(x))
    for i in range(spec["blocks"]):
        if spec.get("block", "res") == "nbt":
            x = nbt_block(x, filters, spec["inner"], act, gp=i in gp, se=se, rep=rep, pool_filters=pool_filters)
        elif act == "relu" and not se and not rep:
            x = (Global_Pool_Block(filters, pool_filters, (3, 3), bn_momentum=BN_MOMENTUM)(x) if i in gp
                 else ResNet_Block(filters, (3, 3), bn_momentum=BN_MOMENTUM)(x))
        else:
            x = res_block(x, filters, act, gp=i in gp, se=se, rep=rep, pool_filters=pool_filters)

    p = activation(act)(bn()(x))
    p = tf.keras.layers.Conv2D(32, 3, padding="same", kernel_initializer="he_normal")(p)
    p = activation(act)(bn()(p))
    p = tf.keras.layers.Conv2D(3, 1, padding="same", dtype="float32")(p)
    p = tf.keras.layers.Reshape((policy_size,), dtype="float32")(p)
    policy = tf.keras.layers.Activation("softmax", dtype="float32", name="policy")(p)

    v = activation(act)(bn()(x))
    v = tf.keras.layers.Conv2D(32, 1, padding="same", kernel_initializer="he_normal")(v)
    v = activation(act)(bn()(v))
    v = tf.keras.layers.Concatenate()([tf.keras.layers.GlobalAveragePooling2D()(v),
                                       tf.keras.layers.GlobalMaxPooling2D()(v)])
    v = tf.keras.layers.Dense(128, kernel_initializer="he_normal")(v)
    v = activation(act)(bn()(v))
    if spec.get("wdl"):
        v = tf.keras.layers.Dense(3, dtype="float32")(v)
        value = tf.keras.layers.Activation("softmax", dtype="float32", name="value")(v)
    else:
        v = tf.keras.layers.Dense(1, dtype="float32")(v)
        value = tf.keras.layers.Activation("tanh", dtype="float32", name="value")(v)
    return tf.keras.Model(inputs, [policy, value])
