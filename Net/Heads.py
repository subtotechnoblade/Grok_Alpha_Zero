import tensorflow as tf


def value_output(value, train_config):
    """Last value layer: tanh "value", or a win/draw/loss softmax "wdl" when wdl_head is on."""
    if train_config.get("wdl_head", False):
        value = tf.keras.layers.Dense(3, dtype="float32", name="value_3")(value)
        return tf.keras.layers.Activation("softmax", dtype="float32", name="wdl")(value)
    value = tf.keras.layers.Dense(1, dtype="float32", name="value_3")(value)  # MUST NAME THIS "value"
    return tf.keras.layers.Activation("tanh", dtype="float32", name="value")(value)


def _source(tensor):
    op = tensor._keras_history.operation
    while not isinstance(op, tf.keras.layers.Layer):
        tensor = op.input
        op = tensor._keras_history.operation
    return tensor, op


def policy_head_layers(model):
    """The policy head's weighted layers: the conv and BatchNorm before policy_2, policy_2 itself and any other conv
    reading the same features (the opponent policy). Found through the graph, Cast ops included."""
    policy_2 = model.get_layer("policy_2")
    features, op = _source(policy_2.input)
    layers = []
    while len(layers) < 2:
        _, op = _source(op.input)
        if op.weights:
            layers.append(op)
    siblings = [l for l in model.layers if isinstance(l, tf.keras.layers.Conv2D) and l is not policy_2
                and _source(l.input)[0] is features]
    return layers + [policy_2] + siblings


LAYER_GROUPS = {"policy_head": policy_head_layers}


def extra_heads(trunk, policy_features, policy_channels, policy_size, train_config, bn_momentum, num_aux_heads=None,
                opponent_own_head=False):
    """Extra outputs, in this order: soft_policy, opponent_policy, aux, moves_left. Only moves_left is exported."""
    outputs = []
    if train_config.get("soft_policy", False):
        soft = tf.keras.layers.BatchNormalization(momentum=bn_momentum)(trunk)
        soft = tf.keras.layers.Activation("relu")(soft)
        soft = tf.keras.layers.Conv2D(32, (3, 3), padding="same", kernel_initializer='he_normal')(soft)
        soft = tf.keras.layers.BatchNormalization(momentum=bn_momentum)(soft)
        soft = tf.keras.layers.Activation("relu")(soft)
        soft = tf.keras.layers.Conv2D(policy_channels, (1, 1), padding="same", dtype="float32")(soft)
        soft = tf.keras.layers.Reshape((policy_size,), dtype="float32")(soft)
        outputs.append(tf.keras.layers.Activation("softmax", dtype="float32", name="soft_policy")(soft))

    if train_config.get("opponent_policy", False):
        features = policy_features
        if opponent_own_head:
            features = tf.keras.layers.BatchNormalization(momentum=bn_momentum)(trunk)
            features = tf.keras.layers.Activation("relu")(features)
            features = tf.keras.layers.Conv2D(32, (3, 3), padding="same", kernel_initializer='he_normal')(features)
            features = tf.keras.layers.BatchNormalization(momentum=bn_momentum)(features)
            features = tf.keras.layers.Activation("relu")(features)
        opponent = tf.keras.layers.Conv2D(policy_channels, (1, 1), padding="same", dtype="float32")(features)
        opponent = tf.keras.layers.Reshape((policy_size,), dtype="float32")(opponent)
        outputs.append(tf.keras.layers.Activation("softmax", dtype="float32", name="opponent_policy")(opponent))

    if train_config.get("aux_heads", False):
        if not num_aux_heads:
            raise ValueError("aux_heads is on but this game defines no auxiliary targets")
        aux = tf.keras.layers.BatchNormalization(momentum=bn_momentum)(trunk)
        aux = tf.keras.layers.Activation("relu")(aux)
        aux = tf.keras.layers.Conv2D(32, (1, 1), padding="same", kernel_initializer='he_normal')(aux)
        aux = tf.keras.layers.BatchNormalization(momentum=bn_momentum)(aux)
        aux = tf.keras.layers.Activation("relu")(aux)
        aux = tf.keras.layers.Concatenate()([tf.keras.layers.GlobalAveragePooling2D()(aux),
                                             tf.keras.layers.GlobalMaxPooling2D()(aux)])
        aux = tf.keras.layers.Dense(128, kernel_initializer='he_normal')(aux)
        aux = tf.keras.layers.BatchNormalization(momentum=bn_momentum)(aux)
        aux = tf.keras.layers.Activation("relu")(aux)
        outputs.append(tf.keras.layers.Dense(num_aux_heads, dtype="float32", name="aux")(aux))

    if train_config.get("moves_left_head", False):
        moves = tf.keras.layers.BatchNormalization(momentum=bn_momentum)(trunk)
        moves = tf.keras.layers.Activation("relu")(moves)
        moves = tf.keras.layers.Conv2D(32, (1, 1), padding="same", kernel_initializer='he_normal')(moves)
        moves = tf.keras.layers.BatchNormalization(momentum=bn_momentum)(moves)
        moves = tf.keras.layers.Activation("relu")(moves)
        moves = tf.keras.layers.Concatenate()([tf.keras.layers.GlobalAveragePooling2D()(moves),
                                               tf.keras.layers.GlobalMaxPooling2D()(moves)])
        moves = tf.keras.layers.Dense(64, kernel_initializer='he_normal')(moves)
        moves = tf.keras.layers.BatchNormalization(momentum=bn_momentum)(moves)
        moves = tf.keras.layers.Activation("relu")(moves)
        outputs.append(tf.keras.layers.Dense(1, dtype="float32", name="moves_left")(moves))
    return outputs
