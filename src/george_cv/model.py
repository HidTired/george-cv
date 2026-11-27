import tensorflow as tf

def build_model(image_size=(224, 224), weights="imagenet"):
    base = tf.keras.applications.MobileNetV2(
        input_shape=(*image_size, 3), include_top=False,
        weights=None if weights == "none" else weights
    )
    base.trainable = False
    inputs = tf.keras.Input(shape=(*image_size, 3))
    # MobileNetV2 preprocessing expects pixel values in [-1, 1].
    x = tf.keras.applications.mobilenet_v2.preprocess_input(inputs)
    x = base(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.25)(x)
    outputs = tf.keras.layers.Dense(1, activation="sigmoid")(x)
    model = tf.keras.Model(inputs, outputs)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="binary_crossentropy",
        metrics=["accuracy", tf.keras.metrics.AUC(name="auc")]
    )
    return model


def load_binary_model(path):
    """Load a fixed-size RGB classifier and return its input dimensions."""
    model = tf.keras.models.load_model(path, compile=False)
    input_shape = model.input_shape
    output_shape = model.output_shape
    if (not isinstance(input_shape, tuple) or len(input_shape) != 4
            or None in input_shape[1:] or input_shape[3] != 3
            or not isinstance(output_shape, tuple) or len(output_shape) != 2
            or output_shape[1] != 1):
        raise ValueError("Expected one fixed-size RGB input and one binary probability")
    return model, input_shape[1:3]
