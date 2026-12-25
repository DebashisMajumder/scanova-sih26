import tensorflow as tf
import numpy as np

from data_processing import KWSDataset


MODEL_PATH = "kws_model.keras"
OUTPUT_PATH = "model.tflite"

dataset = KWSDataset(
    json_path="data.json",
    feature_key="mfe"
)

X_train, X_val, X_test, y_train, y_val, y_test = dataset.get_splits(
    test_size=0.2,
    val_size=0.2,
    random_state=42,
    stratify=True
)


model = tf.keras.models.load_model(MODEL_PATH)


def representative_dataset():
    for i in range(min(500, len(X_train))):
        sample = X_train[i:i+1].astype(np.float32)
        yield [sample]


converter = tf.lite.TFLiteConverter.from_keras_model(model)

converter.optimizations = [tf.lite.Optimize.DEFAULT]

converter.representative_dataset = representative_dataset

converter.target_spec.supported_ops = [
    tf.lite.OpsSet.TFLITE_BUILTINS_INT8
]

converter.inference_input_type = tf.int8
converter.inference_output_type = tf.int8

tflite_model = converter.convert()

with open(OUTPUT_PATH, "wb") as f:
    f.write(tflite_model)

print("Saved:", OUTPUT_PATH)
print("Size:", len(tflite_model), "bytes")