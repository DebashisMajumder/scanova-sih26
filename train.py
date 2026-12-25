import keras

# from preprocessing import build_dataset_json
from data_processing import KWSDataset
from model_m import build_model
from keras.src.callbacks.monitor_callback import MonitorCallback

# build_dataset_json()                          # dataset/ -> data.json
ds = KWSDataset("data.json")
ds.summary()                                    # sanity check before training

X_train, X_val, X_test, y_train, y_val, y_test = ds.get_splits()
model = build_model(input_shape=ds.input_shape, num_classes=ds.num_classes)

reduce_lr = keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, min_lr=1e-6, verbose=1)
callback =  keras.callbacks.EarlyStopping(monitor='val_loss', patience=8, restore_best_weights=True, verbose=1)

model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
history = model.fit(X_train, y_train, validation_data=(X_val, y_val), epochs=100, batch_size=64, callbacks=[reduce_lr, callback])
model.summary()

import matplotlib.pyplot as plt

# Plot training history
plt.plot(model.history.history['accuracy'], label='Training Accuracy')
plt.plot(model.history.history['val_accuracy'], label='Validation Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.show()

model.save("kws_model.keras")