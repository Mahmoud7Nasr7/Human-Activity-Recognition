"""One shared training recipe for every model, with on-disk caching per (model, seed)."""
import json
import os

import tensorflow as tf
from tensorflow.keras import callbacks, models, optimizers

from src.models import BUILDERS


def compile_and_train(model, X_train, y_train, X_val, y_val, learning_rate=1e-3,
                      batch_size=64, epochs=40, patience=8, verbose=2):
    model.compile(optimizer=optimizers.Adam(learning_rate),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    stop = callbacks.EarlyStopping(monitor="val_loss", patience=patience,
                                   restore_best_weights=True)
    return model.fit(X_train, y_train, validation_data=(X_val, y_val), epochs=epochs,
                     batch_size=batch_size, callbacks=[stop], verbose=verbose)


def run_one(name, seed, data, out_dir="results/runs", retrain=True):
    """Return (model, history dict). Loads a saved run unless retrain=True."""
    os.makedirs(out_dir, exist_ok=True)
    stem = os.path.join(out_dir, f"{name}_seed{seed}")
    if not retrain and os.path.exists(stem + ".json"):
        with open(stem + ".json") as f:
            return models.load_model(stem + ".keras"), json.load(f)
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(seed)
    model = BUILDERS[name]()
    h = compile_and_train(model, data["X_train"], data["y_train"],
                          data["X_val"], data["y_val"], verbose=0).history
    h = {k: [float(x) for x in v] for k, v in h.items()}
    model.save(stem + ".keras")
    with open(stem + ".json", "w") as f:
        json.dump(h, f)
    return model, h
