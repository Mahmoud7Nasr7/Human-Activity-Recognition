"""The five architectures. Variants of the proposed model differ from it by ONE change."""
from tensorflow.keras import layers, models


def build_cnn_baseline(input_shape=(128, 9), num_classes=6):
    return models.Sequential([
        layers.Input(shape=input_shape),
        layers.Conv1D(64, 3, padding="same", activation="relu"),
        layers.MaxPooling1D(2),
        layers.Conv1D(128, 3, padding="same", activation="relu"),
        layers.GlobalAveragePooling1D(),
        layers.Dropout(0.3),
        layers.Dense(64, activation="relu"),
        layers.Dense(num_classes, activation="softmax"),
    ], name="cnn")


def build_lstm_baseline(input_shape=(128, 9), num_classes=6):
    return models.Sequential([
        layers.Input(shape=input_shape),
        layers.LSTM(64, return_sequences=True),
        layers.Dropout(0.3),
        layers.LSTM(64),
        layers.Dropout(0.3),
        layers.Dense(64, activation="relu"),
        layers.Dense(num_classes, activation="softmax"),
    ], name="lstm")


def build_cnn_lstm(input_shape=(128, 9), num_classes=6, bidirectional=False,
                   batch_norm=False, name="cnn_lstm"):
    net = [layers.Input(shape=input_shape)]
    for filters in (64, 128):
        net.append(layers.Conv1D(filters, 3, padding="same"))
        if batch_norm:
            net.append(layers.BatchNormalization())
        net.append(layers.Activation("relu"))
    lstm = layers.LSTM(64)
    net += [
        layers.MaxPooling1D(2),
        layers.Dropout(0.3),
        layers.Bidirectional(lstm) if bidirectional else lstm,
        layers.Dropout(0.3),
        layers.Dense(64, activation="relu"),
        layers.Dense(num_classes, activation="softmax"),
    ]
    return models.Sequential(net, name=name)


BUILDERS = {
    "cnn": build_cnn_baseline,
    "lstm": build_lstm_baseline,
    "cnn_lstm": build_cnn_lstm,
    "cnn_bilstm": lambda: build_cnn_lstm(bidirectional=True, name="cnn_bilstm"),
    "cnn_lstm_bn": lambda: build_cnn_lstm(batch_norm=True, name="cnn_lstm_bn"),
}
