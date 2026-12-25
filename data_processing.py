
import json
import numpy as np
from sklearn.model_selection import train_test_split


class KWSDataset:
    def __init__(self, json_path="data.json", feature_key="mfe"):
        """
        feature_key: the key in data.json holding the features —
            "mfe" if using log-mel filterbank energy (recommended),
            "mfcc" if you're still on the older MFCC pipeline.
        """
        self.json_path = json_path
        self.feature_key = feature_key

        with open(json_path, "r") as fp:
            raw = json.load(fp)

        self.mapping = raw["mapping"]
        self.X = np.array(raw[feature_key], dtype=np.float32)   # (N, time_frames, n_mels)
        self.y = np.array(raw["labels"], dtype=np.int64)         # (N,)

        if len(self.X) == 0:
            raise ValueError(
                f"No samples found in {json_path}. Did preprocessing.py "
                f"actually finish running? Check for warnings/errors upstream."
            )

        self._validate()

    def _validate(self):
        """Sanity checks — catches the exact bugs we hit earlier before they reach training."""
        assert len(self.X) == len(self.y), "Feature/label count mismatch"
        assert len(self.mapping) == len(set(self.y.tolist())) or len(self.mapping) >= len(set(self.y.tolist())), \
            "Mapping size doesn't match number of unique labels — check preprocessing.py"
        assert self.X.ndim == 3, (
            f"Expected X shape (N, time_frames, n_mels), got {self.X.shape}. "
            f"If this has only ~4 time_frames, hop_length/num_segments are likely misconfigured."
        )

    @property
    def num_classes(self):
        return len(self.mapping)

    @property
    def input_shape(self):
        """Shape to pass into build_model() — includes the channel dim CNNs expect."""
        return (self.X.shape[1], self.X.shape[2], 1)

    def class_distribution(self):
        """Returns {class_name: count} — check this for imbalance before training."""
        labels, counts = np.unique(self.y, return_counts=True)
        return {self.mapping[l]: int(c) for l, c in zip(labels, counts)}

    def get_splits(self, test_size=0.2, val_size=0.2, random_state=42, stratify=True):
        """
        Returns X_train, X_val, X_test, y_train, y_val, y_test — all reshaped
        with the trailing channel dimension the CNN expects.

        val_size is applied AFTER the test split, i.e. as a fraction of the
        remaining train+val data (matches common sklearn usage patterns).
        """
        strat = self.y if stratify else None
        X_temp, X_test, y_temp, y_test = train_test_split(
            self.X, self.y, test_size=test_size, random_state=random_state, stratify=strat
        )

        strat2 = y_temp if stratify else None
        X_train, X_val, y_train, y_val = train_test_split(
            X_temp, y_temp, test_size=val_size, random_state=random_state, stratify=strat2
        )

        # Add channel dimension: (N, time, mel) -> (N, time, mel, 1)
        X_train = X_train[..., np.newaxis]
        X_val = X_val[..., np.newaxis]
        X_test = X_test[..., np.newaxis]

        return X_train, X_val, X_test, y_train, y_val, y_test

    def summary(self):
        print(f"Dataset: {self.json_path}")
        print(f"Total samples: {len(self.X)}")
        print(f"Feature shape per sample: {self.X.shape[1:]}")
        print(f"Classes ({self.num_classes}): {self.mapping}")
        print(f"Class distribution: {self.class_distribution()}")


if __name__ == "__main__":
    ds = KWSDataset("data.json")
    ds.summary()

    X_train, X_val, X_test, y_train, y_val, y_test = ds.get_splits(test_size=0.2, val_size=0.2)
    print(f"\nTrain: {X_train.shape}, Val: {X_val.shape}, Test: {X_test.shape}")
    print(f"Model input_shape to use: {ds.input_shape}")
    print(f"Model num_classes to use: {ds.num_classes}")