import csv
import sys
from collections import deque
import joblib
import numpy as np
import sklearn._loss._loss as _sklearn_loss

# Compatibility shim for bundles pickled under older scikit-learn releases (e.g. 1.6.x)
# where CyHalfBinomialLoss was serialized with top-level module name '_loss'.
sys.modules.setdefault("_loss", _sklearn_loss)

class LiveEmissionPredictor:
    def __init__(self, model_path="ml/emission_predictor.joblib", csv_path="ml/sensor_history.csv"):
        self.model_path = model_path
        self.csv_path = csv_path
        bundle = joblib.load(model_path)
        self.model = bundle["model"]
        self.scaler = bundle["scaler"]
        self.threshold = bundle["threshold"]

        # Track recent readings to calculate trends & learn from outcomes 3 steps later
        self.recent_mq135 = deque(maxlen=3)
        self.pending_features = deque(maxlen=4)
        self.new_samples_count = 0

    def process_reading(self, mq135, temperature, humidity):
        # 1. Append live sensor reading to sensor_history.csv
        with open(self.csv_path, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([mq135, temperature, humidity])

        # 2. Compute rate of change (delta) and 3-reading rolling mean
        prev_mq = self.recent_mq135[-1] if self.recent_mq135 else mq135
        delta = mq135 - prev_mq
        self.recent_mq135.append(mq135)
        roll3 = float(np.mean(self.recent_mq135))

        features = np.array([[mq135, temperature, humidity, delta, roll3]])
        features_scaled = self.scaler.transform(features)

        # 3. Predict whether future emissions will exceed threshold
        prediction = int(self.model.predict(features_scaled)[0])
        probability = float(self.model.predict_proba(features_scaled)[0][1])

        # 4. Online learning: label the feature vector from 3 steps ago using current MQ135
        self.pending_features.append(features)
        if len(self.pending_features) == 4:
            old_features = self.pending_features.popleft()
            actual_excessive = 1 if mq135 > self.threshold else 0

            self.scaler.partial_fit(old_features)
            old_scaled = self.scaler.transform(old_features)
            self.model.partial_fit(old_scaled, np.array([actual_excessive]))
            self.new_samples_count += 1

            # Save updated weights every 20 new samples
            if self.new_samples_count % 20 == 0:
                joblib.dump(
                    {"model": self.model, "scaler": self.scaler, "threshold": self.threshold},
                    self.model_path
                )

        return bool(prediction), round(probability * 100, 1)