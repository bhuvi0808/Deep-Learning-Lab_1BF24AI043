
import os
import zipfile
import urllib.request
import random
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import librosa

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)
from sklearn.preprocessing import StandardScaler


# =====================================================
# 1. CONFIGURATION
# =====================================================

SEED = 42
random.seed(SEED)
np.random.seed(SEED)

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "dataset"
RESULT_DIR = BASE_DIR / "results"

DATA_DIR.mkdir(exist_ok=True)
RESULT_DIR.mkdir(exist_ok=True)

ZIP_PATH = DATA_DIR / "fsdd.zip"
EXTRACT_DIR = DATA_DIR / "free-spoken-digit-dataset-master"
RECORDINGS_DIR = EXTRACT_DIR / "recordings"

SAMPLE_RATE = 8000
N_MFCC = 13
MAX_FRAMES = 50

HIDDEN_SIZE = 64
EPOCHS = 20
LEARNING_RATE = 0.005

print("NumPy RNN - Spoken Digit Classification")
print("Experiment started")


# =====================================================
# 2. DOWNLOAD FSDD DATASET
# =====================================================

def download_dataset():

    if not RECORDINGS_DIR.exists():

        print("\nDownloading Free Spoken Digit Dataset...")

        url = (
            "https://github.com/Jakobovski/"
            "free-spoken-digit-dataset/"
            "archive/refs/heads/master.zip"
        )

        urllib.request.urlretrieve(url, ZIP_PATH)

        print("Extracting dataset...")

        with zipfile.ZipFile(ZIP_PATH, "r") as zip_ref:
            zip_ref.extractall(DATA_DIR)

        print("Dataset downloaded successfully!")

    else:
        print("\nDataset already exists.")

    if not RECORDINGS_DIR.exists():
        raise FileNotFoundError(
            "Could not find recordings folder after extraction."
        )


# =====================================================
# 3. EXTRACT MFCC FEATURES
# =====================================================

def extract_mfcc(file_path):

    audio, sr = librosa.load(
        file_path,
        sr=SAMPLE_RATE,
        mono=True
    )

    mfcc = librosa.feature.mfcc(
        y=audio,
        sr=sr,
        n_mfcc=N_MFCC,
        n_fft=256,
        hop_length=128
    )

    # Shape: (time steps, MFCC features)
    mfcc = mfcc.T

    # Pad or truncate sequences
    if len(mfcc) < MAX_FRAMES:

        padding = np.zeros(
            (MAX_FRAMES - len(mfcc), N_MFCC)
        )

        mfcc = np.vstack((mfcc, padding))

    else:

        mfcc = mfcc[:MAX_FRAMES]

    return mfcc.astype(np.float64)


# =====================================================
# 4. LOAD SPOKEN DIGIT DATASET
# =====================================================

def load_data():

    download_dataset()

    print("\nExtracting MFCC features...")

    X = []
    y = []

    files = list(RECORDINGS_DIR.glob("*.wav"))

    if not files:
        raise FileNotFoundError(
            "No WAV recordings found in dataset."
        )

    for file_path in files:

        try:

            # Filename format: digit_speaker_index.wav
            digit = int(file_path.stem.split("_")[0])

            features = extract_mfcc(file_path)

            X.append(features)
            y.append(digit)

        except Exception as error:

            print("Skipping:", file_path.name, error)

    X = np.array(X, dtype=np.float64)
    y = np.array(y, dtype=np.int64)

    print("\nDataset loaded successfully!")
    print("Total recordings:", len(X))
    print("Feature shape:", X.shape)
    print("Number of classes:", len(np.unique(y)))

    return X, y


# =====================================================
# 5. NORMALIZE MFCC FEATURES
# =====================================================

def normalize_data(X_train, X_val, X_test):

    # Fit only on training data to avoid data leakage
    scaler = StandardScaler()

    train_shape = X_train.shape
    val_shape = X_val.shape
    test_shape = X_test.shape

    X_train = scaler.fit_transform(
        X_train.reshape(-1, N_MFCC)
    ).reshape(train_shape)

    X_val = scaler.transform(
        X_val.reshape(-1, N_MFCC)
    ).reshape(val_shape)

    X_test = scaler.transform(
        X_test.reshape(-1, N_MFCC)
    ).reshape(test_shape)

    return X_train, X_val, X_test


# =====================================================
# 6. SOFTMAX FUNCTION
# =====================================================

def softmax(z):

    z = z - np.max(z)

    exp_values = np.exp(z)

    return exp_values / np.sum(exp_values)


# =====================================================
# 7. BASIC RNN MODEL USING NUMPY
# =====================================================

class BasicRNN:

    def __init__(
        self,
        input_size,
        hidden_size,
        output_size
    ):

        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size

        self.Wx = np.random.randn(
            input_size, hidden_size
        ) * np.sqrt(1 / input_size)

        self.Wh = np.random.randn(
            hidden_size, hidden_size
        ) * np.sqrt(1 / hidden_size)

        self.Wy = np.random.randn(
            hidden_size, output_size
        ) * np.sqrt(1 / hidden_size)

        self.bh = np.zeros(hidden_size)
        self.by = np.zeros(output_size)

    # -------------------------------------------------
    # FORWARD PROPAGATION
    # -------------------------------------------------

    def forward(self, X):

        sequence_length = len(X)

        h = np.zeros(self.hidden_size)

        hidden_states = [h.copy()]

        for t in range(sequence_length):

            h = np.tanh(
                X[t] @ self.Wx
                + h @ self.Wh
                + self.bh
            )

            hidden_states.append(h.copy())

        logits = h @ self.Wy + self.by

        probabilities = softmax(logits)

        cache = {
            "X": X,
            "hidden_states": hidden_states,
            "probabilities": probabilities
        }

        return probabilities, cache

    # -------------------------------------------------
    # BACKPROPAGATION THROUGH TIME
    # -------------------------------------------------

    def backward(self, label, cache):

        X = cache["X"]

        hs = cache["hidden_states"]

        probabilities = cache["probabilities"]

        # Initialize gradients

        dWx = np.zeros_like(self.Wx)
        dWh = np.zeros_like(self.Wh)
        dWy = np.zeros_like(self.Wy)

        dbh = np.zeros_like(self.bh)
        dby = np.zeros_like(self.by)

        # Output layer gradient

        dy = probabilities.copy()
        dy[label] -= 1

        dWy += np.outer(hs[-1], dy)
        dby += dy

        # Gradient flowing into final hidden state

        dh_next = self.Wy @ dy

        # Backpropagation through time

        for t in reversed(range(len(X))):

            h = hs[t + 1]
            h_prev = hs[t]

            # Derivative of tanh

            dtanh = dh_next * (1 - h ** 2)

            dWx += np.outer(X[t], dtanh)

            dWh += np.outer(h_prev, dtanh)

            dbh += dtanh

            dh_next = self.Wh @ dtanh

        gradients = {
            "Wx": dWx,
            "Wh": dWh,
            "Wy": dWy,
            "bh": dbh,
            "by": dby
        }

        return gradients

    # -------------------------------------------------
    # CROSS-ENTROPY LOSS
    # -------------------------------------------------

    def loss(self, X, label):

        probabilities, cache = self.forward(X)

        return -np.log(
            probabilities[label] + 1e-12
        )

    # -------------------------------------------------
    # PARAMETER UPDATE
    # -------------------------------------------------

    def update(self, gradients, learning_rate):

        # Gradient clipping

        total_norm = np.sqrt(
            sum(np.sum(g ** 2) for g in gradients.values())
        )

        if total_norm > 5:

            scale = 5 / total_norm

            for key in gradients:
                gradients[key] *= scale

        self.Wx -= learning_rate * gradients["Wx"]
        self.Wh -= learning_rate * gradients["Wh"]
        self.Wy -= learning_rate * gradients["Wy"]

        self.bh -= learning_rate * gradients["bh"]
        self.by -= learning_rate * gradients["by"]

    # -------------------------------------------------
    # PREDICTION
    # -------------------------------------------------

    def predict(self, X):

        probabilities, _ = self.forward(X)

        return np.argmax(probabilities)


# =====================================================
# 8. NUMERICAL GRADIENT CHECKING
# =====================================================

def numerical_gradient_check():

    print("\nChecking analytical gradients...")

    np.random.seed(10)

    model = BasicRNN(
        input_size=3,
        hidden_size=4,
        output_size=2
    )

    X = np.random.randn(5, 3)

    label = 1

    _, cache = model.forward(X)

    analytical = model.backward(label, cache)

    epsilon = 1e-5

    parameters = [
        "Wx",
        "Wh",
        "Wy",
        "bh",
        "by"
    ]

    for name in parameters:

        parameter = getattr(model, name)

        numerical = np.zeros_like(parameter)

        for index in np.ndindex(parameter.shape):

            original = parameter[index]

            parameter[index] = original + epsilon

            loss_plus = model.loss(X, label)

            parameter[index] = original - epsilon

            loss_minus = model.loss(X, label)

            parameter[index] = original

            numerical[index] = (
                loss_plus - loss_minus
            ) / (2 * epsilon)

        analytical_grad = analytical[name]

        numerator = np.linalg.norm(
            analytical_grad - numerical
        )

        denominator = (
            np.linalg.norm(analytical_grad)
            + np.linalg.norm(numerical)
            + 1e-12
        )

        relative_error = numerator / denominator

        print(
            f"{name}: Relative Error = "
            f"{relative_error:.10f}"
        )

        if relative_error < 1e-6:
            print("Gradient verification PASSED")
        else:
            print("Gradient verification FAILED")


# =====================================================
# 9. TRAINING FUNCTION
# =====================================================

def train_model(model, X_train, y_train, X_val, y_val):

    train_losses = []
    val_accuracies = []

    print("\nTraining NumPy RNN...")

    for epoch in range(EPOCHS):

        indices = np.random.permutation(len(X_train))

        total_loss = 0

        for i in indices:

            X = X_train[i]
            label = y_train[i]

            probabilities, cache = model.forward(X)

            loss = -np.log(
                probabilities[label] + 1e-12
            )

            gradients = model.backward(
                label, cache
            )

            model.update(
                gradients,
                LEARNING_RATE
            )

            total_loss += loss

        average_loss = total_loss / len(X_train)

        predictions = [
            model.predict(X)
            for X in X_val
        ]

        val_accuracy = accuracy_score(
            y_val,
            predictions
        )

        train_losses.append(average_loss)
        val_accuracies.append(val_accuracy)

        print(
            f"Epoch {epoch + 1}/{EPOCHS} | "
            f"Loss: {average_loss:.4f} | "
            f"Validation Accuracy: {val_accuracy:.4f}"
        )

    return train_losses, val_accuracies


# =====================================================
# 10. EVALUATION
# =====================================================

def evaluate_model(model, X_test, y_test):

    predictions = [
        model.predict(X)
        for X in X_test
    ]

    accuracy = accuracy_score(
        y_test,
        predictions
    )

    print("\nFINAL TEST RESULTS")

    print("Test Accuracy:", round(accuracy, 4))

    print("\nClassification Report:")

    print(
        classification_report(
            y_test,
            predictions,
            labels=list(range(10)),
            zero_division=0
        )
    )

    cm = confusion_matrix(
        y_test,
        predictions,
        labels=list(range(10))
    )

    plt.figure(figsize=(9, 7))

    plt.imshow(cm, cmap="Blues")

    plt.title("Spoken Digit Confusion Matrix")

    plt.xlabel("Predicted Digit")
    plt.ylabel("Actual Digit")

    plt.xticks(range(10))
    plt.yticks(range(10))

    plt.colorbar()

    for i in range(10):
        for j in range(10):

            plt.text(
                j, i,
                str(cm[i, j]),
                ha="center",
                va="center"
            )

    plt.tight_layout()

    plt.savefig(
        RESULT_DIR / "confusion_matrix.png"
    )

    plt.close()

    return accuracy


# =====================================================
# 11. HIDDEN STATE VISUALIZATION
# =====================================================

def visualize_hidden_states(model, X):

    _, cache = model.forward(X)

    hidden_states = np.array(
        cache["hidden_states"][1:]
    )

    plt.figure(figsize=(12, 6))

    plt.imshow(
        hidden_states.T,
        aspect="auto",
        cmap="viridis",
        interpolation="nearest"
    )

    plt.colorbar(label="Hidden State Activation")

    plt.xlabel("Time Step")
    plt.ylabel("Hidden Neuron")

    plt.title("RNN Hidden State Evolution")

    plt.tight_layout()

    plt.savefig(
        RESULT_DIR / "hidden_state_evolution.png"
    )

    plt.close()

    print("Hidden state visualization saved.")


# =====================================================
# 12. TRAINING VISUALIZATION
# =====================================================

def plot_training(history, validation_accuracy):

    plt.figure(figsize=(8, 5))

    plt.plot(
        history,
        marker="o",
        label="Training Loss"
    )

    plt.title("RNN Training Loss")

    plt.xlabel("Epoch")
    plt.ylabel("Cross Entropy Loss")

    plt.legend()
    plt.grid()

    plt.tight_layout()

    plt.savefig(
        RESULT_DIR / "training_loss.png"
    )

    plt.close()

    plt.figure(figsize=(8, 5))

    plt.plot(
        validation_accuracy,
        marker="o",
        label="Validation Accuracy"
    )

    plt.title("RNN Validation Accuracy")

    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")

    plt.legend()
    plt.grid()

    plt.tight_layout()

    plt.savefig(
        RESULT_DIR / "validation_accuracy.png"
    )

    plt.close()


# =====================================================
# 13. MAIN PROGRAM
# =====================================================

def main():

    # Verify BPTT gradients

    numerical_gradient_check()

    # Load MFCC dataset

    X, y = load_data()

    # Train, validation and test split

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=SEED,
        stratify=y
    )

    X_train, X_val, y_train, y_val = train_test_split(
        X_train,
        y_train,
        test_size=0.20,
        random_state=SEED,
        stratify=y_train
    )

    print("\nDataset split:")

    print("Training:", len(X_train))
    print("Validation:", len(X_val))
    print("Testing:", len(X_test))

    # Normalize data

    X_train, X_val, X_test = normalize_data(
        X_train,
        X_val,
        X_test
    )

    # Create RNN

    model = BasicRNN(
        input_size=N_MFCC,
        hidden_size=HIDDEN_SIZE,
        output_size=10
    )

    # Train

    train_losses, val_accuracies = train_model(
        model,
        X_train,
        y_train,
        X_val,
        y_val
    )

    # Evaluate

    accuracy = evaluate_model(
        model,
        X_test,
        y_test
    )

    # Visualizations

    plot_training(
        train_losses,
        val_accuracies
    )

    visualize_hidden_states(
        model,
        X_test[0]
    )

    # Save model parameters

    np.savez(
        RESULT_DIR / "rnn_model.npz",
        Wx=model.Wx,
        Wh=model.Wh,
        Wy=model.Wy,
        bh=model.bh,
        by=model.by
    )

    print("\n================================")
    print("EXPERIMENT COMPLETED SUCCESSFULLY")
    print("================================")

    print("Final Test Accuracy:", round(accuracy, 4))

    print("\nCheck the results folder for graphs.")


if __name__ == "__main__":
    main()
