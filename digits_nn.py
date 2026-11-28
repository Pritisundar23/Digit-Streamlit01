"""Neural network from scratch (NumPy): training, prediction, image preprocessing."""
import os
import numpy as np

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model.npz")


def relu(z):
    return np.maximum(0, z)


def softmax(z):
    e = np.exp(z - z.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def forward(X, W1, b1, W2, b2):
    z1 = X @ W1 + b1
    a1 = relu(z1)
    return z1, a1, softmax(a1 @ W2 + b2)


def train(epochs=30, lr=0.1, batch=32, seed=0, verbose=True):
    from sklearn.datasets import load_digits
    from sklearn.model_selection import train_test_split

    digits = load_digits()
    X, y = digits.data / 16.0, digits.target
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42)
    Y_train = np.eye(10)[y_train]

    rng = np.random.default_rng(seed)
    W1 = rng.normal(0, 0.3, (64, 32)); b1 = np.zeros(32)
    W2 = rng.normal(0, 0.3, (32, 10)); b2 = np.zeros(10)

    for epoch in range(1, epochs + 1):
        idx = rng.permutation(len(X_train))
        for i in range(0, len(idx), batch):
            b = idx[i:i + batch]
            xb, yb = X_train[b], Y_train[b]
            z1, a1, p = forward(xb, W1, b1, W2, b2)
            dz2 = (p - yb) / len(b)
            dW2 = a1.T @ dz2; db2 = dz2.sum(0)
            dz1 = (dz2 @ W2.T) * (z1 > 0)
            dW1 = xb.T @ dz1; db1 = dz1.sum(0)
            W1 -= lr * dW1; b1 -= lr * db1
            W2 -= lr * dW2; b2 -= lr * db2

    acc = (forward(X_test, W1, b1, W2, b2)[2].argmax(1) == y_test).mean()
    if verbose:
        print(f"Test accuracy: {acc:.1%}")
    return dict(W1=W1, b1=b1, W2=W2, b2=b2, test_acc=acc)


def save_model(m, path=MODEL_PATH):
    np.savez(path, **m)


def load_model(path=MODEL_PATH):
    d = np.load(path)
    return {k: d[k] for k in d.files}


def predict(m, x64):
    """x64: array of 64 values in 0..1. Returns 10 probabilities."""
    return forward(x64.reshape(1, 64), m["W1"], m["b1"], m["W2"], m["b2"])[2][0]


def to_8x8(gray, fill=7.5, threshold=0.15):
    """gray: 2D array (0..1), ink bright on dark background.
    Crops to the drawing, centers it, shrinks to 8x8, scales to 0..1.
    Returns None if nothing is drawn."""
    ys, xs = np.where(gray > threshold)
    if len(xs) == 0:
        return None
    h, w = gray.shape
    min_x, max_x, min_y, max_y = xs.min(), xs.max(), ys.min(), ys.max()
    side = max(max_x - min_x + 1, max_y - min_y + 1)
    box = side * 8 / fill
    cx, cy = (min_x + max_x + 1) / 2, (min_y + max_y + 1) / 2
    x0, y0 = cx - box / 2, cy - box / 2
    cell = box / 8

    out = np.zeros((8, 8))
    for r in range(8):
        for c in range(8):
            xs0, xe = int(np.floor(x0 + c * cell)), int(np.ceil(x0 + (c + 1) * cell))
            ys0, ye = int(np.floor(y0 + r * cell)), int(np.ceil(y0 + (r + 1) * cell))
            n = max(1, (xe - xs0) * (ye - ys0))
            patch = gray[max(ys0, 0):min(ye, h), max(xs0, 0):min(xe, w)]
            out[r, c] = patch.sum() / n   # pixels outside the canvas count as 0
    mx = out.max()
    return (out / mx).flatten() if mx > 0 else out.flatten()