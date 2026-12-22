"""
Project 20 — Quantum Machine Learning Classifier (VQC & Quantum Kernel SVM)
1M1B Quantum Computing Virtual Internship

Primary experiment:
- make_moons, 120 samples, noise=0.15, 90 train / 30 test
- Classical Linear SVM and RBF SVM
- 2-qubit ZZFeatureMap + FidelityQuantumKernel + QSVC
- 2-qubit ZZFeatureMap + RealAmplitudes + VQC (COBYLA)
- 2D decision boundary comparison

Optional real-world extension:
- Wine dataset, classes 0 and 1, PCA to four components, 4-qubit QSVC.

This is a simulation-based educational project. It does not claim quantum
advantage or execution on quantum hardware.
"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_moons, make_circles, load_wine
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.decomposition import PCA
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from qiskit.circuit.library import ZZFeatureMap, RealAmplitudes
from qiskit.primitives import StatevectorSampler
from qiskit_machine_learning.kernels import FidelityQuantumKernel
from qiskit_machine_learning.algorithms import QSVC, VQC
from qiskit_algorithms.optimizers import COBYLA


RANDOM_STATE = 42
OUT = "outputs"


def ensure_output_dir():
    import os
    os.makedirs(OUT, exist_ok=True)


def make_primary_data():
    X, y = make_moons(n_samples=120, noise=0.15, random_state=RANDOM_STATE)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=30, stratify=y, random_state=RANDOM_STATE
    )
    scaler = MinMaxScaler(feature_range=(0, np.pi))
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)
    return X_train, X_test, y_train, y_test


def build_quantum_kernel():
    feature_map = ZZFeatureMap(
        feature_dimension=2,
        reps=2,
        entanglement="linear"
    )
    sampler = StatevectorSampler()
    quantum_kernel = FidelityQuantumKernel(
        feature_map=feature_map,
        fidelity=None
    )
    return feature_map, quantum_kernel, sampler


def run_classical_models(X_train, X_test, y_train, y_test):
    models = {
        "Linear SVM": SVC(kernel="linear"),
        "RBF SVM": SVC(kernel="rbf", gamma="scale")
    }
    fitted = {}
    scores = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        fitted[name] = model
        scores[name] = accuracy_score(y_test, pred)
    return fitted, scores


def run_qsvc(X_train, X_test, y_train, y_test, quantum_kernel):
    model = QSVC(quantum_kernel=quantum_kernel)
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    return model, accuracy_score(y_test, pred), pred


def run_vqc(X_train, X_test, y_train, y_test):
    feature_map = ZZFeatureMap(feature_dimension=2, reps=2)
    ansatz = RealAmplitudes(num_qubits=2, reps=3)
    optimizer = COBYLA(maxiter=150)

    losses = []
    def callback(weights, objective_value):
        losses.append(float(objective_value))

    # VQC uses Qiskit's configured primitive defaults. Exact behavior depends
    # on installed Qiskit Machine Learning version.
    model = VQC(
        feature_map=feature_map,
        ansatz=ansatz,
        optimizer=optimizer,
        callback=callback
    )
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    return model, accuracy_score(y_test, pred), pred, losses


def plot_kernel_matrix(quantum_kernel, X_train, y_train):
    K = quantum_kernel.evaluate(x_vec=X_train)
    order = np.argsort(y_train)
    K_sorted = K[np.ix_(order, order)]
    plt.figure(figsize=(7, 6))
    plt.imshow(K_sorted, cmap="viridis", interpolation="nearest")
    plt.title("Quantum Kernel Gram Matrix (training set, class-sorted)")
    plt.xlabel("Training sample index")
    plt.ylabel("Training sample index")
    plt.colorbar(label="Kernel fidelity")
    plt.tight_layout()
    plt.savefig(f"{OUT}/quantum_kernel_matrix.png", dpi=180)
    plt.close()
    return K


def decision_boundary(ax, model, X_train, y_train, title):
    x_min, x_max = 0, np.pi
    y_min, y_max = 0, np.pi
    xx, yy = np.meshgrid(
        np.linspace(x_min, x_max, 35),
        np.linspace(y_min, y_max, 35)
    )
    grid = np.c_[xx.ravel(), yy.ravel()]
    Z = model.predict(grid).reshape(xx.shape)
    ax.contourf(xx, yy, Z, alpha=0.28, levels=np.arange(-0.5, 2, 1), cmap="coolwarm")
    ax.scatter(X_train[:, 0], X_train[:, 1], c=y_train, cmap="coolwarm",
               edgecolors="k", s=25)
    ax.set_title(title)
    ax.set_xlabel("Feature 1 (scaled to [0, π])")
    ax.set_ylabel("Feature 2 (scaled to [0, π])")


def run_primary_experiment():
    ensure_output_dir()
    X_train, X_test, y_train, y_test = make_primary_data()
    classical, scores = run_classical_models(X_train, X_test, y_train, y_test)

    feature_map, quantum_kernel, sampler = build_quantum_kernel()
    K_train = plot_kernel_matrix(quantum_kernel, X_train, y_train)
    qsvc, qsvc_score, qsvc_pred = run_qsvc(
        X_train, X_test, y_train, y_test, quantum_kernel
    )
    scores["Quantum Kernel SVM (QSVC)"] = qsvc_score

    vqc, vqc_score, vqc_pred, losses = run_vqc(
        X_train, X_test, y_train, y_test
    )
    scores["Variational Quantum Classifier (VQC)"] = vqc_score

    print("\nTEST ACCURACY (make_moons)")
    for name, score in scores.items():
        print(f"{name:35s}: {score:.3f}")

    print("\nQSVC classification report")
    print(classification_report(y_test, qsvc_pred, zero_division=0))
    print("VQC classification report")
    print(classification_report(y_test, vqc_pred, zero_division=0))

    # Save metric table.
    import csv
    with open(f"{OUT}/accuracy_comparison.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Model", "Test accuracy"])
        writer.writerows(scores.items())

    # Decision boundaries: classical models + QSVC + VQC.
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    decision_boundary(axes[0, 0], classical["Linear SVM"], X_train, y_train, "Linear SVM")
    decision_boundary(axes[0, 1], classical["RBF SVM"], X_train, y_train, "RBF SVM")
    decision_boundary(axes[1, 0], qsvc, X_train, y_train, "Quantum Kernel SVM")
    decision_boundary(axes[1, 1], vqc, X_train, y_train, "Variational Quantum Classifier")
    plt.tight_layout()
    plt.savefig(f"{OUT}/decision_boundaries.png", dpi=180)
    plt.close()

    if losses:
        plt.figure(figsize=(7, 4))
        plt.plot(losses)
        plt.title("VQC Training Loss")
        plt.xlabel("Optimizer iteration")
        plt.ylabel("Objective loss")
        plt.tight_layout()
        plt.savefig(f"{OUT}/vqc_training_loss.png", dpi=180)
        plt.close()

    print(f"\nOutputs saved in ./{OUT}/")
    return scores


def run_wine_extension():
    """Optional 4-qubit real-world extension described in the handbook."""
    data = load_wine()
    mask = np.isin(data.target, [0, 1])
    X, y = data.data[mask], data.target[mask]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=RANDOM_STATE
    )
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)
    pca = PCA(n_components=4, random_state=RANDOM_STATE)
    X_train = pca.fit_transform(X_train)
    X_test = pca.transform(X_test)
    angle_scaler = MinMaxScaler(feature_range=(0, np.pi))
    X_train = angle_scaler.fit_transform(X_train)
    X_test = angle_scaler.transform(X_test)

    fmap = ZZFeatureMap(feature_dimension=4, reps=2, entanglement="linear")
    kernel = FidelityQuantumKernel(feature_map=fmap)
    model = QSVC(quantum_kernel=kernel)
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    score = accuracy_score(y_test, pred)
    print(f"Wine (classes 0 vs 1), 4-qubit QSVC accuracy: {score:.3f}")
    return score


if __name__ == "__main__":
    run_primary_experiment()
    # Uncomment to run the optional real-world 4-qubit Wine extension:
    # run_wine_extension()
