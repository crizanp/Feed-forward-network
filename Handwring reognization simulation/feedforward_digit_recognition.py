"""
=============================================================
  FEEDFORWARD NEURAL NETWORK — HANDWRITTEN DIGIT RECOGNITION
  A detailed, step-by-step simulation with rich visualizations
=============================================================

What this program demonstrates:
  1. How a 28x28 pixel image is FLATTENED into a 784-input vector
  2. How HIDDEN LAYERS transform that input using weights & biases
  3. How RELU activation introduces non-linearity
  4. How the OUTPUT LAYER produces class probabilities via Softmax
  5. How BACKPROPAGATION adjusts weights to reduce errors
  6. Full TRAINING LOOP with live loss/accuracy plotting
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyArrowPatch, Rectangle
import matplotlib.colors as mcolors
import warnings
warnings.filterwarnings("ignore")

np.random.seed(42)

# ─────────────────────────────────────────────────────────
# SECTION 1 — SYNTHETIC DIGIT DATA GENERATOR
# (Mimics MNIST-style 28×28 images without needing the dataset)
# ─────────────────────────────────────────────────────────

def make_digit_image(label):
    """Generate a synthetic 28x28 image for digit 0-9."""
    img = np.zeros((28, 28))
    cx, cy = 14, 14

    patterns = {
        0: lambda: _draw_ellipse(img, cx, cy, 9, 11),
        1: lambda: _draw_vline(img, cx, 6, 22),
        2: lambda: [_draw_hline(img, 6, 8, 20), _draw_hline(img, 14, 8, 20),
                    _draw_hline(img, 22, 8, 20),
                    _draw_vline_partial(img, 20, 6, 14), _draw_vline_partial(img, 8, 14, 22)],
        3: lambda: [_draw_hline(img, 6, 8, 20), _draw_hline(img, 14, 12, 20),
                    _draw_hline(img, 22, 8, 20),
                    _draw_vline_partial(img, 20, 6, 22)],
        4: lambda: [_draw_vline_partial(img, 8, 6, 14), _draw_vline_partial(img, 20, 6, 22),
                    _draw_hline(img, 14, 8, 20)],
        5: lambda: [_draw_hline(img, 6, 8, 20), _draw_hline(img, 14, 8, 20),
                    _draw_hline(img, 22, 8, 20),
                    _draw_vline_partial(img, 8, 6, 14), _draw_vline_partial(img, 20, 14, 22)],
        6: lambda: [_draw_ellipse_half(img, cx, 17, 9, 7),
                    _draw_vline_partial(img, 8, 6, 17)],
        7: lambda: [_draw_hline(img, 6, 8, 20), _draw_vline_partial(img, 20, 6, 22)],
        8: lambda: [_draw_ellipse_small(img, cx, 10, 8, 5),
                    _draw_ellipse_small(img, cx, 18, 8, 5)],
        9: lambda: [_draw_ellipse_small(img, cx, 11, 8, 5),
                    _draw_vline_partial(img, 20, 11, 22)],
    }
    patterns[label]()
    # Add noise to look more natural
    img += np.random.normal(0, 0.05, img.shape)
    return np.clip(img, 0, 1)

def _draw_ellipse(img, cx, cy, rx, ry, thickness=2):
    for angle in np.linspace(0, 2*np.pi, 200):
        x = int(cx + rx * np.cos(angle))
        y = int(cy + ry * np.sin(angle))
        for dx in range(-thickness//2, thickness//2+1):
            for dy in range(-thickness//2, thickness//2+1):
                if 0 <= x+dx < 28 and 0 <= y+dy < 28:
                    img[y+dy, x+dx] = 1.0

def _draw_ellipse_small(img, cx, cy, rx, ry, thickness=2):
    _draw_ellipse(img, cx, cy, rx, ry, thickness)

def _draw_ellipse_half(img, cx, cy, rx, ry, thickness=2):
    for angle in np.linspace(0, np.pi, 100):
        x = int(cx + rx * np.cos(angle))
        y = int(cy + ry * np.sin(angle))
        for dx in range(-1, 2):
            for dy in range(-1, 2):
                if 0 <= x+dx < 28 and 0 <= y+dy < 28:
                    img[y+dy, x+dx] = 1.0

def _draw_vline(img, x, y1, y2, thickness=2):
    for y in range(y1, y2+1):
        for dx in range(-thickness//2, thickness//2+1):
            if 0 <= x+dx < 28 and 0 <= y < 28:
                img[y, x+dx] = 1.0

def _draw_vline_partial(img, x, y1, y2, thickness=2):
    _draw_vline(img, x, y1, y2, thickness)

def _draw_hline(img, y, x1, x2, thickness=2):
    for x in range(x1, x2+1):
        for dy in range(-thickness//2, thickness//2+1):
            if 0 <= x < 28 and 0 <= y+dy < 28:
                img[y+dy, x] = 1.0

def generate_dataset(n_samples=1000):
    """Generate n_samples images with labels 0-9."""
    X, y = [], []
    for i in range(n_samples):
        label = i % 10
        img = make_digit_image(label)
        X.append(img.flatten())   # 28×28 → 784
        y.append(label)
    return np.array(X), np.array(y)

def one_hot(y, num_classes=10):
    out = np.zeros((len(y), num_classes))
    out[np.arange(len(y)), y] = 1
    return out


# ─────────────────────────────────────────────────────────
# SECTION 2 — ACTIVATION FUNCTIONS
# ─────────────────────────────────────────────────────────

def relu(z):
    """ReLU: max(0, z) — zeroes out negative signals."""
    return np.maximum(0, z)

def relu_derivative(z):
    """Gradient of ReLU: 1 where z>0, else 0."""
    return (z > 0).astype(float)

def softmax(z):
    """Softmax: converts raw scores into probabilities that sum to 1."""
    exp_z = np.exp(z - np.max(z, axis=1, keepdims=True))  # numerically stable
    return exp_z / np.sum(exp_z, axis=1, keepdims=True)

def cross_entropy_loss(y_pred, y_true):
    """Cross-entropy: measures how far predictions are from truth."""
    m = y_true.shape[0]
    log_likelihood = -np.log(y_pred[range(m), np.argmax(y_true, axis=1)] + 1e-9)
    return np.mean(log_likelihood)


# ─────────────────────────────────────────────────────────
# SECTION 3 — THE NEURAL NETWORK CLASS
# ─────────────────────────────────────────────────────────

class FeedForwardNetwork:
    """
    Architecture:
        Input  (784)  →  [flatten 28×28 image]
        Hidden1 (128) →  Dense + ReLU
        Hidden2 (64)  →  Dense + ReLU
        Output  (10)  →  Dense + Softmax  [one node per digit 0-9]
    """

    def __init__(self):
        # He initialisation: good for ReLU (prevents vanishing/exploding gradients)
        self.W1 = np.random.randn(784, 128) * np.sqrt(2.0 / 784)
        self.b1 = np.zeros((1, 128))

        self.W2 = np.random.randn(128, 64) * np.sqrt(2.0 / 128)
        self.b2 = np.zeros((1, 64))

        self.W3 = np.random.randn(64, 10) * np.sqrt(2.0 / 64)
        self.b3 = np.zeros((1, 10))

        # Cache for backprop
        self.cache = {}

    # ── FORWARD PASS ──────────────────────────────────────
    def forward(self, X, verbose=False):
        """
        Pass input X through the network layer by layer.
        Each layer: Z = X·W + b  →  A = activation(Z)
        """
        # ── Layer 0: Input (just store it)
        A0 = X
        self.cache['A0'] = A0

        # ── Layer 1: Hidden Layer 1 (784 → 128, ReLU)
        Z1 = A0 @ self.W1 + self.b1    # Linear transform
        A1 = relu(Z1)                  # Non-linear activation
        self.cache['Z1'], self.cache['A1'] = Z1, A1

        # ── Layer 2: Hidden Layer 2 (128 → 64, ReLU)
        Z2 = A1 @ self.W2 + self.b2
        A2 = relu(Z2)
        self.cache['Z2'], self.cache['A2'] = Z2, A2

        # ── Layer 3: Output Layer (64 → 10, Softmax)
        Z3 = A2 @ self.W3 + self.b3
        A3 = softmax(Z3)               # Probabilities for each digit
        self.cache['Z3'], self.cache['A3'] = Z3, A3

        if verbose:
            print(f"\n{'='*55}")
            print("  FORWARD PASS — Layer-by-Layer Signal Flow")
            print(f"{'='*55}")
            print(f"  Input    shape : {A0.shape}   (batch × 784 pixels)")
            print(f"  Hidden-1 pre  : {Z1.shape}  | mean={Z1.mean():.3f}, std={Z1.std():.3f}")
            print(f"  Hidden-1 post : {A1.shape}  | {(A1>0).mean()*100:.1f}% neurons active (ReLU)")
            print(f"  Hidden-2 pre  : {Z2.shape}   | mean={Z2.mean():.3f}, std={Z2.std():.3f}")
            print(f"  Hidden-2 post : {A2.shape}   | {(A2>0).mean()*100:.1f}% neurons active (ReLU)")
            print(f"  Output   pre  : {Z3.shape}    | raw logits → Softmax")
            print(f"  Output   post : {A3.shape}    | probabilities (sum={A3.sum(axis=1).mean():.3f})")
            print(f"  Predicted     : digit {np.argmax(A3[0])}"
                  f" (confidence {A3[0].max()*100:.1f}%)")
            print(f"{'='*55}\n")

        return A3

    # ── BACKWARD PASS (Backpropagation) ────────────────────
    def backward(self, y_true, learning_rate=0.01):
        """
        Compute gradients via chain rule and update weights.
        Error flows BACKWARD from output → hidden2 → hidden1.
        """
        m = y_true.shape[0]
        A0, A1, A2, A3 = (self.cache[k] for k in ('A0','A1','A2','A3'))
        Z1, Z2 = self.cache['Z1'], self.cache['Z2']

        # ── Output layer gradient (Softmax + Cross-Entropy combined)
        dZ3 = (A3 - y_true) / m              # ∂L/∂Z3
        dW3 = A2.T @ dZ3
        db3 = np.sum(dZ3, axis=0, keepdims=True)

        # ── Hidden layer 2 gradient
        dA2 = dZ3 @ self.W3.T
        dZ2 = dA2 * relu_derivative(Z2)      # Chain rule through ReLU
        dW2 = A1.T @ dZ2
        db2 = np.sum(dZ2, axis=0, keepdims=True)

        # ── Hidden layer 1 gradient
        dA1 = dZ2 @ self.W2.T
        dZ1 = dA1 * relu_derivative(Z1)
        dW1 = A0.T @ dZ1
        db1 = np.sum(dZ1, axis=0, keepdims=True)

        # ── Gradient Descent update: W = W - lr * dW
        self.W3 -= learning_rate * dW3;  self.b3 -= learning_rate * db3
        self.W2 -= learning_rate * dW2;  self.b2 -= learning_rate * db2
        self.W1 -= learning_rate * dW1;  self.b1 -= learning_rate * db1

        return {'dW1': dW1, 'dW2': dW2, 'dW3': dW3}

    def predict(self, X):
        return np.argmax(self.forward(X), axis=1)

    def accuracy(self, X, y):
        return np.mean(self.predict(X) == y)


# ─────────────────────────────────────────────────────────
# SECTION 4 — VISUALIZATION HELPERS
# ─────────────────────────────────────────────────────────

COLORS = {
    'input':   '#4A90D9',
    'hidden1': '#E67E22',
    'hidden2': '#27AE60',
    'output':  '#8E44AD',
    'arrow':   '#95A5A6',
    'active':  '#F39C12',
    'bg':      '#1A1A2E',
    'panel':   '#16213E',
    'text':    '#ECF0F1',
}

def plot_architecture():
    """Draw the network architecture as a diagram."""
    fig, ax = plt.subplots(figsize=(14, 7), facecolor=COLORS['bg'])
    ax.set_facecolor(COLORS['bg'])
    ax.set_xlim(0, 14); ax.set_ylim(0, 7)
    ax.axis('off')

    fig.suptitle("Feedforward Neural Network Architecture\nHandwritten Digit Recognition",
                 color=COLORS['text'], fontsize=14, fontweight='bold', y=0.97)

    layers = [
        (1.5,  'INPUT\n784 neurons\n(28×28 pixels)', COLORS['input'],    8),
        (5,    'HIDDEN 1\n128 neurons\n(ReLU)',       COLORS['hidden1'],  6),
        (8.5,  'HIDDEN 2\n64 neurons\n(ReLU)',        COLORS['hidden2'],  5),
        (12,   'OUTPUT\n10 neurons\n(Softmax)',        COLORS['output'],   4),
    ]

    # Draw neurons (subsampled for visual clarity)
    node_positions = {}
    for (lx, label, color, n_show) in layers:
        ys = np.linspace(1.5, 5.5, n_show)
        node_positions[lx] = ys
        for y in ys:
            circle = plt.Circle((lx, y), 0.25, color=color, zorder=3, alpha=0.9)
            ax.add_patch(circle)
        # Ellipsis if many neurons
        ax.text(lx, 1.0, '· · ·', ha='center', color=color, fontsize=14, zorder=4)
        ax.text(lx, 6.5, label, ha='center', va='center', color=color,
                fontsize=9, fontweight='bold',
                bbox=dict(boxstyle='round,pad=0.4', facecolor=COLORS['panel'],
                          edgecolor=color, alpha=0.9))

    # Draw connections (sparse sample)
    layer_xs = [l[0] for l in layers]
    for i in range(len(layer_xs)-1):
        x1, x2 = layer_xs[i], layer_xs[i+1]
        ys1 = node_positions[x1][::2]
        ys2 = node_positions[x2][::2]
        for y1 in ys1:
            for y2 in ys2:
                ax.plot([x1+0.25, x2-0.25], [y1, y2],
                        color=COLORS['arrow'], alpha=0.12, lw=0.6, zorder=1)

    # Layer size annotations
    sizes = ['784', '128', '64', '10']
    for (lx, _, color, _), sz in zip(layers, sizes):
        ax.text(lx, 0.4, f'{sz} nodes', ha='center', color=color,
                fontsize=8, alpha=0.8)

    # Flow arrows between layers
    for i in range(len(layer_xs)-1):
        mx = (layer_xs[i] + layer_xs[i+1]) / 2
        ax.annotate('', xy=(layer_xs[i+1]-0.3, 3.5),
                    xytext=(layer_xs[i]+0.3, 3.5),
                    arrowprops=dict(arrowstyle='->', color='white',
                                   lw=1.5, connectionstyle='arc3,rad=0'))

    # Step labels
    steps = ['Flatten\n28×28→784', 'Z=XW+b\nReLU', 'Z=XW+b\nReLU', 'Z=XW+b\nSoftmax']
    step_xs = [2.8, 6.3, 9.8]
    step_labels = ['Z=XW+b\nReLU', 'Z=XW+b\nReLU', 'Z=XW+b\nSoftmax']
    for x, lbl in zip(step_xs, step_labels):
        ax.text(x, 6.3, lbl, ha='center', color='#BDC3C7', fontsize=7.5,
                bbox=dict(boxstyle='round', facecolor='#0F3460', edgecolor='#555', alpha=0.8))

    plt.tight_layout()
    plt.savefig('01_architecture.png', dpi=130, bbox_inches='tight',
                facecolor=COLORS['bg'])
    print("  ✔ Saved: 01_architecture.png")
    plt.show()


def plot_forward_pass_detail(net, sample_X, sample_y):
    """
    Show a SINGLE sample going through every layer:
    image → flatten → hidden activations → output probabilities.
    """
    net.forward(sample_X, verbose=True)
    cache = net.cache

    fig = plt.figure(figsize=(16, 9), facecolor=COLORS['bg'])
    fig.suptitle(f"Forward Pass Detail  |  True Label: {sample_y}",
                 color=COLORS['text'], fontsize=13, fontweight='bold')

    gs = gridspec.GridSpec(2, 5, figure=fig, wspace=0.45, hspace=0.5)

    # ── Panel 1: Raw image (28×28)
    ax1 = fig.add_subplot(gs[:, 0])
    ax1.imshow(sample_X.reshape(28, 28), cmap='Blues', interpolation='nearest')
    ax1.set_title(f'Input Image\n(28×28 = 784 px)', color=COLORS['text'], fontsize=9)
    ax1.tick_params(colors=COLORS['text'], labelsize=7)
    ax1.spines[:].set_color('#444')
    _add_colorbar(fig, ax1, cmap='Blues')

    # ── Panel 2: Flattened vector (heatmap of 784 values)
    ax2 = fig.add_subplot(gs[0, 1])
    flat = sample_X.reshape(1, -1)
    ax2.imshow(flat, aspect='auto', cmap='Blues')
    ax2.set_title('Flattened Input\n(1×784 vector)', color=COLORS['text'], fontsize=9)
    ax2.set_yticks([])
    ax2.tick_params(colors=COLORS['text'], labelsize=7)
    ax2.spines[:].set_color('#444')

    # Pixel stats
    ax2b = fig.add_subplot(gs[1, 1])
    ax2b.hist(flat.flatten(), bins=30, color=COLORS['input'], alpha=0.85, edgecolor='none')
    ax2b.set_title('Pixel value\ndistribution', color=COLORS['text'], fontsize=8)
    ax2b.tick_params(colors=COLORS['text'], labelsize=7)
    ax2b.set_facecolor(COLORS['panel'])
    ax2b.spines[:].set_color('#444')

    # ── Panel 3: Hidden Layer 1 activations
    ax3 = fig.add_subplot(gs[0, 2])
    h1 = cache['A1'].flatten()
    ax3.bar(range(len(h1)), h1, color=COLORS['hidden1'], alpha=0.8, width=1.0)
    ax3.set_title(f'Hidden Layer 1\n(128 neurons, ReLU)\n'
                  f'{(h1>0).sum()} active  ({(h1>0).mean()*100:.0f}%)',
                  color=COLORS['text'], fontsize=8)
    ax3.set_facecolor(COLORS['panel']); ax3.tick_params(colors=COLORS['text'], labelsize=7)
    ax3.spines[:].set_color('#444')

    ax3b = fig.add_subplot(gs[1, 2])
    ax3b.hist(h1[h1 > 0], bins=20, color=COLORS['hidden1'], alpha=0.85, edgecolor='none')
    ax3b.set_title('Active neuron\nvalues', color=COLORS['text'], fontsize=8)
    ax3b.set_facecolor(COLORS['panel']); ax3b.tick_params(colors=COLORS['text'], labelsize=7)
    ax3b.spines[:].set_color('#444')

    # ── Panel 4: Hidden Layer 2 activations
    ax4 = fig.add_subplot(gs[0, 3])
    h2 = cache['A2'].flatten()
    ax4.bar(range(len(h2)), h2, color=COLORS['hidden2'], alpha=0.8, width=1.0)
    ax4.set_title(f'Hidden Layer 2\n(64 neurons, ReLU)\n'
                  f'{(h2>0).sum()} active  ({(h2>0).mean()*100:.0f}%)',
                  color=COLORS['text'], fontsize=8)
    ax4.set_facecolor(COLORS['panel']); ax4.tick_params(colors=COLORS['text'], labelsize=7)
    ax4.spines[:].set_color('#444')

    ax4b = fig.add_subplot(gs[1, 3])
    ax4b.hist(h2[h2 > 0], bins=15, color=COLORS['hidden2'], alpha=0.85, edgecolor='none')
    ax4b.set_title('Active neuron\nvalues', color=COLORS['text'], fontsize=8)
    ax4b.set_facecolor(COLORS['panel']); ax4b.tick_params(colors=COLORS['text'], labelsize=7)
    ax4b.spines[:].set_color('#444')

    # ── Panel 5: Output probabilities
    ax5 = fig.add_subplot(gs[:, 4])
    probs = cache['A3'].flatten()
    colors_bar = [COLORS['active'] if i == np.argmax(probs)
                  else COLORS['output'] for i in range(10)]
    bars = ax5.barh(range(10), probs, color=colors_bar, alpha=0.9)
    ax5.set_yticks(range(10))
    ax5.set_yticklabels([f'Digit {i}' for i in range(10)],
                         color=COLORS['text'], fontsize=8)
    ax5.set_xlabel('Probability', color=COLORS['text'], fontsize=8)
    ax5.set_title(f'Output Probabilities\n(Softmax)\n→ Predicted: {np.argmax(probs)}',
                  color=COLORS['text'], fontsize=9)
    ax5.set_facecolor(COLORS['panel']); ax5.tick_params(colors=COLORS['text'], labelsize=8)
    ax5.spines[:].set_color('#444')
    for i, (bar, p) in enumerate(zip(bars, probs)):
        ax5.text(min(p + 0.01, 0.95), i, f'{p:.3f}',
                 va='center', color=COLORS['text'], fontsize=7)

    plt.savefig('02_forward_pass.png', dpi=130, bbox_inches='tight',
                facecolor=COLORS['bg'])
    print("  ✔ Saved: 02_forward_pass.png")
    plt.show()


def _add_colorbar(fig, ax, cmap):
    from mpl_toolkits.axes_grid1 import make_axes_locatable
    divider = make_axes_locatable(ax)
    cax = divider.append_axes("right", size="5%", pad=0.05)
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(vmin=0, vmax=1))
    fig.colorbar(sm, cax=cax)
    cax.tick_params(colors=COLORS['text'], labelsize=6)


def plot_activation_functions():
    """Illustrate ReLU and Softmax with clear math explanations."""
    fig, axes = plt.subplots(1, 3, figsize=(14, 5), facecolor=COLORS['bg'])
    fig.suptitle("Activation Functions Used in the Network",
                 color=COLORS['text'], fontsize=13, fontweight='bold')

    z = np.linspace(-4, 4, 300)

    # ReLU
    ax = axes[0]
    ax.set_facecolor(COLORS['panel'])
    ax.plot(z, np.maximum(0, z), color=COLORS['hidden1'], lw=2.5, label='ReLU(z)')
    ax.plot(z, z, color='#555', lw=1, linestyle='--', label='z (identity)', alpha=0.6)
    ax.axhline(0, color='#444', lw=0.8); ax.axvline(0, color='#444', lw=0.8)
    ax.fill_between(z, 0, np.maximum(0, z), alpha=0.15, color=COLORS['hidden1'])
    ax.set_title('ReLU  (Hidden Layers)', color=COLORS['text'], fontweight='bold')
    ax.set_xlabel('z = W·x + b', color=COLORS['text'], fontsize=9)
    ax.set_ylabel('activation', color=COLORS['text'], fontsize=9)
    ax.text(-3.5, 3, 'f(z) = max(0, z)\n\nKills negatives,\npasses positives.\nCreates sparsity.',
            color=COLORS['text'], fontsize=8.5,
            bbox=dict(boxstyle='round', facecolor='#0F3460', edgecolor=COLORS['hidden1'], alpha=0.9))
    ax.legend(fontsize=8, labelcolor=COLORS['text'], facecolor=COLORS['panel'])
    ax.tick_params(colors=COLORS['text']); ax.spines[:].set_color('#444')

    # Sigmoid (shown for comparison)
    ax = axes[1]
    ax.set_facecolor(COLORS['panel'])
    sigmoid = 1 / (1 + np.exp(-z))
    ax.plot(z, sigmoid, color='#3498DB', lw=2.5, label='σ(z)')
    ax.axhline(0.5, color='#666', lw=0.8, linestyle=':')
    ax.fill_between(z, 0, sigmoid, alpha=0.15, color='#3498DB')
    ax.set_title('Sigmoid (comparison only)', color=COLORS['text'], fontweight='bold')
    ax.set_xlabel('z', color=COLORS['text'], fontsize=9)
    ax.text(-3.5, 0.75,
            'σ(z) = 1/(1+e⁻ᶻ)\n\nSquashes to [0,1].\nNOT used here\n(can cause vanishing\ngradient).',
            color=COLORS['text'], fontsize=8.5,
            bbox=dict(boxstyle='round', facecolor='#0F3460', edgecolor='#3498DB', alpha=0.9))
    ax.legend(fontsize=8, labelcolor=COLORS['text'], facecolor=COLORS['panel'])
    ax.tick_params(colors=COLORS['text']); ax.spines[:].set_color('#444')

    # Softmax
    ax = axes[2]
    ax.set_facecolor(COLORS['panel'])
    raw = np.array([1.2, 0.5, -0.3, 2.1, -1.0, 0.8, 0.1, -0.5, 1.5, 0.3])
    sm = np.exp(raw) / np.exp(raw).sum()
    colors_sm = [COLORS['active'] if i == np.argmax(sm) else COLORS['output'] for i in range(10)]
    ax.bar(range(10), sm, color=colors_sm, alpha=0.9)
    ax.bar(range(10), raw/raw.max(), color='#444', alpha=0.5, label='raw logits (scaled)')
    for i, (r, s) in enumerate(zip(raw, sm)):
        ax.text(i, s + 0.01, f'{s:.2f}', ha='center', color=COLORS['text'], fontsize=7)
    ax.set_xticks(range(10)); ax.set_xticklabels([str(i) for i in range(10)])
    ax.set_title('Softmax  (Output Layer)', color=COLORS['text'], fontweight='bold')
    ax.set_xlabel('Digit class', color=COLORS['text'], fontsize=9)
    ax.set_ylabel('Probability', color=COLORS['text'], fontsize=9)
    ax.text(5, 0.35, 'Softmax: eᶻⁱ / Σeᶻʲ\n\nAll probs sum to 1.\nWinner = predicted\ndigit.',
            color=COLORS['text'], fontsize=8.5,
            bbox=dict(boxstyle='round', facecolor='#0F3460', edgecolor=COLORS['output'], alpha=0.9))
    ax.tick_params(colors=COLORS['text']); ax.spines[:].set_color('#444')
    ax.legend(fontsize=7, labelcolor=COLORS['text'], facecolor=COLORS['panel'])

    plt.tight_layout()
    plt.savefig('03_activations.png', dpi=130, bbox_inches='tight',
                facecolor=COLORS['bg'])
    print("  ✔ Saved: 03_activations.png")
    plt.show()


def plot_backprop_concept(grads):
    """Visualise weight gradients in each layer after one backprop step."""
    fig, axes = plt.subplots(1, 3, figsize=(14, 5), facecolor=COLORS['bg'])
    fig.suptitle("Backpropagation — Weight Gradients per Layer\n"
                 "(How much each weight needs to change to reduce the error)",
                 color=COLORS['text'], fontsize=12, fontweight='bold')

    layer_info = [
        ('dW1', COLORS['input'],   'Layer 1 Gradients\n(shape 784×128)',  '∂L/∂W1'),
        ('dW2', COLORS['hidden1'], 'Layer 2 Gradients\n(shape 128×64)',   '∂L/∂W2'),
        ('dW3', COLORS['hidden2'], 'Layer 3 Gradients\n(shape 64×10)',    '∂L/∂W3'),
    ]

    for ax, (key, color, title, math_label) in zip(axes, layer_info):
        ax.set_facecolor(COLORS['panel'])
        g = grads[key].flatten()
        ax.hist(g, bins=50, color=color, alpha=0.85, edgecolor='none')
        ax.axvline(0, color='white', lw=1.2, linestyle='--', alpha=0.7)
        ax.axvline(g.mean(), color=COLORS['active'], lw=1.5,
                   label=f'mean={g.mean():.4f}')
        ax.set_title(title, color=COLORS['text'], fontweight='bold', fontsize=9)
        ax.set_xlabel('Gradient value', color=COLORS['text'], fontsize=8)
        ax.set_ylabel('Count', color=COLORS['text'], fontsize=8)
        ax.tick_params(colors=COLORS['text'], labelsize=7)
        ax.spines[:].set_color('#444')
        stats = (f'{math_label}\n\n'
                 f'mean : {g.mean():.5f}\n'
                 f'std  : {g.std():.5f}\n'
                 f'min  : {g.min():.5f}\n'
                 f'max  : {g.max():.5f}\n\n'
                 f'W ← W − lr·{math_label}')
        ax.text(0.97, 0.97, stats, transform=ax.transAxes,
                va='top', ha='right', color=COLORS['text'], fontsize=7.5,
                bbox=dict(boxstyle='round', facecolor='#0F3460', edgecolor=color, alpha=0.9))
        ax.legend(fontsize=8, labelcolor=COLORS['text'], facecolor=COLORS['panel'])

    plt.tight_layout()
    plt.savefig('04_backprop_gradients.png', dpi=130, bbox_inches='tight',
                facecolor=COLORS['bg'])
    print("  ✔ Saved: 04_backprop_gradients.png")
    plt.show()


def plot_training(loss_history, acc_history):
    """Plot training loss and accuracy curves."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5), facecolor=COLORS['bg'])
    fig.suptitle("Training Progress", color=COLORS['text'], fontsize=13, fontweight='bold')

    epochs = range(1, len(loss_history)+1)

    ax1.set_facecolor(COLORS['panel'])
    ax1.plot(epochs, loss_history, color='#E74C3C', lw=2, label='Training Loss')
    ax1.fill_between(epochs, loss_history, alpha=0.2, color='#E74C3C')
    ax1.set_title('Cross-Entropy Loss', color=COLORS['text'], fontweight='bold')
    ax1.set_xlabel('Epoch', color=COLORS['text'], fontsize=9)
    ax1.set_ylabel('Loss', color=COLORS['text'], fontsize=9)
    ax1.tick_params(colors=COLORS['text']); ax1.spines[:].set_color('#444')
    ax1.legend(fontsize=9, labelcolor=COLORS['text'], facecolor=COLORS['panel'])
    ax1.text(0.97, 0.97, f'Final loss: {loss_history[-1]:.4f}',
             transform=ax1.transAxes, va='top', ha='right',
             color='#E74C3C', fontsize=10,
             bbox=dict(boxstyle='round', facecolor=COLORS['panel'], edgecolor='#E74C3C'))

    ax2.set_facecolor(COLORS['panel'])
    ax2.plot(epochs, [a*100 for a in acc_history], color='#2ECC71', lw=2, label='Training Accuracy')
    ax2.fill_between(epochs, [a*100 for a in acc_history], alpha=0.2, color='#2ECC71')
    ax2.set_title('Classification Accuracy', color=COLORS['text'], fontweight='bold')
    ax2.set_xlabel('Epoch', color=COLORS['text'], fontsize=9)
    ax2.set_ylabel('Accuracy (%)', color=COLORS['text'], fontsize=9)
    ax2.tick_params(colors=COLORS['text']); ax2.spines[:].set_color('#444')
    ax2.legend(fontsize=9, labelcolor=COLORS['text'], facecolor=COLORS['panel'])
    ax2.text(0.97, 0.05, f'Final acc: {acc_history[-1]*100:.1f}%',
             transform=ax2.transAxes, va='bottom', ha='right',
             color='#2ECC71', fontsize=10,
             bbox=dict(boxstyle='round', facecolor=COLORS['panel'], edgecolor='#2ECC71'))

    plt.tight_layout()
    plt.savefig('05_training_curves.png', dpi=130, bbox_inches='tight',
                facecolor=COLORS['bg'])
    print("  ✔ Saved: 05_training_curves.png")
    plt.show()


def plot_predictions(net, X_test, y_test, n=20):
    """Show a grid of test predictions with ✔/✘ labels."""
    fig, axes = plt.subplots(4, 5, figsize=(12, 10), facecolor=COLORS['bg'])
    fig.suptitle("Network Predictions on Test Samples\n(Green border = correct, Red = wrong)",
                 color=COLORS['text'], fontsize=12, fontweight='bold')

    preds = net.predict(X_test[:n])

    for i, ax in enumerate(axes.flat):
        img = X_test[i].reshape(28, 28)
        ax.imshow(img, cmap='Blues', interpolation='nearest')
        correct = preds[i] == y_test[i]
        color = '#2ECC71' if correct else '#E74C3C'
        symbol = '✔' if correct else '✘'
        ax.set_title(f'{symbol} pred={preds[i]}  true={y_test[i]}',
                     color=color, fontsize=8, fontweight='bold')
        for spine in ax.spines.values():
            spine.set_edgecolor(color); spine.set_linewidth(2.5)
        ax.tick_params(left=False, bottom=False, labelleft=False, labelbottom=False)

    plt.tight_layout()
    plt.savefig('06_predictions.png', dpi=130, bbox_inches='tight',
                facecolor=COLORS['bg'])
    print("  ✔ Saved: 06_predictions.png")
    plt.show()


def plot_weight_heatmaps(net):
    """Visualise weight matrices as heatmaps to see what the network learned."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), facecolor=COLORS['bg'])
    fig.suptitle("Learned Weight Matrices  (what the network has encoded)",
                 color=COLORS['text'], fontsize=12, fontweight='bold')

    weights = [
        (net.W1[:50, :50], 'W1  (first 50×50 of 784×128)\nInput → Hidden-1', COLORS['input']),
        (net.W2,           'W2  (128×64)\nHidden-1 → Hidden-2',               COLORS['hidden1']),
        (net.W3,           'W3  (64×10)\nHidden-2 → Output',                  COLORS['hidden2']),
    ]

    for ax, (W, title, color) in zip(axes, weights):
        ax.set_facecolor(COLORS['panel'])
        im = ax.imshow(W, cmap='RdBu_r', aspect='auto',
                       norm=mcolors.TwoSlopeNorm(vcenter=0,
                                                  vmin=W.min(), vmax=W.max()))
        ax.set_title(title, color=COLORS['text'], fontsize=9, fontweight='bold')
        ax.tick_params(colors=COLORS['text'], labelsize=7)
        ax.spines[:].set_color('#444')
        plt.colorbar(im, ax=ax).ax.tick_params(colors=COLORS['text'], labelsize=7)
        ax.set_xlabel('Output neurons →', color=COLORS['text'], fontsize=8)
        ax.set_ylabel('Input neurons ↓', color=COLORS['text'], fontsize=8)

    plt.tight_layout()
    plt.savefig('07_weight_heatmaps.png', dpi=130, bbox_inches='tight',
                facecolor=COLORS['bg'])
    print("  ✔ Saved: 07_weight_heatmaps.png")
    plt.show()


# ─────────────────────────────────────────────────────────
# SECTION 5 — TRAINING LOOP
# ─────────────────────────────────────────────────────────

def train(net, X, y_raw, epochs=60, learning_rate=0.01, batch_size=64, verbose=True):
    """
    Mini-batch stochastic gradient descent.
    Each epoch: shuffle data → split into batches → forward+backward per batch.
    """
    y = one_hot(y_raw)
    loss_history, acc_history = [], []
    m = X.shape[0]

    print(f"\n{'='*55}")
    print("  TRAINING  —  Mini-batch SGD")
    print(f"  Samples: {m}  |  Epochs: {epochs}  |  Batch: {batch_size}")
    print(f"  Learning rate: {learning_rate}")
    print(f"{'='*55}")

    for epoch in range(1, epochs+1):
        # Shuffle
        idx = np.random.permutation(m)
        X_shuf, y_shuf = X[idx], y[idx]

        epoch_loss = 0
        for start in range(0, m, batch_size):
            Xb = X_shuf[start:start+batch_size]
            yb = y_shuf[start:start+batch_size]
            preds = net.forward(Xb)
            epoch_loss += cross_entropy_loss(preds, yb) * len(Xb)
            net.backward(yb, learning_rate)

        epoch_loss /= m
        acc = net.accuracy(X, y_raw)
        loss_history.append(epoch_loss)
        acc_history.append(acc)

        if verbose and (epoch % 10 == 0 or epoch == 1):
            bar = '█' * int(acc * 20) + '░' * (20 - int(acc * 20))
            print(f"  Epoch {epoch:3d}/{epochs}  |  Loss: {epoch_loss:.4f}"
                  f"  |  Acc: [{bar}] {acc*100:.1f}%")

    print(f"\n  ✔ Training complete.  Final accuracy: {acc_history[-1]*100:.1f}%\n")
    return loss_history, acc_history


# ─────────────────────────────────────────────────────────
# SECTION 6 — MAIN ENTRY POINT
# ─────────────────────────────────────────────────────────

if __name__ == '__main__':
    print("\n" + "="*55)
    print("  FEEDFORWARD NEURAL NETWORK SIMULATION")
    print("  Handwritten Digit Recognition  (0–9)")
    print("="*55)

    # ── Step 1: Generate data
    print("\n[1/7] Generating synthetic digit dataset ...")
    X, y = generate_dataset(n_samples=1000)
    X_train, y_train = X[:800], y[:800]
    X_test,  y_test  = X[800:], y[800:]
    print(f"      Train: {X_train.shape}  |  Test: {X_test.shape}")

    # ── Step 2: Architecture diagram
    print("\n[2/7] Plotting architecture diagram ...")
    plot_architecture()

    # ── Step 3: Activation functions
    print("\n[3/7] Plotting activation functions ...")
    plot_activation_functions()

    # ── Step 4: Build network + show one forward pass BEFORE training
    print("\n[4/7] Building network and running one forward pass ...")
    net = FeedForwardNetwork()
    sample_X = X_test[3:4]
    sample_y = y_test[3]
    plot_forward_pass_detail(net, sample_X, sample_y)

    # ── Step 5: Show backprop gradients from first step
    print("\n[5/7] Computing and plotting backpropagation gradients ...")
    net_tmp = FeedForwardNetwork()
    net_tmp.forward(X_train[:64])
    grads = net_tmp.backward(one_hot(y_train[:64]), learning_rate=0)
    plot_backprop_concept(grads)

    # ── Step 6: Train
    print("\n[6/7] Training the network ...")
    net = FeedForwardNetwork()
    loss_hist, acc_hist = train(net, X_train, y_train,
                                epochs=80, learning_rate=0.015, batch_size=64)
    plot_training(loss_hist, acc_hist)

    # ── Step 7: Evaluate + visualise
    print("\n[7/7] Evaluating on test set ...")
    test_acc = net.accuracy(X_test, y_test)
    print(f"      Test accuracy: {test_acc*100:.1f}%")

    plot_predictions(net, X_test, y_test, n=20)
    plot_weight_heatmaps(net)

    print("\n" + "="*55)
    print("  SIMULATION COMPLETE")
    print("  Saved files:")
    for i, name in enumerate([
        '01_architecture.png',
        '02_forward_pass.png',
        '03_activations.png',
        '04_backprop_gradients.png',
        '05_training_curves.png',
        '06_predictions.png',
        '07_weight_heatmaps.png',
    ], 1):
        print(f"    {i}. {name}")
    print("="*55 + "\n")
