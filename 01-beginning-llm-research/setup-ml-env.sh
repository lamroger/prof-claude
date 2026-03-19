#!/bin/bash
# =============================================================
# Mac ML Environment Setup with uv
# Installs: Python 3.11, PyTorch (MPS), MLX, Jupyter
# =============================================================

set -e  # Exit on any error

# ── 1. Install uv if not already present ─────────────────────
if ! command -v uv &>/dev/null; then
  echo "📦 Installing uv..."
  curl -LsSf https://astral.sh/uv/install.sh | sh
  # Reload PATH so the new uv binary is found immediately
  export PATH="$HOME/.local/bin:$PATH"
else
  echo "✅ uv already installed: $(uv --version)"
fi

# ── 2. Create a new project / virtual environment ────────────
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
echo "📁 Creating project at $PROJECT_DIR"
cd "$PROJECT_DIR"

# Pin Python 3.11 for the project
uv init --python 3.11 --no-workspace 2>/dev/null || true
uv python pin 3.11

# ── 3. Install dependencies ───────────────────────────────────
echo "⚙️  Installing PyTorch (MPS), MLX, and Jupyter..."

# PyTorch — the standard pip index works for Mac/MPS;
# no separate --index-url needed (unlike CUDA builds).
uv add torch torchvision torchaudio

# MLX — Apple's ML framework, Apple Silicon only
uv add mlx

# Jupyter stack
uv add jupyterlab notebook ipykernel

# Optional but handy: numpy, matplotlib
uv add numpy matplotlib

# ── 4. Register the venv as a Jupyter kernel ─────────────────
echo "🔌 Registering Jupyter kernel..."
uv run python -m ipykernel install \
  --user \
  --name ml-env \
  --display-name "Python 3.11 (ml-env)"

# ── 5. Smoke-test the installs ────────────────────────────────
echo ""
echo "🧪 Running quick sanity checks..."

uv run python - <<'EOF'
import torch, mlx.core as mx, jupyter_core

print(f"  PyTorch  : {torch.__version__}")
print(f"  MPS avail: {torch.backends.mps.is_available()}")
print(f"  MLX      : {mx.__version__}")
print(f"  Jupyter  : {jupyter_core.__version__}")

# Quick MPS tensor test
if torch.backends.mps.is_available():
    t = torch.ones(3, device="mps")
    print(f"  MPS test : {t}  ✅")
else:
    print("  MPS test : not available (Intel Mac or macOS < 12.3)")

# Quick MLX test
a = mx.array([1.0, 2.0, 3.0])
print(f"  MLX test : {a}  ✅")
EOF

# ── 6. Done ───────────────────────────────────────────────────
echo ""
echo "=============================================="
echo "  ✅  Setup complete!"
echo ""
echo "  Start JupyterLab:"
echo "    cd $PROJECT_DIR && uv run jupyter lab"
echo ""
echo "  Or activate the venv manually:"
echo "    source $PROJECT_DIR/.venv/bin/activate"
echo "=============================================="
