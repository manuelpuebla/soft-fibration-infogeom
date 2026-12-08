# Entorno obligatorio para los pilotos

- Python: /private/tmp/claude-501/s/407049703035/scratchpad/venv_np2/bin/python (Python 3.14.3, NumPy 2.5.5, SciPy, torch, transformers, scikit-learn, pandas, matplotlib).
- NO usar /Users/manuelpuebla/Documents/claudio/gdl_info/.venv: tiene NumPy 1.26.4 con Python 3.14, combinación con un bug que sobrescribe en el lugar arrays locales de 256 KiB o más (elisión de temporales).
- Máquina: Apple M1, 8 núcleos, 16 GB de RAM compartida, MPS disponible, sin CUDA ni Triton. Disco libre ~39 GB.
- Modelos ya en la caché de Hugging Face: gpt2, distilbert-base-uncased, bert-base-uncased. Se pueden bajar modelos públicos (por ejemplo Pythia, Mamba) si hace falta.
- Hay tres pilotos corriendo a la vez: limitar torch.set_num_threads(2) y OMP_NUM_THREADS=2, y no ocupar más de ~4 GB de memoria.
