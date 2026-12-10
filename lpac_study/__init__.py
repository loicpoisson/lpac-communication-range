"""Study of the LPAC communication-range anomaly (Agarwal et al., T-RO 2025).

The package evaluates the published, pre-trained LPAC-K3 model, the CVT baselines of the
CoverageControl library and our model variants (``variants.py``, among them V4) under varying
communication ranges, intervenes on the model's inputs at inference (``factorial.py``), and
records graph statistics (degree, effective rank of GNN layer outputs) along the trajectories.
Training goes through ``training/train_launch.py`` in the repository, which builds the same
variants.
"""
