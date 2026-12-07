"""
Naked-Eye 3D OutFrame-GG v4.10.0 modular pipeline package.

Modules:
  - config:    constants, unified model_lock.json loader, profiles (standard/premium), 25-episode presets,
               8-scheme overlay registry, 3-channel (Colab/Kaggle/Modal) specs & output naming, pop schedule helpers
  - overlays:  8 consolidated RGBA overlay schemes (A / F1 / F2 / G1 / M1 / FL / TP / B2), dynamic frosted/blur
               outer canvases, dual-layer physical shadow (contact + depth-scaled drop), localized pop_region masks
  - matting:   BiRefNet full-frame independent cross-verification (Stage 3.5) with commit tracking & lazy SAM2 relocator
  - qc:        RAFT / DIS optical-flow motion-compensated temporal audit (with on-demand forward-backward occlusion check),
               12-dimension S/A/B/C/D scorecard (non-blocking), 4-metric coverage tracking & on-demand numbered review sheets
  - repair:    contiguous anomaly span merging, --auto-repair closed loop with staged escalation, unified refine_alpha
               baseline, neighbor non-degradation rollback, anti-self-verification bias & repair_history.jsonl
  - delivery:  -16 LUFS audio filter graph, 3:4 cover scoring, final hard QC, quality-summary.json & atomic promotion
  - modal_app: Modal Serverless third render channel (L4 GPU, Volumes, direct delivery, 12D QC, BGM mix, $30 budget gate)
"""

PIPELINE_VERSION = "4.28.0"
