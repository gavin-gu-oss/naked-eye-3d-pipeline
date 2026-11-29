"""
Naked-Eye 3D Plan B v4.7.0 modular pipeline package.

Six high-cohesion modules:
  - config:   constants, profiles (standard/premium), 25-episode A/F presets, pop schedule helpers
  - overlays: A / F1 / F2 single-layer RGBA overlays, localized pop_region masks, 3-layer compositing
  - matting:  BiRefNet full-frame independent cross-verification (Stage 3.5) & lazy SAM2 anomaly relocator
  - qc:       RAFT / DIS optical-flow motion-compensated temporal audit, 12-dimension S/A/B/C/D scorecard
              with veto-first hard gates, 100% numbered review sheets & suspect triptychs
  - repair:   contiguous anomaly span merging, --auto-repair closed loop with rollback & repair_history.jsonl,
              frame_fixes.json targeted patching, and _review_cache persistence
  - delivery: -16 LUFS audio filter graph, 3:4 cover scoring, final hard QC & atomic promotion
"""

PIPELINE_VERSION = "4.7.0"
