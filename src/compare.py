"""Compare the trained models side by side (run after evaluating both).

Run from the repository root:
    python src/compare.py

Outputs in results/:
    comparison.md                  - summary table for the report
    comparison_learning_curves.png - validation loss and macro-F1 per epoch for both models
    comparison_robustness.png      - macro-F1 under each simulated field condition
"""