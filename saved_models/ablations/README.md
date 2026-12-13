# Ablation weights (`<variant>.weights.h5`)

Built by `src/proposed_model.build_model(38, cbam, multiscale)`.

| File | CBAM | Multi-scale stem | Label smoothing |
|---|---|---|---|
| D_plus_label_smoothing (full candidate) | yes | yes | yes |
| E_without_cbam (final proposed) | no | yes | yes |
| F_without_multiscale | yes | no | yes |
| C_plus_multiscale (without label smoothing) | yes | yes | no |
| B_plus_cbam | yes | no | no |
| A_residual | no | no | no |
