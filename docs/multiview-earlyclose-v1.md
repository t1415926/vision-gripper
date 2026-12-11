# Early-close eight-view dataset v1

Source manifest: `/aidata/Dts/vison-arm/outputs/early-close-dataset-v1-20261202/training-manifest-early-close-v1.json`

This dataset takes a deterministic, scene-stratified 1/8 sample separately from the source train, validation, and test splits. Every sampled source trajectory is replayed with its original early-close actions, then rendered from V0–V7. All eight variants of a source trajectory stay in its original split, preventing view-level leakage. RGB and target instance Mask are rendered from the same simulator state. RGB keeps the original scene visuals, including the gripper palm shell; only the preview image hid that shell.

Each output episode uses the existing wrist dataset fields. `actions/control` contains camera-frame action labels. `actions/control_base` preserves the source action labels. `observations/T_base_cam` is the transform that maps camera coordinates into the robot base frame, `[T+1,4,4]`; `observations/R_cam_base` is its rotation inverse, `[T+1,3,3]`. Both are evaluated at each observation time. The gripper command is unchanged.

The source action is normalized OSC_POSE delta: translation scale 0.05 m, rotation axis-angle scale 0.5 rad. For an action at observation time `t`:

```
a_cam[:3] = R_cam_base[t] @ a_base[:3]
a_cam[3:6] = R_cam_base[t] @ a_base[3:6]
a_cam[6] = a_base[6]
```

At inference, use the current calibrated camera-to-base rotation to convert back before sending the action to the existing base-frame controller:

```
a_base[:3] = R_base_cam[current] @ a_cam[:3]
a_base[3:6] = R_base_cam[current] @ a_cam[3:6]
a_base[6] = a_cam[6]
```

For hardware, compute `T_base_cam(current) = T_base_eef(current) @ T_eef_cam`, where `T_eef_cam` comes from hand-eye calibration for the selected physical camera placement. Translation of the transform is saved for calibration/audit; delta vectors are rotated only. Do not apply the translation component to action increments.

The action/state normalization in the generated manifest is recomputed from the sampled training split only. Source validation/test groups remain held out. The source data and previous manifests are unchanged.
