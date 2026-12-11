# Hole segmentation dataset

Single canonical dataset for hole-aperture instance segmentation.

- images: 139 (85 train / 14 val / 34 quarantine / 6 duplicates)
- labels: 139; annotations: 263 (139 exported + 124 drafts)
- dataset.yaml: group-aware 85/14 split (current map90 training)
- dataset_clean.yaml: deduplicated 122/11 split for comparison
- manifest.json: every exported image, split, group and annotation
- group_manifest.json: 133 grouped rows with 34 quarantine
- split_audit.json: six removed near-duplicate train/val pairs
- source datasets were archived under
  artifacts/hole_segmentation/datasets_archive_20261209/
