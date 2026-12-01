# SeqSeg model training plan

Inventory date: 16 Nov 2026. Sources: `Datasets_Dashboard.xlsx`, `/Users/nsveinsson/Documents/datasets`, and the Vascular Model Repository catalog in `vmr/vmr_all/VMR_dataset.csv`.

SeqSeg trains on one vessel tree at a time. Each case needs `images/`, `truths/`, and `centerlines/` (`.vtp` with `MaximumInscribedSphereRadius` in the same units as the image). Surfaces are optional and can be rasterized into labels. VMR files are in centimeters until they are scaled by 10 into a millimeter package. Use `default_mm` after that scale.

Artery, vein, and airway are three models, not one label. A single binary volume would let the tracker jump between trees.

## Target models

| Model | Can train now | Cases on disk | What is missing |
|---|---|---|---|
| Pulmonary artery CT | Partial | PARSE 100, airRC artery label 254, VMR pulmonary CT 8 | PARSE has no centerlines. airRC is not in the SeqSeg folder layout. VMR is still in centimeters. |
| Pulmonary vein CT | Partial | airRC vein label and centerlines, 254 | Same layout work as the artery set. No second public vein set on disk. |
| Airway CT | Partial | airRC airway label and centerlines, 254 | Same layout work. |
| Pulmonary artery MR | Partial | VMR pulmonary MR and CT/MR, 40 | Not packaged in millimeters. No vein or airway labels. |
| Pulmonary vein MR | No | 0 | No dataset in the dashboard or on disk. |
| Airway MR | No | 0 | No dataset in the dashboard or on disk. |
| Coronary CT | Yes | ImageCAS (CAS_X) 640 train / 160 test, ASOCA 40 train with centerlines, VMR coronary CT 31 | Merge into one millimeter folder. CAS_X has 840 train images and 640 labels. ASOCA truths are a mix of `.nrrd` and `.mha`. |
| Coronary MR | Weak | VMR coronary MR, 10 | `vmr/vmr_coronaries/mr/` is empty. No other coronary MR set in the dashboard. |
| Cerebral CT | Partial | TopCoW CT (about 90 training pairs plus 5 validation images), TopBrain CT 25 | No centerlines. TopCoW validation has images only. |
| Cerebral MR | Partial | CAS 100 with labels and surfaces, TopCoW MR, TopBrain MR 25, VMR cerebral MR 4 | CAS has 15 centerlines of 100. TopCoW and TopBrain have surfaces or masks, not centerlines. |
| Aorta CT | Yes | VMR aorta CT 39 plus abdominal CT 16, MICCAI AVT 56 with centerlines, AortaSeg24 50 with centerlines | Package and scale VMR. Decide whether abdominal and thoracic share one model. |
| Aorta MR | Partial | VMR aorta MR 43 plus abdominal MR 6 | Not packaged in millimeters. MM-WHS only labels a short ascending trunk. |

Weights already named in SeqSeg for aorta CT/MR (`Dataset006` / `Dataset005` and the resolution variants) and coronary CT (`Dataset010_SEQCOROASOCACT`). Pulmonary MR and PARSE CT have dataset names (`Dataset007_SEQPULMONARYMR`, `Dataset016_SEQPULMPARSECT`). Those names are not a substitute for a new combined training folder.

## What else is worth a model

- **Fontan MR**, separate from the 40-case pulmonary artery MR set. The millimeter package is `vmr/fontan_seqseg` (23 MR, 1 CT). Mixing Fontan into the PAH/healthy pulmonary model changes the anatomy the tracker learns.
- **Abdominal aorta CT.** VMR has 16 CT cases. AAA-100 has 100 meshes and centerlines and no images, so it cannot train SeqSeg. AbdomenAtlas-8K is on the dashboard and not downloaded; its aorta label is one structure in a multi-organ CT, not a centerlined tree.
- **Glenn MR.** Four VMR cases. Too small to train alone. Keep them out of the Fontan set.
- **Circle of Willis** is the cerebral model if the label is the Willis polygon (TopCoW). TopBrain and CAS are broader intracranial trees. Train Willis CT and Willis MR only if that is the target; do not mix them silently with a full cerebral-tree label.

Not SeqSeg training sets: MM-WHS (chambers plus a short aorta and pulmonary trunk), the 5 CT / 5 MR cardiac-plus-aorta test sheets, aortic-valve point sheets, TotalSegmentator heart (101 cardiac CT volumes, trunk-level vessels), IXI and the other MRA brain links (no vessel labels), and the stenosis-label request on the dashboard (an annotation task, not a dataset).

## Dashboard versus disk

On disk and useful:

| Dashboard name | On disk | Role |
|---|---|---|
| VMR | `datasets/vmr` | Aorta, coronary, pulmonary, cerebral, Fontan |
| ASOCA | `ASOCA_dataset/mm` | Coronary CT, 40 images and centerlines |
| ImageCAS | `CAS_X_coronary_dataset` | Coronary CT, largest set |
| MICCAI23 ATV | `MICCAI_Challenge23_Aorta_Tree_Data` | Aorta CT, 56, centerlines present |
| AortaSeg24 | `aortaseg24/aortaseg24_processed` | Aorta CT, 50, centerlines present |
| CAS cerebral | `CAS_cerebral_dataset` | Cerebral MR, 100 labels, 15 centerlines |
| TopCow23/24 | `TOPCOW_willis_dataset` | Willis CT and MR, no centerlines |
| TopBrain24/25 | `TopBrain_Data_Release_Batches1n2_081425` | 25 CT and 25 MR, surfaces and labels, no centerlines |
| AirRC | `airRC_dataset` | CT artery, vein, and airway, 254 labeled of 623 images |
| PARSE | `PARSE_dataset` | Pulmonary artery CT, 100, no centerlines |
| AAA-100 | `AAA_models_dataset_no_images` | Meshes and centerlines, no images |
| CCA coronary | `CCA_coronary_dataset` | 20 CT image/label pairs, no centerlines |
| TotalSegmentator | heart subset only, 101 CT | Not a vessel-tree set |

Listed on the dashboard and not on disk: Vessel12 (20 annotated lung CT), the Kaggle pulmonary artery/vein set (95 CT), Aneurisk, IXI, AbdomenAtlas-8K, the full TotalSegmentator release (1228 CT), and a usable MM-WHS folder. MIDRC has one downloaded case and no vessel labels.

## Work in order

1. **Coronary CT.** Build one millimeter folder from CAS_X (the 640 labeled train cases), ASOCA, and VMR coronary CT. Confirm every centerline radius is in millimeters. Hold out the CAS_X test set and the ASOCA test set. Train with `default_mm`.
2. **Aorta CT.** Build one millimeter folder from MICCAI AVT, AortaSeg24, and VMR thoracic aorta CT. Add VMR abdominal aorta CT only if the label is the same lumen tree. AAA-100 stays out until images exist.
3. **Aorta MR.** Scale the 43 VMR aorta MR cases the same way as `fontan_seqseg`: images, surfaces, centerlines, and labels in millimeters.
4. **Pulmonary artery CT.** Compute PARSE centerlines from the 100 surfaces. Export airRC label 3 and `centerlines_fmm_arteries_v2` into `images/`, `truths/`, `centerlines/`. Add the 8 VMR pulmonary CT cases in millimeters. Keep Fontan CT out.
5. **Pulmonary vein CT and airway CT.** Same airRC export for label 4 / `centerlines_fmm_veins_v2` and label 1 / `centerlines_fmm_airways_v2`. Skip label 2 (airway wall). The existing train/test lists cover 180 of the 254 labeled cases; decide whether to recompute that split on all 254.
6. **Pulmonary artery MR.** Package the 40 VMR pulmonary MR and CT/MR cases in millimeters, using `vmr_split_03_pulmonary_mr_incl_ct_mr.yaml` for the holdout. This is arteries only.
7. **Cerebral MR.** Finish centerlines for the remaining CAS cases (15 of 100 exist). Add TopCoW MR and TopBrain MR after centerlines exist. VMR adds 4 MR cases; 22 other VMR cerebral rows have no modality tag and need a check before use.
8. **Cerebral CT.** Centerlines for TopCoW CT and TopBrain CT, then the same millimeter layout.
9. **Coronary MR.** Assemble the 10 VMR cases. Treat the model as a pilot. More MR coronary cases have to come from new data.
10. **Fontan MR.** Already packaged. Train separately from step 6.

Pulmonary vein MR and airway MR stop here. Nothing in the dashboard or in `Documents/datasets` has those labels.

## Shared checks before each training run

- One case id matches across image, label, and centerline.
- Label and image share size, spacing, origin, and direction.
- `MaximumInscribedSphereRadius` is in millimeters. On VMR files, section size and area arrays can still be in centimeters; SeqSeg does not read those.
- Patient-level folds, with a fixed external test set written into `TEST_CASES` where a challenge already defined one (CAS_X test, ASOCA test, TopCoW validation, airRC split).
- Dataset ids that do not collide with `Dataset005`–`Dataset010`, `Dataset016`, or the Fontan ids already used on the cluster (20 and 21).
