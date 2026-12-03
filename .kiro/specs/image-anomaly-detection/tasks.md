# Tasks — Image Anomaly Detection

| ID | Task | Status |
|----|------|--------|
| T-IMG-01 | Implement ImagePreprocessor.preprocess() with lazy torchvision import | ⚠️ Code exists, not end-to-end tested |
| T-IMG-02 | Implement ImagePreprocessor.preprocess_batch() | ⚠️ |
| T-IMG-03 | Implement ImagePreprocessor.preprocess_iter() | ⚠️ |
| T-IMG-04 | Implement PatchCoreModel.fit() with coreset subsampling | ⚠️ Code exists, not tested |
| T-IMG-05 | Implement PatchCoreModel.predict() with k-NN distance scoring | ⚠️ |
| T-IMG-06 | Implement PatchCoreModel.save()/load() | ⚠️ |
| T-IMG-07 | Implement CNNClassifier with ResNet18 + custom head | ⚠️ Code exists |
| T-IMG-08 | Implement CNNClassifier.train() loop | ⚠️ |
| T-IMG-09 | Implement CNNClassifier.predict() | ⚠️ |
| T-IMG-10 | Implement GradCAM with forward/backward hooks | ⚠️ Code exists |
| T-IMG-11 | Implement GradCAM.overlay() with OpenCV | ⚠️ |
| T-IMG-12 | Implement run_image_analysis() service end-to-end | ⚠️ Outline present, not functional |
| T-IMG-13 | Handle tabular+image_path datasets in service | ❌ |
| T-IMG-14 | Store Anomaly rows with all provenance fields | ⚠️ Partial |
| T-IMG-15 | Save anomaly map PNG and store path | ⚠️ _save_anomaly_map() stub |
| T-IMG-16 | ModelRun progress tracking during batch | ❌ |
| T-IMG-17 | Fix UUID-string mismatch in image results query | ❌ `Anomaly.analysis_id == analysis_uuid` fails with GUID string type |
| T-IMG-18 | Build ImageAnomalyDetection.tsx page: dataset selector, model selector | ❌ |
| T-IMG-19 | Build results grid with thumbnail + score badge | ❌ |
| T-IMG-20 | Build single-record detail view (original + overlay) | ❌ |
| T-IMG-21 | Build empty state when no image datasets | ❌ |
| T-IMG-22 | Write test: preprocess() returns correct tensor shape | ❌ |
| T-IMG-23 | Write test: PatchCore fit + predict with 5 test images | ❌ |
| T-IMG-24 | Write test: GradCAM generate returns [0,1] heatmap | ❌ |
| T-IMG-25 | Write test: analyze endpoint returns analysis_id | ❌ |
| T-IMG-26 | Write test: every Anomaly row has source_record_id | ❌ |
