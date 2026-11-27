# Explainability and meta-learner validation

## XAI shown in the diagnosis page

The diagnosis page generates the full explanation on demand after an image has
been saved as a prediction. When the user selects **Explain This Result**, the
UI sends `POST /api/history/<prediction_id>/explain/`. The API generates the
explanation for that saved prediction, stores the structured payload in
`Prediction.explanation_data`, and returns it to the page. A current cached
`xai-v2` payload is reused on later requests. Explanation generation does not
retrain or change any model, prediction, probability, or verdict.

The **Why this result?** panel presents three complementary views:

1. **Image evidence with class-targeted Grad-CAM.** Each of the three
   PSO-selected CNNs generates a heatmap for the same final predicted class.
   The app overlays each heatmap on the uploaded image. It also resizes the
   normalized maps to a common image size and combines them using the models'
   fusion weights to produce an ensemble-consensus map. Highlighted areas show
   image regions that influenced a CNN's class score. They do not outline or
   segment a tumour.
2. **Meta-learner evidence with TreeSHAP.** TreeSHAP explains how the saved
   prediction's CNN probability inputs and late-fusion probability contributed
   to the GradientBoostingClassifier's malignant-class decision. Positive
   contributions move the fitted model's decision toward malignant; negative
   contributions move it toward benign. The page lists each feature's input
   probability and contribution, along with the final malignancy probability
   and the explanation output space.
3. **Base-model agreement.** The page shows each CNN's malignancy probability
   and individual vote, how many votes support the final ensemble class, and
   the probability spread (maximum minus minimum). This describes agreement
   among these models. It is not a measure of accuracy, calibration, or
   clinical certainty.

For the deployed four-feature baseline, TreeSHAP uses tree-path-dependent
perturbation in raw decision-score space because the late-fusion feature is an
exact deterministic average of the three CNN probabilities. Independently
perturbing it could create combinations the prediction pipeline cannot
produce. The app checks the SHAP reconstruction against the estimator's
`decision_function` and labels the values as raw decision-score units. These
values must not be described as probability changes. The page shows the
additivity-check result when available. The alternative three-feature
candidate is not deployed; its separate SHAP behavior is described below.

The application also includes the cached XAI evidence in generated PDF
prediction reports. Heatmap image files are saved under
`MEDIA_ROOT/explanations/`; structured values and image URLs are associated
with the prediction record.

### Plain-language explanation for a report

BreastVisionAI provides a case-level explanation for a saved image prediction.
The three selected CNN models each produce a Grad-CAM heatmap for the final
predicted class, highlighting image regions that influenced their outputs.
The application combines the normalized heatmaps with the ensemble fusion
weights to create a consensus visualization. TreeSHAP then describes how the
CNN malignancy probabilities and their late-fusion value influenced the
Gradient Boosting meta-learner's final decision. Positive SHAP contributions
support the malignant direction and negative contributions support the benign
direction. A separate agreement summary reports the individual CNN votes and
their probability spread. These explanations describe the fitted models'
behavior; Grad-CAM is not tumour segmentation, SHAP is not causal evidence,
and model agreement does not establish clinical certainty.

### Short presentation summary

- **Grad-CAM:** highlights image regions influencing each selected CNN's
  predicted class; a fusion-weighted consensus map summarizes their visual
  evidence.
- **TreeSHAP:** shows how the CNN probabilities and late-fusion input move the
  Gradient Boosting decision toward malignant or benign. The deployed model's
  contributions are raw decision-score units.
- **Agreement:** reports the CNN votes and probability spread to show whether
  the component models support the same final class.
- **Scope:** the methods explain model behavior. Heatmaps are not tumour
  boundaries, and agreement is not accuracy or clinical certainty.

## Active baseline

The deployed model remains the four-input GradientBoostingClassifier. Its
ordered features are the selected CNN malignancy probabilities followed by
the equal-weight late-fusion probability. Runtime inference reads
n_features_in_ and, when present, feature_names_in_; it constructs exactly
that ordered schema and rejects an unsupported shape. The deterministic late
fusion input remains in the baseline for compatibility.

## SHAP interpretation

The baseline's late-fusion probability is the deterministic average of the
three CNN probabilities. Interventional TreeSHAP can vary this input separately
from its source values, creating inputs that cannot be produced by inference.
The TreeSHAP report now identifies the malignant estimator class explicitly.
The explanation pipeline validates a deterministic finite validation
background in the model's feature order. For the active four-feature baseline, it uses
tree-path-dependent SHAP in raw decision-score space. That avoids independently
perturbing the deterministic fusion duplicate; contributions can still divide
credit between correlated tree inputs. The raw reconstruction is checked
against decision_function. For a three-feature schema, probability-space
interventional SHAP is preferred; if unsupported, its original exception is
logged and the raw explanation is checked against decision_function. Raw scores
are never compared with probabilities.

Removing the exact redundant fusion feature gives a cleaner input definition,
but the three CNN probabilities remain correlated. Interventional SHAP still
does not model all such dependence and its contributions describe the fitted
model, not causal image evidence. Grad-CAM is also a coarse image attribution,
not lesion segmentation.

## Three-feature candidate

Run python model_training/train_three_feature_meta.py to fit a separate
three-CNN-probability candidate from validation predictions. It writes a
candidate artifact and ordered schema in Stacking_Result/; these files do
not replace the deployed four-feature artifact. The script reports validation
fit metrics and a single held-out test evaluation. The test numbers must not
be used to tune or select the candidate. Deployment requires separate review
of this evaluation and an explicit model-artifact change.

The current checkout contains cached prediction arrays and the saved
four-feature estimator, but does not include datasets_split/. As a result,
the cache labels' semantic association with the dataset directory names cannot
be independently re-audited from image folders here. The training scripts
document alphabetical flow_from_directory labels and name class 0 Benign and
class 1 Malignant; the saved estimator has numeric classes [0, 1]. Verify
the actual class directories and cache-generation provenance before treating
that mapping as independently confirmed.

## Sensitive local database

The tracked SQLite file contained authentication, upload, and prediction rows.
It has been removed from the repository and ignored. Start a clean local
database with python manage.py migrate; the deployment entrypoint performs
the same migration step. Existing rows migrated from an old database retain a
null owner and are visible only to authorized superusers. No Git history was
rewritten.
