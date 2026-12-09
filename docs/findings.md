# Findings

- Trending count is concentrated in a few high-volume categories.
- Views show a long-tail distribution, meaning most videos receive moderate views while a few go extremely viral.
- Engagement ratios give a fairer comparison than raw likes or raw comments.
- Upload hour and upload day provide useful behavioral context but should not be treated as causal without additional data.
- With likes and comments excluded (they define the target), Random Forest reaches a ROC-AUC of about 0.86. View count, category, title length and tag count are the most important features.

## Limitation

This project does not predict whether a brand-new video will become trending. A true trending prediction model would require both trending and non-trending videos, plus early upload metrics or pre-publication metadata.
