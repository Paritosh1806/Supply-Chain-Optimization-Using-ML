AI-BASED SUPPLY CHAIN OPTIMIZATION USING MACHINE LEARNING
COMBINED PROJECT PACKAGE

This package combines:
- Paritosh: Stage 2 and Stage 3 files and datasets (kept as the canonical data copy)
- Maanasa: Stage 4 EDA script/results and Stage 5 Random Forest/XGBoost scripts/model artifacts

FOLDER LAYOUT
- dataset/                         Original train.csv
- prepared_data/                   Prepared dataset
- processed_data/                  Final processed dataset
- *.py                             Stage 2 and Stage 3 scripts
- stage4_eda/eda_analysis.py        Stage 4 EDA script (paths adjusted)
- eda_results/                     EDA charts and Maanasa's EDA report
- stage5_models/                   Stage 5 training scripts (paths adjusted)
- models/                          Saved models and model_comparison.csv

IMPORTANT INTEGRATION NOTES
1. The three dataset files from Maanasa's project were byte-for-byte identical to
   the corresponding files in Paritosh's ZIP, so only one copy is kept.
2. Maanasa's ZIP contains repeated nested project folders and an embedded
   train_models.zip. That embedded ZIP itself contains a venv folder and thousands
   of entries. It is intentionally NOT extracted or included in this clean package.
3. The Stage 4 and Stage 5 scripts have been adjusted to locate data/models relative
   to the combined project folder, rather than relying on nested folder names.
4. The saved model files are included, but their compatibility should be tested in
   Paritosh's Python environment before relying on them. Do not delete the original
   model files until they have been tested.
5. The EDA_REPORT.TXT lists weekday/weekend analysis, sales distribution analysis,
   and correlation analysis. The supplied eda_analysis.py script does not currently
   implement those three analyses. The report also says the weekday/weekend result
   is awaiting. These items should be completed or the report updated before final
   submission.
6. The supplied XGBoost script requires the xgboost Python package. Install it in
   the project's venv only if it is not already installed:
       python -m pip install xgboost

SUGGESTED RUN ORDER (from the project root in VS Code terminal)
1. python stage4_eda/eda_analysis.py
2. python stage5_models/train_random_forest.py
3. python stage5_models/train_xgboost.py

The training scripts write trained model files to models/.
