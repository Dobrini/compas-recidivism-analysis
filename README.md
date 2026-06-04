# **Evaluating Bias and Behavioral Risk Factors in Recidivism Prediction**

A machine learning analysis of the COMPAS recidivism dataset examining predictive accuracy, algorithmic fairness, and behavioral risk factors associated with two-year reoffending.

---

## **Background**

My academic background is rooted in biology and behavioral analysis, and while I came to data science through a different path than most, I have always been drawn to projects where the data connects back to real human behavior and outcomes. When I came across ProPublica's 2016 investigation into the COMPAS risk assessment tool, it stood out as a project exploring this intersection. COMPAS (Correctional Offender Management Profiling for Alternative Sanctions) is a proprietary risk scoring tool used across the United States to inform pretrial and sentencing decisions, and ProPublica's analysis raised serious questions about whether it produced racially disparate false positive rates. This project builds on that investigation by independently training classification models on the same dataset, evaluating their performance and fairness against COMPAS as a baseline, and examining what behavioral and criminal history factors most strongly drive recidivism risk in the data. 

---

## **Research Questions**

- Do independently trained machine learning models outperform COMPAS in predicting two-year recidivism?
- Does the racial disparity in false positive rates identified by ProPublica persist across independently trained classifiers?
- What behavioral and criminal history factors are most predictive of two-year recidivism?
- Does the distribution of false positive and false negative errors across racial groups reflect a fundamental fairness tradeoff rather than a correctable modeling flaw?

---

## **Dataset**

**ProPublica COMPAS Analysis Dataset** *(Larson et al., 2016)*

Originally published alongside ProPublica's "Machine Bias" investigation, this dataset contains criminal justice records for defendants screened in Broward County, Florida between 2013 and 2014. The primary file (*compas-scores-two-years.csv*) contains 7,214 cases across 53 variables including demographic information, criminal history, COMPAS decile scores, risk categories, and a two-year recidivism outcome. Following ProPublica's published methodology, the dataset was filtered to 6,172 cases by removing records where the charge date and arrest date were more than 30 days apart, cases lacking sufficient follow-up data, ordinary traffic offenses, and rows without a valid COMPAS score. 

---

## **Methodology**

Seven features available at the time of COMPAS screening were selected as model inputs: age, prior offense count, juvenile felony count, juvenile misdemeanor count, other juvenile charges, current charge degree, and sex. Race was retained in the dataset for post-hoc fairness evaluation but excluded as a model feature, mirroring COMPAS's official design and ensuring the comparison is methodologically consistent. Columns recording recidivism offense details were excluded to prevent data leakage, and COMPAS output columns were excluded to avoid training models that replicate the tool rather than independently predicting the outcome. An 80/20 stratified train/test split was applied to preserve the 54.5/45.5 class balance across both sets.

Three classifiers were trained and evaluated: logistic regression as a transparent and interpretable baseline, random forest as the primary ensemble model, and XGBoost as a higher-capacity alternative. All three were evaluated against COMPAS using accuracy, precision, recall, F1, and ROC-AUC. A fairness evaluation computed false positive rate and false negative rate disaggregated by racial group for all four models, focusing on African-American and Caucasian defendants as the two largest subgroups. 

---

## **Key Findings**

**Model Performance vs. COMPAS**

Logistic regression achieved the highest accuracy (68.4%) and ROC-AUC (0.733) of any model, modestly outperforming COMPAS on both measures. XGBoost was competitive at 67.5% accuracy but neither tree-based model matched logistic regression, suggesting the available features have relatively linear relationships with the recidivism outcome. Notably, COMPAS achieved the highest recall of any model (60.5%), flagging more actual recidivists than any of the three classifiers, though at the cost of lower precision (63.7%) and a higher false positive rate overall.

**Algorithmic Fairness**

The racial disparity in false positive rate identified by ProPublica was replicated across every model in this analysis. COMPAS incorrectly flags African-American defendants who do not reoffend at 40.1%, compared to 20.7% for Caucasian defendants. Logistic regression reduces both absolute rates but maintains nearly the same ratio at 26.0% versus 13.5%. This pattern appearing across all three independently trained classifiers suggests the disparity is embedded in the structure of the data and the features available rather than being specific to COMPAS's proprietary algorithm. The false negative rate runs in the opposite direction across all models, with Caucasian defendants who do reoffend missed at substantially higher rates. Both findings reflect a documented mathematical constraint: when two groups have different underlying recidivism rates, a model optimized for overall accuracy cannot simultaneously equalize both error types. 

**Behavioral Predictors**

Recidivism rate increases steadily across prior offense brackets, rising from 28.6% among defendants with no prior record to 75.8% among those with more than ten prior offenses. Age and prior offense count account for the majority of predictive weight in both tree-based models, which aligns with well-established findings in criminological research showing that age at screening and prior offense history are among the strongest empirical predictors of reoffending. Juvenile offense history, charge severity, and sex contribute meaningfully in XGBoost but carry little weight in random forest, which concentrates nearly 85% of its importance in just two features. 

---

## **Notebook Overview**

The analysis is contained in a single Jupyter notebook (*compas_analysis.ipynb*) organized into five sections: exploratory data analysis, preprocessing, classification modeling, fairness analysis, and behavioral analysis. All figures are saved to *data/processed/* and the notebook is designed to run top-to-bottom without modification.

---

## **Tools Used**

- **Python** -- Core analysis language
- **pandas / NumPy** -- Data manipulation and feature engineering
- **matplotlib / seaborn** -- Data visualization
- **scikit-learn** -- Logistic regression, random forest, preprocessing, and evaluation metrics
- **XGBoost** -- Gradient boosting classification
- **Jupyter Notebook** -- Reproducible analysis environment

---

## **Limitations and Future Directions**

The features available in this dataset are limited to what was recorded at the time of COMPAS screening, meaning behavioral and contextual factors that criminological research identifies as relevant, such as employment status, housing stability, and substance use history, are absent entirely. The dataset also reflects Broward County specifically, and findings may not generalize to other jurisdictions with different demographic compositions or charging practices. A natural extension of this analysis could be an application of the same modeling and fairness evaluation framework to the violent recidivism dataset included in this repository to examine whether the patterns observed here hold when the outcome is defined more narrowly. 

---

## **References** 

Angwin, J., Larson, J., Mattu, S., & Kirchner, L. (2016, May 23). Machine bias. ProPublica. https://www.propublica.org/article/machine-bias-risk-assessments-in-criminal-sentencing  

Larson, J., Mattu, S., Kirchner, L., & Angwin, J. (2016). How we analyzed the COMPAS recidivism algorithm. ProPublica. https://www.propublica.org/article/how-we-analyzed-the-compas-recidivism-algorithm  

ProPublica. (2016). COMPAS analysis [Dataset]. GitHub. https://github.com/propublica/compas-analysis
