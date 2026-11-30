# Loan Approval Lab

A local Streamlit app for an AI course project. Enter eight applicant details to see the estimated payment, projected debt-to-income ratio (DTI), savings coverage, K-means applicant profile, approval tree path, and simulated repayment risk.

## Run on Windows

Open PowerShell in this project folder. Run the first two lines if you need to set up the environment with Python 3.10 or 3.11. Use the third line to start the app, then open the Local URL Streamlit prints. Press Ctrl+C in PowerShell to stop it.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address=127.0.0.1
```

## Try the samples

Choose a preset under **Try a sample application**, then select **Evaluate application**. Each pair changes one input. The result shows every comparison the fitted tree took.

Use **Color theme** in the header to switch between Light and Dark. After evaluating, select **View decision details** to jump to the fitted tree. Teal marks the applicant’s route. Each reached question shows both fitted branches, and alternate branches display a leaf, question, or continuation as appropriate. Hover over, focus, or select a node for its applicant detail. Selecting a node pins its detail, and selecting it again unpins it. On narrow screens, scroll the diagram sideways or open **Read the applicant’s route as text**.

The **Applicant cluster map** is part of the main assessment result. Dots are a reproducible sample of training applicants, colored by their fitted cluster. Diamonds and their halos mark the fitted centroids. A solid line points to the current applicant and a dashed line identifies the assigned group. The map uses two principal components fitted on standardized training features. The **K-means cluster averages** table below it lists training counts and fitted centroids in the original units.

| Preset | Monthly payment | Projected DTI | Prediction | Comparisons |
| --- | ---: | ---: | --- | ---: |
| 12-month term | 10,661.85 | 41.32% | Denied | 3 |
| 24-month term | 5,648.82 | 31.30% | Approved | 6 |
| 12-month credit history | 5,648.82 | 33.30% | Denied | 7 |
| 36-month credit history | 5,648.82 | 33.30% | Approved | 6 |
| Early approval | 5,648.82 | 27.30% | Approved | 2 |

The loan-term pair uses a 50,000 monthly income, 10,000 existing monthly debt payments, a 120,000 principal, and zero missed payments. The credit-history pair uses one missed payment, 65% revolving credit utilization, and 3.00 months of savings coverage. The early-approval preset qualifies on DTI and missed payments even with zero savings and 95% utilization. Change its missed-payment count to two to see the decision turn to Denied.

Use the same currency for all amounts. At a fixed 12% nominal annual rate compounded monthly, the equal payment for principal `P`, monthly rate `r = 0.01`, and term `n` is `P × r / (1 − (1 + r)^(-n))`. Total monthly debt is existing monthly debt payments plus the new payment. Divide total monthly debt by gross monthly income to get projected DTI. Divide liquid savings by total monthly debt to get months of savings coverage.

## Fictional approval policy

1. Deny above 40% projected DTI or with two or more missed credit payments in the past year.
2. Approve at or below 30% DTI after those checks.
3. For the remaining cases, deny if savings cover less than two months of total monthly debt or utilization exceeds 80%.
4. Approve if utilization is at most 50%. At utilization above 50% through 80%, approve if credit history is at least 24 months. Otherwise, deny.

## Training and evaluation

- The seeded generator creates 4,800 applications, with extra cases in the middle DTI band. All models use the same 3,840 training rows and the same 960 held-out rows.
- K-means groups applications by standardized DTI, savings coverage, and utilization. Scaling and clustering fit on training rows only. Center names are ordered by a standardized score that increases with DTI and utilization and decreases with coverage. The result includes the applicant’s profile center in the original units.
- The approval tree receives the five individual predictors and three binary profile indicators. A comparison tree has the same depth limit and minimum leaf size and receives the individual predictors. Both fitted trees reached depth 7 and matched 956 of 960 held-out policy labels (99.58%). The tree with the profile inputs selected zero profile splits. The shown path comes directly from the fitted tree and can differ from the policy order or boundaries.
- Gaussian Naive Bayes estimates the chance of reaching 90 or more days past due within 12 months if the loan is issued. The target is separately sampled from smooth fictional probabilities based on DTI, missed payments, savings coverage, utilization, and history. The probability model receives those five predictors at application time. The held-out Brier score was 0.1330 versus 0.1340 for a constant prediction based on the training event rate. The highest predicted band averaged 69.1% estimated risk and 38.0% observed events, showing overestimation within that band.

Open **Training and held-out evaluation** in the app for the tree comparison, confusion matrix, and full risk table. These checks measure behavior on simulated data. Real lending performance is unknown.

## Run the checks

```powershell
.\.venv\Scripts\python.exe -m unittest -v
```
