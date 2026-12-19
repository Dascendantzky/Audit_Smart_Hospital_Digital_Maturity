# Smart Hospital Digital Maturity Audit

Data-driven audit of digital maturity and operational efficiency across 276 hospitals in the Smart Hospital Nusantara Consortium, built for the **SYNAPSE 2026** case competition.

## Overview

The consortium has invested in IT budgets, IT staff and IoT devices, but it is unclear whether this improves core operational indicators. This project answers three questions:

1. **Pillar A:** What drives digital maturity, and how does it differ by hospital class and ownership?
2. **Pillar B:** Does higher digital maturity relate to better bed occupancy (BOR) and referral response time?
3. **Pillar C:** Which hospitals have low digital maturity and high operational load at the same time?

## Key Findings

- IT budget is the strongest driver of digital maturity (R² = 0.72 with IT staff, hospital class and ownership as controls).
- Digital maturity is linked to faster referral response (r = -0.32, p < 0.001) but not to BOR (r = 0.03, p = 0.57).
- SatuSehat/RME connection status does not relate to any operational performance measure.
- Telemedicine mediates only 8.5% of the effect on response time; over 90% is direct.
- K-Means gives 3 clusters. The priority cluster (91 hospitals) is concentrated in Papua Tengah, NTT, Sulawesi Tenggara and Sulawesi Barat.

## Methods

Data cleaning (anomalies flagged as NaN, grouped median imputation, outlier handling), Random Forest feature importance, ANOVA / Kruskal-Wallis with Dunn post-hoc, hierarchical OLS, Mann-Whitney U, Negative Binomial regression, mediation analysis, and K-Means (Elbow, Davies-Bouldin, Silhouette).

## Recommendation

**SIAGA-RS** (Sistem Informasi Prioritas & Aksi Digitalisasi Rumah Sakit): a decision-support platform that classifies each hospital and recommends actions, rolled out as MVP, regional pilot, then full scale.

## Deliverables

- Executive summary report (PDF)
- Analysis notebooks for Pillars A, B and C
- Interactive dashboard (Looker Studio): add link here

## Tech Stack

Python, Jupyter, pandas, scikit-learn, statsmodels, matplotlib / seaborn, Looker Studio.

Link: https://datastudio.google.com/u/0/reporting/43c5d2e2-2428-48eb-baed-4e1fb423d34f/page/yX13F
