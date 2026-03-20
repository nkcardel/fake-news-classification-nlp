# Fake News Classifier

A natural language processing project that classifies news articles as fake or factual using machine learning.

## 📌 Project Overview
In an era of rapid information exchange, distinguishing between factual reporting and misinformation is a critical challenge. This project implements a full Natural Language Processing (NLP) pipeline to categorize news articles and identify hidden narrative themes using Machine Learning and Topic Modeling.

By analyzing the linguistic patterns and sentiment of "Fake" vs. "Factual" news, this project achieves a 93% classification accuracy using Support Vector Machines (SVM).

## 🛠️ Libraries used
* **Data/Stats:** `pandas`, `matplotlib`, `seaborn`
* **NLP:** `nltk`, `spacy`, `gensim`, `vaderSentiment`
* **Machine Learning:** `scikit-learn`

## 🚀 Key Implementation Steps
**1. Data Preprocessing & Vectorization**
* Cleaned and lemmatized text using `spaCy` and `NLTK`.
* Transformed raw text into numerical features using **TF-IDF** and **Bag of Words** to prioritize contextually significant terms.

**2. Narrative Discovery (Topic Modeling)**
* Implemented **LDA (Latent Dirichlet Allocation)** and **LSI (Latent Semantic Indexing)**.
* Automated the selection of the optimal number of topics by plotting **Coherence Scores**.

**3. Sentiment Analysis**
* Calculated compound sentiment scores using `VADER` to determine if emotional volatility correlates with factual inaccuracy.

**4. Classification Models**
* Trained and compared **Logistic Regression** and **Linear SVM** (via `SGDClassifier`).
* Evaluated performance using Precision-Recall curves and Confusion Matrices.


## 📊 Results
| Model               | Accuracy |
|---------------------|----------|
| Logistic Regression | 92%      |
| SVM (SGDClassifier) | 93%      |

- **Final Accuracy**: 93%
- **Best Model**: SVM (SGDClassifier)
- **Key Insight:** The model achieved **1.00 Precision** for Fake News, effectively eliminating "False Alarms" when flagging misinformation.
- **Sentiment Correlation:** Fake news in this dataset often correlated with higher negative sentiment scores.

## 📂 Repository Structure
```bash 
├── fake_news_data.csv                         # Raw dataset containing news articles
├── Case Study - Categorizing Fake News.ipynb  # Main Analysis & Code
├── requirements.txt                           # Python Dependencies
└── README.md                                  # Project Documentation
```

## 👩‍💻 How to run
1. Clone this repository
2. Install requirements: `pip install -r requirements.txt`
3. Download the spaCy language model: `python -m spacy download en_core_web_sm`
4. Ensure `fake_news_data.csv` is in the same folder as the notebook
5. Open the notebook in Jupyter
6. Run all cells from top to bottom

---
**Developed by:**   
Nicole Kaye A. Cardel    
nkcardel@gmail.com  
*Software Designer & Developer*
