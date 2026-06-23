# 🤖 AI Internship Programme — Project 3
## AI Recommendation Logic: Tech Stack Recommender

![Python](https://img.shields.io/badge/Python-3.8+-blue?logo=python)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.x-orange?logo=scikit-learn)
![TF-IDF](https://img.shields.io/badge/Algorithm-TF--IDF%20%2B%20Cosine%20Similarity-purple)
![Batch](https://img.shields.io/badge/Batch-2026-green)
![Status](https://img.shields.io/badge/Status-Completed-brightgreen)

---

## 📌 Project Overview

This is **Project 3** of the AI Internship Programme (Batch 2026).

It marks a fundamental shift from **passive classification** (Project 2) to **active prediction** — building an **AI Recommendation Engine** using **Content-Based Filtering**.

The system maps a user's raw skill inputs to the most relevant tech career paths using **TF-IDF vectorization** and **Cosine Similarity** — the same mathematical principles that power Netflix and Amazon recommendations.

> *"We do not write the rules. We provide history, and the machine derives the logic."*

---

## 🏗️ IPO Framework (Master Blueprint)

| Phase | Component | Details |
|-------|-----------|---------|
| **INPUT** | User State | Minimum 3 skill tags entered by user |
| **PROCESS** | TF-IDF Vectorization | Converts skills to weighted numerical vectors |
| **PROCESS** | Cosine Similarity | Measures angular alignment between vectors |
| **OUTPUT** | Top-N Ranked List | Top 5 most relevant job roles returned |

---

## 🧠 Why Content-Based over Collaborative?

| Feature | Collaborative Filtering | Content-Based Filtering ✅ |
|---------|------------------------|--------------------------|
| Requires historical user data | Yes | No |
| Cold-start resistant | No | Yes (item level) |
| Works for new users | No | Yes (with onboarding) |
| Based on | Community behavior | Item attributes |

> **Project 3 uses Content-Based Filtering** — no massive historical datasets needed. Just user skills + item features.

---

## ⚙️ Algorithm: TF-IDF + Cosine Similarity

### Why TF-IDF over Binary?
Binary vectors (0/1) treat every skill equally. **TF-IDF** is smarter:

```
TF  = Count(term in document) / Total terms in document
IDF = log(Total Documents / Documents containing term)
TF-IDF Weight = TF × IDF
```

- **High weight** → Specific, rare skills (e.g., `pytorch`, `kubernetes`)
- **Low weight** → Generic, common skills (e.g., `software`, `computer`)

### Why Cosine Similarity over Euclidean?
Euclidean distance is sensitive to vector magnitude. **Cosine similarity** measures only the **angle** between vectors — making it magnitude-invariant and ideal for text data.

```
cos(θ) = (A · B) / (||A|| × ||B||)

Score 1  → Perfectly aligned (identical interests)
Score 0  → Orthogonal (no shared characteristics)
Score -1 → Opposite orientations
```

---

## 🔄 4-Step Ranking Pipeline

```
User Skills (min 3 tags)
        ↓
[1] INGESTION  → Build TF-IDF user profile vector
        ↓
[2] SCORING    → Cosine similarity vs all 25 job roles
        ↓
[3] SORTING    → Descending order by similarity score
        ↓
[4] FILTERING  → Return Top-5 roles only (prevent choice overload)
```

---

## 🧊 Cold Start Handling

| Problem | Solution |
|---------|----------|
| New user (zero-vector profile) | Trending Fallback — show most skill-rich global roles |
| New item (no tags) | Content-Based inherently handles this via metadata |
| Insufficient skills (<3) | Onboarding prompt — ask for more inputs |

---

## 📊 Sample Output

```
User Skills: ['python', 'machine_learning', 'data_analysis', 'sql', 'statistics']

 Rank  Job Role                          Match Score  Match %
    1  Data Scientist                       0.6093    60.9%
    2  Data Analyst                         0.4213    42.1%
    3  Quantitative Analyst                 0.3920    39.2%
    4  Business Intelligence Developer      0.2220    22.2%
    5  Backend Developer                    0.1283    12.8%
```

---

## 📁 Project Structure

```
Project3_Tech_Stack_Recommender/
│
├── tech_stack_recommender.py      # Main recommendation engine
├── raw_skills.csv                 # Dataset: 25 job roles × skill tags
├── recommendation_dashboard.png  # Auto-generated 4-panel visualization
├── requirements.txt               # Dependencies
└── README.md                      # This file
```

---

## ⚙️ Setup & Run

### 1. Clone the repository
```bash
git clone https://github.com/YOUR_USERNAME/AI-Project3-TechStack-Recommender.git
cd AI-Project3-TechStack-Recommender
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the project
```bash
python tech_stack_recommender.py
```

---

## 🧪 Interactive Mode

When prompted, enter your skills (comma-separated):
```
Enter your skills (comma-separated, min 3): python, docker, aws, cloud
```

The engine will return your Top 5 most matched career paths.

---

## 🎯 Key Concepts Demonstrated

- **Content-Based Filtering** vs Collaborative Filtering
- **Vector Mapping** — bridging the language barrier with numbers
- **TF-IDF Weighting** — penalizing generic terms, rewarding specific ones
- **Cosine Similarity** — magnitude-invariant, orientation-focused matching
- **4-Step Pipeline** — Ingestion → Scoring → Sorting → Filtering
- **Cold Start Problem** — and 3 bypass strategies
- **Top-N Filtering** — preventing choice overload

---

## 👤 Author

**Ayandip Sen**  
B.Tech, VIT Chennai | Batch 2026  
AI Internship Programme  
📧 ayandip.sen2024@vitstudent.ac.in
