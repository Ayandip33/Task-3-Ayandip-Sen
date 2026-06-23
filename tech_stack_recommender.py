# ============================================================
# AI Internship Programme — Batch 2026
# Project 3: AI Recommendation Logic
# System: Tech Stack Recommender (Content-Based Filtering)
# Algorithm: TF-IDF + Cosine Similarity
# Dataset: raw_skills.csv
# Author: Ayandip Sen | VIT Chennai
# ============================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────
# STEP 1: LOAD & UNDERSTAND THE DATASET (Ingestion)
# ─────────────────────────────────────────────────────────────
print("=" * 65)
print("  Project 3: AI Recommendation Logic — Tech Stack Recommender")
print("=" * 65)

df = pd.read_csv("raw_skills.csv")

print(f"\n📦 DATASET LOADED: raw_skills.csv")
print(f"   Total Job Roles : {len(df)}")
print(f"   Columns         : {list(df.columns)}")
print("\n📋 Sample Job Roles in Dataset:")
for _, row in df.head(6).iterrows():
    skills_preview = " | ".join(row["skills"].split()[:5]) + "..."
    print(f"   [{row['job_role']:30s}] → {skills_preview}")

# ─────────────────────────────────────────────────────────────
# STEP 2: FEATURE EXTRACTION — TF-IDF VECTORIZATION
# ─────────────────────────────────────────────────────────────
print("\n" + "─" * 65)
print("⚙️  STEP 2: FEATURE EXTRACTION — TF-IDF VECTORIZATION")
print("─" * 65)

print("""
   Why TF-IDF over Binary?
   ─────────────────────────────────────────────────
   Binary (0/1)  → Treats 'software' same as 'pytorch'
   TF-IDF        → Rewards specific, rare skills higher weight
                   Penalizes generic, high-frequency tags
   ─────────────────────────────────────────────────
   Formula:
     TF  = Count(term in document) / Total terms
     IDF = log(Total Documents / Documents with term)
     TF-IDF Weight = TF × IDF
""")

vectorizer = TfidfVectorizer()
tfidf_matrix = vectorizer.fit_transform(df["skills"])
vocabulary = vectorizer.get_feature_names_out()

print(f"   ✅ TF-IDF Matrix built: {tfidf_matrix.shape[0]} roles × {tfidf_matrix.shape[1]} unique skill dimensions")
print(f"   Vocabulary size: {len(vocabulary)} unique skills")
print(f"   Sample vocab: {list(vocabulary[:10])}")

# ─────────────────────────────────────────────────────────────
# STEP 3: CAPTURE USER STATE (Minimum 3 skills required)
# ─────────────────────────────────────────────────────────────
print("\n" + "─" * 65)
print("👤 STEP 3: USER PROFILE INGESTION (Min. 3 skills)")
print("─" * 65)

def build_user_profile(user_skills: list) -> np.ndarray:
    """
    Converts raw user skill tags into a TF-IDF weighted vector
    in the exact same vocabulary space as the job-role matrix.
    """
    user_text = " ".join(user_skills)
    user_vector = vectorizer.transform([user_text])
    return user_vector

def recommend(user_skills: list, top_n: int = 5) -> pd.DataFrame:
    """
    4-Step Ranking Pipeline:
    1. Ingestion  — Accept user skill list
    2. Scoring    — Cosine similarity vs all job roles
    3. Sorting    — Descending order by similarity score
    4. Filtering  — Return Top-N results only
    """
    if len(user_skills) < 3:
        print("   ⚠️  Please provide at least 3 skills for accurate matching.")
        return pd.DataFrame()

    # Step 1: Ingestion
    user_vec = build_user_profile(user_skills)

    # Step 2: Scoring — Cosine Similarity
    scores = cosine_similarity(user_vec, tfidf_matrix).flatten()

    # Step 3: Sorting — Descending order
    ranked_indices = np.argsort(scores)[::-1]

    # Step 4: Filtering — Top-N only
    results = []
    for rank, idx in enumerate(ranked_indices[:top_n], start=1):
        role = df.iloc[idx]["job_role"]
        score = scores[idx]
        top_skills = df.iloc[idx]["skills"].split()[:5]
        results.append({
            "Rank": rank,
            "Job Role": role,
            "Match Score": round(score, 4),
            "Match %": f"{score * 100:.1f}%",
            "Key Skills": ", ".join(top_skills)
        })

    return pd.DataFrame(results)

# ─────────────────────────────────────────────────────────────
# STEP 4: RUN RECOMMENDATION DEMOS
# ─────────────────────────────────────────────────────────────
print("\n" + "─" * 65)
print("🔮 STEP 4: RECOMMENDATION DEMOS")
print("─" * 65)

# ── Demo 1: Python + Machine Learning + Data Analysis
user_A = ["python", "machine_learning", "data_analysis", "sql", "statistics"]
print(f"\n🧑‍💻 USER A Skills: {user_A}")
print("─" * 55)
results_A = recommend(user_A, top_n=5)
print(results_A.to_string(index=False))

# ── Demo 2: Cloud + Docker + Kubernetes
user_B = ["aws", "docker", "kubernetes", "cloud", "automation", "linux"]
print(f"\n🧑‍💻 USER B Skills: {user_B}")
print("─" * 55)
results_B = recommend(user_B, top_n=5)
print(results_B.to_string(index=False))

# ── Demo 3: Deep Learning + NLP + Python
user_C = ["python", "deep_learning", "nlp", "pytorch", "transformers"]
print(f"\n🧑‍💻 USER C Skills: {user_C}")
print("─" * 55)
results_C = recommend(user_C, top_n=5)
print(results_C.to_string(index=False))

# ── Demo 4: JavaScript + React + CSS
user_D = ["javascript", "react", "html", "css", "nodejs", "typescript"]
print(f"\n🧑‍💻 USER D Skills: {user_D}")
print("─" * 55)
results_D = recommend(user_D, top_n=5)
print(results_D.to_string(index=False))

# ─────────────────────────────────────────────────────────────
# STEP 5: COLD START HANDLING
# ─────────────────────────────────────────────────────────────
print("\n" + "─" * 65)
print("🧊 STEP 5: COLD START HANDLING")
print("─" * 65)

def cold_start_fallback(top_n: int = 3) -> pd.DataFrame:
    """
    When user has no skill history (vector of zeros),
    fall back to globally trending roles by skill density.
    """
    df_copy = df.copy()
    df_copy["skill_count"] = df_copy["skills"].apply(lambda x: len(x.split()))
    return df_copy.nlargest(top_n, "skill_count")[["job_role", "skill_count"]].reset_index(drop=True)

print("\n   Simulating a NEW user with no history (Cold Start)...")
print("   Strategy: Trending Fallback — Global Popularity\n")
trending = cold_start_fallback(top_n=3)
print("   🔥 Trending Roles (Most Skill-Rich):")
for _, row in trending.iterrows():
    print(f"      → {row['job_role']} ({row['skill_count']} skills in profile)")

# ─────────────────────────────────────────────────────────────
# STEP 6: VISUALIZATIONS
# ─────────────────────────────────────────────────────────────
print("\n" + "─" * 65)
print("🎨 STEP 6: GENERATING VISUALIZATIONS...")
print("─" * 65)

fig, axes = plt.subplots(2, 2, figsize=(16, 12))
fig.suptitle("Project 3 — Tech Stack Recommender: AI Recommendation Logic",
             fontsize=15, fontweight="bold", y=0.98)

PALETTE = ["#2c3e50", "#e74c3c", "#3498db", "#2ecc71", "#9b59b6"]

# ── Plot 1: Top 5 Recommendations for User A
ax1 = axes[0, 0]
if not results_A.empty:
    roles_A = results_A["Job Role"].str[:20]
    scores_A = results_A["Match Score"]
    bars = ax1.barh(roles_A[::-1], scores_A[::-1], color=PALETTE, edgecolor="white", height=0.6)
    for bar, val in zip(bars, scores_A[::-1]):
        ax1.text(bar.get_width() + 0.005, bar.get_y() + bar.get_height()/2,
                 f"{val:.2%}", va="center", fontsize=9, fontweight="bold")
    ax1.set_title("User A: Python + ML + SQL\n(Top 5 Recommended Roles)", fontweight="bold")
    ax1.set_xlabel("Cosine Similarity Score")
    ax1.set_xlim(0, max(scores_A) + 0.18)
    ax1.grid(True, axis="x", alpha=0.3)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

# ── Plot 2: Top 5 Recommendations for User B
ax2 = axes[0, 1]
if not results_B.empty:
    roles_B = results_B["Job Role"].str[:22]
    scores_B = results_B["Match Score"]
    bars2 = ax2.barh(roles_B[::-1], scores_B[::-1], color=PALETTE[::-1], edgecolor="white", height=0.6)
    for bar, val in zip(bars2, scores_B[::-1]):
        ax2.text(bar.get_width() + 0.005, bar.get_y() + bar.get_height()/2,
                 f"{val:.2%}", va="center", fontsize=9, fontweight="bold")
    ax2.set_title("User B: Cloud + Docker + K8s\n(Top 5 Recommended Roles)", fontweight="bold")
    ax2.set_xlabel("Cosine Similarity Score")
    ax2.set_xlim(0, max(scores_B) + 0.18)
    ax2.grid(True, axis="x", alpha=0.3)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

# ── Plot 3: TF-IDF Weight Heatmap (Top skills across top roles)
ax3 = axes[1, 0]
top_roles = df.head(8)["job_role"].tolist()
top_roles_matrix = tfidf_matrix[:8].toarray()
common_skills = ["python", "sql", "docker", "aws", "deep_learning",
                 "javascript", "tensorflow", "kubernetes", "git", "cloud"]
skill_indices = [np.where(vocabulary == s)[0][0] for s in common_skills if s in vocabulary]
actual_skills = [vocabulary[i] for i in skill_indices]
heat_data = top_roles_matrix[:, skill_indices]
heat_df = pd.DataFrame(heat_data, index=[r[:18] for r in top_roles], columns=actual_skills)
sns.heatmap(heat_df, ax=ax3, cmap="Blues", annot=True, fmt=".2f",
            linewidths=0.5, cbar_kws={"shrink": 0.8}, annot_kws={"size": 7})
ax3.set_title("TF-IDF Weight Heatmap\n(Job Roles × Key Skills)", fontweight="bold")
ax3.tick_params(axis="x", rotation=30, labelsize=8)
ax3.tick_params(axis="y", labelsize=8)

# ── Plot 4: Cosine Similarity — User A vs User C comparison
ax4 = axes[1, 1]
scores_all_A = cosine_similarity(build_user_profile(user_A), tfidf_matrix).flatten()
scores_all_C = cosine_similarity(build_user_profile(user_C), tfidf_matrix).flatten()
role_labels = [r[:15] for r in df["job_role"].tolist()]
x = np.arange(len(role_labels))
width = 0.38
bars_a = ax4.bar(x - width/2, scores_all_A, width, label="User A (ML+SQL)", color="#3498db", alpha=0.85)
bars_c = ax4.bar(x + width/2, scores_all_C, width, label="User C (NLP+DL)", color="#e74c3c", alpha=0.85)
ax4.set_title("Similarity Landscape\nUser A (ML+SQL) vs User C (NLP+DL)", fontweight="bold")
ax4.set_xlabel("Job Roles")
ax4.set_ylabel("Cosine Similarity Score")
ax4.set_xticks(x)
ax4.set_xticklabels(role_labels, rotation=60, ha="right", fontsize=6)
ax4.legend(loc="upper right", fontsize=8)
ax4.grid(True, axis="y", alpha=0.3)
ax4.spines["top"].set_visible(False)
ax4.spines["right"].set_visible(False)

plt.tight_layout()
plt.savefig("recommendation_dashboard.png", dpi=150, bbox_inches="tight")
print("   ✅ Dashboard saved as 'recommendation_dashboard.png'")
plt.show()

# ─────────────────────────────────────────────────────────────
# STEP 7: INTERACTIVE CLI MODE
# ─────────────────────────────────────────────────────────────
print("\n" + "─" * 65)
print("🖥️  STEP 7: INTERACTIVE MODE")
print("─" * 65)

def interactive_recommender():
    print("""
   ┌─────────────────────────────────────────────────┐
   │    🤖 TECH STACK RECOMMENDER — INTERACTIVE      │
   │    Powered by TF-IDF + Cosine Similarity        │
   └─────────────────────────────────────────────────┘
   Available skills (examples):
   python, java, javascript, sql, html, css, react,
   aws, docker, kubernetes, machine_learning, deep_learning,
   nlp, pytorch, tensorflow, c, c++, git, linux, bash,
   algorithms, data_analysis, statistics, cloud, networking

   Type 'quit' to exit.
    """)

    while True:
        raw_input_str = input("   Enter your skills (comma-separated, min 3): ").strip()
        if raw_input_str.lower() == "quit":
            print("   👋 Exiting recommender. Good luck!")
            break

        skills = [s.strip().lower().replace(" ", "_") for s in raw_input_str.split(",") if s.strip()]

        if len(skills) < 3:
            print("   ⚠️  Please enter at least 3 skills.\n")
            continue

        print(f"\n   🔍 Processing {len(skills)} skills: {skills}")
        print("   " + "─" * 52)

        results = recommend(skills, top_n=5)
        if not results.empty:
            print(results.to_string(index=False))

        print()
        again = input("   Try another profile? (y/n): ").strip().lower()
        if again != "y":
            print("   ✅ Session complete!")
            break

# Run demo without blocking (auto-mode for non-interactive environments)
print("\n   Running automated demo (type your own skills below or Ctrl+C to skip):\n")
try:
    interactive_recommender()
except (EOFError, KeyboardInterrupt):
    print("\n   [Non-interactive environment detected — skipping CLI mode]")

# ─────────────────────────────────────────────────────────────
# FINAL SUMMARY
# ─────────────────────────────────────────────────────────────
print("\n" + "=" * 65)
print("  ✅ PROJECT 3 COMPLETE — SUMMARY")
print("=" * 65)
print("  Type       : Content-Based Filtering Recommendation Engine")
print("  Algorithm  : TF-IDF Vectorization + Cosine Similarity")
print(f"  Dataset    : raw_skills.csv ({len(df)} job roles, {len(vocabulary)} unique skills)")
print("  Pipeline   : Ingestion → Scoring → Sorting → Filtering (Top-N)")
print("  Cold Start : Trending Fallback implemented")
print("  Demo Users : 4 user profiles tested successfully")
print("=" * 65)
print("  AI Internship Programme | Batch 2026 | Ayandip Sen")
print("=" * 65)
