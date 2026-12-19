# StudentGuard AI 🎓
### AI-Based Early Dropout Prediction and Intelligent Student Support System

StudentGuard AI is an intelligent academic support platform designed to identify students who may be at risk of dropping out and help faculty provide timely, personalized academic interventions.

It combines Machine Learning, Retrieval-Augmented Generation (RAG), and a Multi-Agent AI architecture to support data-driven student monitoring and intervention planning.

## 🚀 Key Features

- **Student Risk Prediction:** Uses a Random Forest classifier to estimate academic dropout risk.
- **Student Dashboard:** Displays academic indicators and student performance.
- **Data Upload:** Upload student academic records through CSV files.
- **AI Academic Explanation:** Generates understandable explanations of student performance.
- **Personalized Recommendations:** Suggests academic support based on student indicators.
- **Multi-Agent Intelligence:** Three specialized agents collaborate to analyze student profiles and generate support plans.
- **RAG Knowledge Retrieval:** Retrieves relevant guidance from a ChromaDB knowledge base.
- **Intervention Tracking:** Records faculty interventions and follow-up status.
- **Student Progress Tracking:** Maintains academic progress reviews using SQLite.

## 🧠 Multi-Agent Architecture

### Agent 1 – Student Risk Intelligence
Uses a trained Random Forest model to estimate the student's dropout risk category and probability.

### Agent 2 – RAG Knowledge & Support Agent
Retrieves relevant student-support guidance from the ChromaDB knowledge base and generates personalized academic recommendations using a local Qwen model.

### Agent 3 – Intelligent Intervention Planner
Combines the risk analysis and retrieved recommendations to generate a structured faculty intervention plan with measurable progress indicators and follow-up suggestions.

## 🛠️ Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| Frontend | Streamlit |
| Machine Learning | Scikit-learn |
| AI Language Model | Ollama – Qwen 2.5 3B |
| Embeddings | Nomic Embed Text |
| Vector Database | ChromaDB |
| Database | SQLite |
| Data Processing | Pandas, NumPy |
| Visualization | Plotly |
| Model Storage | Joblib |

## 📂 Project Structure

```text
AI_DROPOUT_SYSTEM/
│
├── app.py
├── database.py
├── generate_data.py
├── predict.py
├── preprocess.py
├── recommendations.py
├── train_model.py
├── ollama_explainer.py
├── requirements.txt
│
├── data/
│   └── student_data.csv
│
├── models/
│   └── dropout_model.pkl
│
├── knowledge_base/
│   └── student_support.txt
│
├── multi_agent/
│   ├── coordinator.py
│   ├── risk_agent.py
│   ├── rag_agent.py
│   ├── intervention_agent.py
│   ├── vector_store.py
│   └── build_knowledge.py
│
└── .gitignore
```

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/chandugowda0017/StudentGuard-AI.git
cd StudentGuard-AI
```

### 2. Create a virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Install and start Ollama

Download Ollama from:

https://ollama.com/

Pull the required models:

```bash
ollama pull qwen2.5:3b
ollama pull nomic-embed-text
```

Ensure the Ollama service is running.

### 5. Build the knowledge base

```bash
python -m multi_agent.build_knowledge
```

### 6. Run the application

```bash
python -m streamlit run app.py
```

Open the local application at:

http://localhost:8501

## 📊 Academic Indicators Used

The system analyzes academic indicators such as:

- Attendance
- Internal marks
- CGPA
- Backlogs
- Assignment completion
- Lab performance
- Previous semester SGPA
- LMS activity

## 🎯 Project Objective

The primary objective of StudentGuard AI is to support early identification of academic difficulties and enable faculty to take proactive, personalized intervention measures.

The platform aims to transform traditional student monitoring into an intelligent, data-driven academic support process.

## ⚠️ Important Note

The included dataset uses simulated demonstration labels. Model predictions are not validated real-world dropout probabilities and should not be treated as confirmed outcomes.

The knowledge base contains general demonstration guidance rather than verified institutional policies. All intervention plans require faculty review and approval.

## 👩‍💻 Author

**Chandana M**

GitHub: https://github.com/chandugowda0017

---

*StudentGuard AI – Predict Early. Support Personally. Empower Students.*
