# 🎯 TalentGPT — AI Job Application Intelligence System

A real-world multi-agent AI tool that analyzes your resume against a job
description, researches the company, and coaches you for the interview —
all in under 90 seconds.

---

## ▶ How to Run (VS Code or Terminal)

**1. Install dependencies**
```bash
pip install -r requirements.txt
```

**2. Add your API key**

Rename `.env.example` to `.env` and paste your key:
```
ANTHROPIC_API_KEY=sk-ant-your-key-here
```
Get your key → https://console.anthropic.com

**3. Run the app**
```bash
streamlit run app.py
```

Opens at → http://localhost:8501

---

## 🤖 What It Does

| Agent | Job |
|---|---|
| Agent 1 — Gap Analyzer | Match score, ATS keywords, tailored bullets |
| Agent 2 — Company Intel | Culture, salary, tech stack, risks |
| Agent 3 — Interview Coach | Questions, pitch, do/don't coaching |
| Agent 4 — Memory Q&A | Context-aware follow-up answers |

---

## 🗂 File Structure

```
jobiq/
├── app.py            ← entire app (single file)
├── requirements.txt  ← dependencies
├── .env              ← your API key (create this)
├── .env.example      ← template
├── .gitignore        ← keeps .env out of git
└── README.md
```

---

## 🔑 Requirements

- Python 3.9+
- Anthropic API key (https://console.anthropic.com)
- Internet connection

## 📄 License
MIT
