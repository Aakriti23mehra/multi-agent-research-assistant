
# 🔬 Multi-Agent Academic Research Assistant

An AI-powered academic research assistant built using **CrewAI**, **NVIDIA NIM**, and **Streamlit**.

The application uses a team of four specialized AI agents to plan research, discover academic papers, generate structured technical reports, and review the final output.

It focuses on recent academic research, technical findings, quantitative metrics, and deployment-oriented insights.

---

## 🤖 AI Agents & Model

The system uses four specialized agents working together in a sequential workflow.

### 1. 🎯 Planner Agent
- Analyzes the research topic.
- Creates a technical research roadmap.
- Defines research objectives, evaluation criteria, and relevant metrics.

### 2. 🔍 Researcher Agent
- Searches academic databases for relevant research papers.
- Collects paper titles, authors, publication years, abstracts, and URLs.
- Filters and organizes research results.
- Uses multiple academic sources and fallback search tools.

### 3. ✍️ Writer Agent
- Uses the collected research findings.
- Generates a structured technical research report.
- Organizes findings, comparisons, technical insights, and references.

### 4. 🧐 Reviewer Agent
- Reviews the generated report.
- Checks report structure, citations, and formatting.
- Produces the final research report.

### 🧠 LLM Configuration

**Provider:** NVIDIA NIM  
**Model:** NVIDIA Nemotron 3.5 Lightning 30B A3B  
**Framework:** CrewAI

The same NVIDIA model is used by all four agents.

---

## 🔎 Academic Research Sources

The Researcher Agent uses the following sources:

| Source | Purpose |
|---|---|
| arXiv | Academic preprints |
| OpenAlex | Academic papers and publication metadata |
| DOAJ | Open-access journal research |
| Semantic Scholar | Additional academic paper search (optional API key) |
| Serper | Last-resort web search |

### Research Workflow

- arXiv and OpenAlex are the primary research sources.
- DOAJ is used as a backup source.
- Semantic Scholar can provide additional results when its API key is configured.
- Serper web search is used as a last resort.
- Academic paper information is collected and organized before report generation.

---

## ⚙️ Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Multi-Agent Framework | CrewAI |
| LLM Provider | NVIDIA NIM |
| LLM Model | Nemotron 3.5 Lightning 30B A3B |
| Frontend | Streamlit |
| Academic APIs | arXiv, OpenAlex, DOAJ, Semantic Scholar |
| Web Search | Serper |
| HTTP Requests | Requests |
| Environment Management | Python venv, pip |

---

## 🚀 Project Structure

```text
multi-agent-research-assistant/
│
├── knowledge/
│
├── src/
│   └── multi_agent_research_assistant/
│       ├── config/
│       │   ├── agents.yaml
│       │   └── tasks.yaml
│       │
│       └── crew.py
│
├── app.py
├── requirements.txt
├── pyproject.toml
├── uv.lock
├── .example.env
├── .gitignore
└── README.md
```

---

## 🛠️ Installation & Setup

### Prerequisites

- Python 3.10 or higher and lower than 3.14
- NVIDIA NIM API key
- Git

### 1. Clone the Repository

```bash
git clone https://github.com/Aakriti23mehra/multi-agent-research-assistant.git
```

```bash
cd multi-agent-research-assistant
```

### 2. Create a Virtual Environment

**Windows PowerShell:**

```powershell
python -m venv .venv
```

Activate it:

```powershell
.venv\Scripts\Activate.ps1
```

### 3. Install Dependencies

```powershell
python -m pip install --upgrade pip
```

```powershell
pip install -r requirements.txt
```

### 4. Configure Environment Variables

Create a `.env` file in the project root directory.

Add the following variables:

```env
NVIDIA_NIM_API_KEY=your_nvidia_api_key

# Optional API keys
S2_API_KEY=your_semantic_scholar_api_key
SERPER_API_KEY=your_serper_api_key
```

**Important:** Replace the placeholder values with your actual API keys. Never upload your `.env` file to GitHub.

### 5. Run the Application

```powershell
streamlit run app.py
```

The Streamlit application will open in your browser.

---

## 🔄 Application Workflow

```text
          Research Topic
                 |
                 v
          Planner Agent
                 |
                 v
         Researcher Agent
                 |
        Academic Paper Search
                 |
                 v
           Writer Agent
                 |
          Report Generation
                 |
                 v
          Reviewer Agent
                 |
                 v
          Final Research Report
```

---

## 📄 Output

The application generates a structured academic research report containing:

- Research overview
- Relevant academic papers
- Paper titles and publication details
- Technical findings
- Research comparisons
- Quantitative insights where available
- References and source URLs

The final report can be viewed in the Streamlit interface and downloaded as a Markdown file.

---

## 🎥 Demo

**Project Demonstration Video:**

[Watch the Demo](https://drive.google.com/file/d/1ZkaS9_WxvelFx0TPR1Fuo-4nQQ-tmF0i/view?usp=sharing)

---

## 🔐 Environment Variables

| Variable | Required | Purpose |
|---|---|---|
| NVIDIA_NIM_API_KEY | Yes | NVIDIA NIM model access |
| S2_API_KEY | No | Semantic Scholar API access |
| SERPER_API_KEY | No | Last-resort web search |

---

## 👩‍💻 Author

**Aakriti Mehra**

GitHub: [@Aakriti23mehra](https://github.com/Aakriti23mehra)

---

## ⭐ Acknowledgements

- [CrewAI](https://www.crewai.com/)
- [NVIDIA NIM](https://build.nvidia.com/)
- [arXiv](https://arxiv.org/)
- [OpenAlex](https://openalex.org/)
- [DOAJ](https://doaj.org/)
- [Streamlit](https://streamlit.io/)

---

**Built with Python, CrewAI, and NVIDIA Nemotron.**
