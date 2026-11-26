✅ VERIFIED TECH REPORT

# Multi-Agent Systems in AI: A Technical Report

## 1. Introduction

Multi-agent systems (MAS) have become a central paradigm in artificial intelligence, enabling distributed problem-solving and collaborative decision-making across diverse domains. Recent research demonstrates that MAS can leverage the strengths of individual agents to achieve performance unattainable by single systems. This report surveys four representative 2025 papers that advance MAS methodologies, focusing on transformer architectures, context engineering, principle-based prompting, and security applications.

## 2. Survey of Individual Papers

### AOAD-MAT: Transformer-based multi-agent deep reinforcement learning model considering agents' order of action decisions
Takayama and Fujita (2025) propose AOAD-MAT, a transformer-based MARL model that incorporates agents' action-decision order. The model aims to improve cooperative learning efficiency by dynamically adjusting the sequence in which agents make decisions. The experimental results demonstrate that AOAD-MAT outperforms existing MAT and other baseline models, validating the effectiveness of order adjustment in multi-agent reinforcement learning.

### Context Engineering for Multi-Agent LLM Code Assistants Using Elicit, NotebookLM, ChatGPT, and Claude Code
Haseeb (2025) presents a context engineering workflow designed for multi-agent LLM code assistants. The approach combines an Intent Translator (GPT-5), Elicit-powered semantic literature retrieval, NotebookLM-based document synthesis, and a Claude Code multi-agent system for code generation and validation. The study discusses implications for deploying LLM-based coding assistants in production, offering lessons learned regarding context management and future research directions.

### Don't Just Demo, Teach Me the Principles: A Principle-Based Multi-Agent Prompting Strategy for Text Classification
Wei, Dimitriadis, Xu, and Shen (2025) introduce PRINCIPLE-BASED PROMPTING, a multi-agent strategy for text classification. The method involves multiple LLM agents independently generating candidate principles from demonstration samples, consolidating these principles via a finalizer agent, and subsequently deploying them to a classifier agent. Ablation studies indicate that label information and the multi-agent cooperative framework are critical for generating high-quality principles that facilitate downstream classification tasks.

### PhishDebate: An LLM-Based Multi-Agent Framework for Phishing Website Detection
Li, Manickam, Chong, and Karuppayah (2025) describe PhishDebate, an LLM-based multi-agent framework for detecting phishing websites. The framework addresses the limitations of single-agent classification, which is prone to hallucination and lacks interpretability. PhishDebate employs a modular design enabling agent-level configurability, facilitating adaptation to varying resource and application requirements and supporting scalability to high-velocity, large-scale security data environments.

## 3. Comparative Analysis

Across the surveyed papers, a common theme is the utilization of multiple agents—whether reinforcement learning agents, LLM-based collaborators, or specialized classifiers—to address complex tasks. AOAD-MAT focuses on optimizing decision-order within a MARL framework to enhance cooperative learning. The context engineering paper by Haseeb outlines a practical workflow for integrating multiple AI components to extend LLM capabilities in software engineering. Wei et al. demonstrate a prompting strategy that leverages multi-agent cooperation to improve text classification performance. Meanwhile, PhishDebate presents a framework specifically designed to improve the robustness and interpretability of phishing detection through multi-agent debate.

## 4. Deployment Recommendations

Based on the reviewed literature, the following deployment considerations are recommended:

*   **For MARL implementations (Takayama & Fujita, 2025):** If the application requires cooperative decision-making among learning agents, incorporating an action-decision order adjustment mechanism, as demonstrated in AOAD-MAT, may improve learning efficiency and final performance. Deployment should include mechanisms for dynamically reordering agent actions based on the specific task dynamics.
*   **For LLM code assistants (Haseeb, 2025):** The context engineering workflow provides a structured approach to mitigate context limitations in multi-file projects. Deployment should integrate the proposed components—Intent Translator, semantic retrieval, document synthesis, and the multi-agent code generation system—to manage context effectively and validate generated code.
*   **For text classification tasks (Wei et al., 2025):** The PRINCIPLE-BASED PROMPTING strategy offers a method to improve classification quality when demonstration samples are available. Deployment is recommended for scenarios where generating high-quality, label-informed principles is beneficial, though the reliance on demonstration samples should be verified for the specific use case.
*   **For phishing detection systems (Li et al., 2025):** The PhishDebate framework's modular design allows for configurability and scalability. Deployment should consider the agent-level configurability features to adapt the system to specific resource constraints and security data velocities.

## 5. Conclusions

This report surveyed four 2025 papers on multi-agent systems in AI. The studies collectively highlight the versatility of MAS approaches, ranging from optimizing decision-order in reinforcement learning to enhancing LLM capabilities through context engineering and prompting strategies. Each paper provides specific contributions and experimental or analytical findings that advance the understanding and application of multi-agent methodologies.

## References

Haseeb, M. (2025). Context Engineering for Multi-Agent LLM Code Assistants Using Elicit, NotebookLM, ChatGPT, and Claude Code. *arXiv preprint*. http://arxiv.org/abs/2508.08322v1

Li, W., Manickam, S., Chong, Y.-w., & Karuppayah, S. (2025). PhishDebate: An LLM-Based Multi-Agent Framework for Phishing Website Detection. *arXiv preprint*. http://arxiv.org/abs/2506.15656v2

Takayama, S., & Fujita, K. (2025). AOAD-MAT: Transformer-based multi-agent deep reinforcement learning model considering agents' order of action decisions. *arXiv preprint*. http://arxiv.org/abs/2510.13343v1

Wei, P., Dimitriadis, D., Xu, Y., & Shen, M. (2025). Don't Just Demo, Teach Me the Principles: A Principle-Based Multi-Agent Prompting Strategy for Text Classification. *arXiv preprint*. http://arxiv.org/abs/2502.07165v1