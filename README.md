# 🤖 AI Agents avec LangGraph - IBDCC ENSET

> Projet tutoriel sur la création d'agents IA avec **LangGraph**, réalisé dans le cadre du programme **IBDCC** à l'**ENSET Mohammedia**, basé sur le tutoriel du **Prof. Mohamed Youssfi**.

Ce projet explore les concepts fondamentaux de LangGraph pour construire des agents IA intelligents, allant des graphes simples aux workflows multi-agents complexes. Tous les exemples utilisent **NVIDIA AI Endpoints** avec le modèle `meta/llama-3.1-70b-instruct` comme LLM.

---

## 📋 Prérequis

- **Python 3.10+** installé sur votre machine
- **Clé API NVIDIA** — Obtenez-la gratuitement sur [build.nvidia.com](https://build.nvidia.com)
- **Git** (optionnel, pour cloner le dépôt)

---

## 🚀 Installation

### 1. Cloner le projet

```bash
git clone <url-du-repo>
cd langraph-ibdcc
```

### 2. Créer un environnement virtuel

```bash
python -m venv venv

# Activation sur Windows
venv\Scripts\activate

# Activation sur macOS/Linux
source venv/bin/activate
```

### 3. Installer les dépendances

```bash
pip install -r requirements.txt
```

### 4. Configurer les variables d'environnement

Modifiez le fichier `.env` à la racine du projet et remplacez la valeur par votre clé API NVIDIA :

```env
NVIDIA_API_KEY=nvapi-xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
```

---

## 📁 Structure du Projet

```
langraph-ibdcc/
├── .env                          # Variables d'environnement (clé API NVIDIA)
├── requirements.txt              # Dépendances Python
├── README.md                     # Documentation du projet
├── 01_basic_graph.py             # Fondamentaux de StateGraph
├── 02_chatbot_with_memory.py     # Chatbot interactif avec mémoire
├── 03_agent_with_tools.py        # Agent avec appel d'outils (ReAct)
├── 04_custom_tools.py            # Outils personnalisés avancés
├── 05_conditional_edges.py       # Routage conditionnel et branchement
└── 06_multi_agent_workflow.py    # Workflow multi-agents avec superviseur
```

### Description des Scripts

| Script | Description |
|--------|-------------|
| **`01_basic_graph.py`** | Introduction aux fondamentaux de **StateGraph** — création de nœuds, d'arêtes et exécution d'un graphe simple. |
| **`02_chatbot_with_memory.py`** | Chatbot interactif avec **mémoire de conversation** utilisant un checkpointer pour maintenir le contexte entre les messages. |
| **`03_agent_with_tools.py`** | Agent intelligent utilisant le pattern **ReAct** (Reasoning + Acting) avec appel d'outils automatique via `ToolNode`. |
| **`04_custom_tools.py`** | Création d'**outils personnalisés avancés** avec le décorateur `@tool` — recherche web, calculs, accès à des APIs externes. |
| **`05_conditional_edges.py`** | Implémentation du **routage conditionnel** avec des arêtes conditionnelles pour créer des flux de décision dynamiques. |
| **`06_multi_agent_workflow.py`** | Architecture **multi-agents** avec un superviseur qui orchestre plusieurs agents spécialisés pour accomplir des tâches complexes. |

---

## ▶️ Exécution

Chaque script est autonome et peut être exécuté indépendamment. Assurez-vous d'avoir activé votre environnement virtuel et configuré votre clé API.

```bash
# Script 1 : Fondamentaux de StateGraph
python 01_basic_graph.py

# Script 2 : Chatbot avec mémoire
python 02_chatbot_with_memory.py

# Script 3 : Agent avec outils (ReAct)
python 03_agent_with_tools.py

# Script 4 : Outils personnalisés
python 04_custom_tools.py

# Script 5 : Arêtes conditionnelles
python 05_conditional_edges.py

# Script 6 : Workflow multi-agents
python 06_multi_agent_workflow.py
```

---

## 🧠 Concepts Clés Couverts

### State (État)
L'état est la structure de données partagée entre tous les nœuds du graphe. Il est défini avec `TypedDict` et représente la mémoire du graphe à chaque étape.

### Nodes (Nœuds)
Les nœuds sont des fonctions Python qui effectuent des opérations sur l'état. Chaque nœud reçoit l'état actuel et retourne les modifications à appliquer.

### Edges (Arêtes)
Les arêtes définissent le flux d'exécution entre les nœuds. Elles déterminent l'ordre dans lequel les nœuds sont exécutés.

### Reducers (Réducteurs)
Les réducteurs définissent comment les mises à jour de l'état sont combinées, notamment avec `Annotated[list, operator.add]` pour accumuler les messages.

### Tools (Outils)
Les outils sont des fonctions que l'agent peut appeler pour interagir avec le monde extérieur — recherche web, calculs, appels API, etc.

### Conditional Edges (Arêtes Conditionnelles)
Les arêtes conditionnelles permettent un routage dynamique basé sur l'état actuel du graphe, créant des flux de décision complexes et intelligents.

---

## 📚 Ressources

- [Documentation LangGraph](https://langchain-ai.github.io/langgraph/)
- [LangChain NVIDIA AI Endpoints](https://python.langchain.com/docs/integrations/chat/nvidia_ai_endpoints/)
- [NVIDIA Build](https://build.nvidia.com)
- [Tutoriel Prof. Mohamed Youssfi](https://www.youtube.com/@mohamedYoworker)

---

## 👨‍🏫 Crédits

- **Prof. Mohamed Youssfi** — ENSET Mohammedia
- Programme **IBDCC** (Ingénierie Big Data et Cloud Computing)

---

*Projet réalisé dans le cadre du module Agentic AI — ENSET Mohammedia*
