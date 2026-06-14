"""
╔══════════════════════════════════════════════════════════════════════════════╗
║          AI Agents avec LangGraph — Masterclass Prof. Mohamed Youssfi      ║
║                           IBDCC · ENSET · 2024-2025                        ║
╠══════════════════════════════════════════════════════════════════════════════╣
║  Ce script reproduit fidèlement la progression pédagogique de la           ║
║  masterclass "AI Agents avec LangGraph - Part 1".                          ║
║                                                                            ║
║  Philosophie de conception :                                               ║
║  ─────────────────────────                                                 ║
║  On ne cache RIEN derrière des composants « boîte noire » (comme           ║
║  ToolNode). Chaque mécanique — état, nœuds, routage conditionnel —         ║
║  est construite à la main pour que l'étudiant comprenne exactement          ║
║  comment les données se propagent dans le graphe.                          ║
║                                                                            ║
║  Progression :                                                             ║
║    PHASE 1 → Déclaration explicite du GraphState (TypedDict)               ║
║    PHASE 2 → Nœuds isolés = fonctions Python pures (POJO)                 ║
║    PHASE 3 → Topologie du StateGraph + routage conditionnel                ║
║    PHASE 4 → Compilation, exécution et monitoring console                  ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

# ─────────────────────────────────────────────────────────────────────────────
#  IMPORTS
# ─────────────────────────────────────────────────────────────────────────────
#  On importe exactement ce dont on a besoin, rien de plus.
#
#  • typing          → TypedDict pour typer l'état, Annotated pour le reducer
#  • langchain_core  → BaseMessage, HumanMessage, AIMessage, SystemMessage
#  • langchain_nvidia→ ChatNVIDIA (équivalent de ChatOpenAI pour NVIDIA NIM)
#  • langgraph.graph → StateGraph, START, END + le reducer add_messages
#  • dotenv          → charger la clé API depuis .env

from typing import TypedDict, Annotated
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, SystemMessage
from langchain_nvidia_ai_endpoints import ChatNVIDIA
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from dotenv import load_dotenv
import os

# Charger les variables d'environnement (.env contient NVIDIA_API_KEY)
load_dotenv()


# ═════════════════════════════════════════════════════════════════════════════
#  PHASE 1 : DÉCLARATION EXPLICITE DU GRAPH STATE
# ═════════════════════════════════════════════════════════════════════════════
#
#  POURQUOI ?
#  ──────────
#  Dans la plupart des tutoriels, l'état ne contient qu'une liste de messages.
#  C'est insuffisant pour comprendre la mécanique de LangGraph.
#
#  Prof. Youssfi insiste sur un état STRUCTURÉ et EXPLICITE :
#    → On voit clairement quelles données traversent le graphe
#    → On peut tracer la transformation de l'état à chaque nœud
#    → On comprend que chaque nœud ne modifie que les clés qu'il retourne
#
#  Le TypedDict agit comme un "contrat de données" entre les nœuds.
#  Chaque clé a une responsabilité précise :
#
#    input_query    → La requête originale de l'utilisateur (immuable)
#    messages       → L'historique conversationnel (avec reducer add_messages)
#    current_action → Le "signal de routage" : le nœud de raisonnement
#                     écrit ici sa décision ("call_tool" ou "end")
#    final_response → Le résultat final assemblé pour l'utilisateur

class GraphState(TypedDict):
    """
    État explicite du graphe — chaque clé joue un rôle précis.

    C'est la différence fondamentale avec un simple dict :
    on DOCUMENTE et on TYPE la structure des données qui circulent.
    """
    input_query: str                                    # Requête utilisateur originale
    messages: Annotated[list[BaseMessage], add_messages] # Historique (reducer = append)
    current_action: str                                 # Signal de routage du LLM
    final_response: str                                 # Réponse finale pour l'utilisateur


print("=" * 70)
print("  PHASE 1 ✅  GraphState défini avec 4 champs explicites")
print("  → input_query, messages, current_action, final_response")
print("=" * 70)


# ═════════════════════════════════════════════════════════════════════════════
#  PHASE 2 : NŒUDS = FONCTIONS PYTHON PURES (POJO)
# ═════════════════════════════════════════════════════════════════════════════
#
#  POURQUOI des fonctions pures ?
#  ──────────────────────────────
#  • Un nœud n'est PAS une classe magique — c'est une simple fonction.
#  • Elle reçoit l'état complet (GraphState) en entrée.
#  • Elle retourne UNIQUEMENT les clés qu'elle modifie.
#    → LangGraph fusionne automatiquement le retour dans l'état global.
#    → Les clés non retournées restent inchangées.
#
#  C'est le cœur de la philosophie "no black box" de Prof. Youssfi :
#  l'étudiant voit EXACTEMENT ce que chaque nœud lit et écrit.

# ── Initialisation du LLM ────────────────────────────────────────────────────
#  On utilise ChatNVIDIA comme équivalent de ChatOpenAI.
#  Le modèle meta/llama-3.1-70b-instruct est hébergé sur NVIDIA NIM.

llm = ChatNVIDIA(
    model="meta/llama-3.1-70b-instruct",
    nvidia_api_key=os.getenv("NVIDIA_API_KEY"),
    temperature=0.3,  # Température basse pour des réponses déterministes
)


# ── NODE A : Nœud de Raisonnement (Reasoning Node) ──────────────────────────
#
#  Ce nœud est le "cerveau" de l'agent. Il :
#  1. Lit la requête utilisateur depuis l'état
#  2. Appelle le LLM avec un prompt système qui lui demande de DÉCIDER
#  3. Analyse la réponse pour extraire le signal de routage
#  4. Écrit la décision dans current_action ("call_tool" ou "end")
#
#  IMPORTANT : Ce nœud ne fait PAS l'action — il DÉCIDE seulement.
#  C'est la séparation Raisonnement / Action du pattern ReAct.

def reasoning_node(state: GraphState) -> dict:
    """
    🧠 Nœud de raisonnement — Analyse la requête et décide de l'action.

    Entrée : state["input_query"], state["messages"]
    Sortie : met à jour "messages" et "current_action"
    """
    print("\n" + "─" * 60)
    print("  🧠 => Executing LLM Reasoning Node...")
    print("─" * 60)

    user_query = state["input_query"]
    print(f"  📥 Requête reçue : \"{user_query}\"")

    # ── Prompt Système ──
    # On demande au LLM de jouer le rôle d'un routeur intelligent.
    # Il doit répondre avec un préfixe clair : [ACTION: ...] ou [DIRECT: ...]
    system_prompt = SystemMessage(content=(
        "Tu es un assistant intelligent qui analyse les requêtes des utilisateurs.\n\n"
        "Pour chaque requête, tu dois :\n"
        "1. Analyser si la requête nécessite un calcul, une recherche, "
        "ou un appel à un outil externe.\n"
        "2. Si OUI → commence ta réponse par [ACTION: call_tool] "
        "puis explique brièvement pourquoi.\n"
        "3. Si NON → commence ta réponse par [ACTION: end] "
        "puis fournis directement ta réponse.\n\n"
        "Exemples de requêtes nécessitant un outil :\n"
        "  - \"Calcule le budget total\" → [ACTION: call_tool]\n"
        "  - \"Cherche les données de vente\" → [ACTION: call_tool]\n"
        "  - \"Quel est le résultat de 25 * 4 ?\" → [ACTION: call_tool]\n\n"
        "Exemples de requêtes directes :\n"
        "  - \"Explique-moi le machine learning\" → [ACTION: end]\n"
        "  - \"Bonjour, comment vas-tu ?\" → [ACTION: end]\n"
        "  - \"Qu'est-ce que LangGraph ?\" → [ACTION: end]\n"
    ))

    # ── Appel au LLM ──
    human_msg = HumanMessage(content=user_query)
    response = llm.invoke([system_prompt, human_msg])

    print(f"  🤖 Réponse LLM : {response.content[:120]}...")

    # ── Extraction du signal de routage ──
    # On cherche le pattern [ACTION: xxx] dans la réponse du LLM.
    # C'est du parsing EXPLICITE — pas de magie cachée.
    response_text = response.content.lower()

    if "[action: call_tool]" in response_text:
        action = "call_tool"
    elif "[action: end]" in response_text:
        action = "end"
    else:
        # Heuristique de fallback : chercher des mots-clés
        trigger_words = ["calcul", "budget", "total", "cherch", "recherch", "résultat"]
        if any(word in response_text for word in trigger_words):
            action = "call_tool"
        else:
            action = "end"

    print(f"  🎯 Décision de routage : current_action = \"{action}\"")

    # ── Retour ──
    # On ne retourne QUE les clés modifiées.
    # LangGraph fusionne ce dict dans l'état global.
    return {
        "messages": [human_msg, response],  # Le reducer add_messages les ajoute
        "current_action": action,           # Signal pour le routeur conditionnel
    }


# ── NODE B : Nœud d'Action / Outil (Tool Node) ─────────────────────────────
#
#  Ce nœud simule l'exécution d'un outil métier.
#  Dans un vrai système, il appellerait une API, une base de données,
#  ou exécuterait un calcul complexe.
#
#  POURQUOI le construire à la main ?
#  → Pour montrer qu'un "tool" dans LangGraph n'est PAS magique.
#  → C'est juste une fonction Python qui lit l'état et écrit le résultat.
#  → Pas besoin de @tool decorator ni de ToolNode prebuilt.

def tool_execution_node(state: GraphState) -> dict:
    """
    🔧 Nœud d'action — Simule l'exécution d'un outil métier.

    Entrée : state["input_query"]
    Sortie : met à jour "final_response" et "messages"
    """
    print("\n" + "─" * 60)
    print("  🔧 => Executing Tool/Action Node...")
    print("─" * 60)

    user_query = state["input_query"]
    print(f"  📥 Requête à traiter : \"{user_query}\"")

    # ── Simulation de logique métier ──
    # Dans un vrai projet, ici on appellerait :
    #   - Une API de calcul financier
    #   - Un moteur de recherche
    #   - Une base de données
    #   - Un service externe

    print("  ⚙️  Exécution de la logique métier...")
    print("  ⚙️  → Connexion au service de calcul...")
    print("  ⚙️  → Traitement des données...")
    print("  ⚙️  → Agrégation des résultats...")

    # Résultat simulé
    tool_result = (
        "📊 Résultat du calcul :\n"
        "  ┌─────────────────────────────────────┐\n"
        "  │  Budget Q1 :    250,000 MAD         │\n"
        "  │  Budget Q2 :    310,000 MAD         │\n"
        "  │  Budget Q3 :    275,000 MAD         │\n"
        "  │  Budget Q4 :    340,000 MAD         │\n"
        "  ├─────────────────────────────────────┤\n"
        "  │  TOTAL :      1,175,000 MAD         │\n"
        "  │  Croissance :      +12.5%           │\n"
        "  └─────────────────────────────────────┘"
    )

    print(f"  ✅ Outil exécuté avec succès")

    # ── Retour ──
    # On écrit le résultat dans final_response ET dans messages
    return {
        "final_response": tool_result,
        "messages": [AIMessage(content=f"[Résultat de l'outil]\n{tool_result}")],
    }


print("\n" + "=" * 70)
print("  PHASE 2 ✅  Deux nœuds définis comme fonctions Python pures")
print("  → reasoning_node() : décide de l'action (call_tool / end)")
print("  → tool_execution_node() : exécute la logique métier")
print("=" * 70)


# ═════════════════════════════════════════════════════════════════════════════
#  PHASE 3 : TOPOLOGIE DU STATEGRAPH + ROUTAGE CONDITIONNEL
# ═════════════════════════════════════════════════════════════════════════════
#
#  POURQUOI un graphe ?
#  ────────────────────
#  Avec LangChain classique (LCEL), le flux est une chaîne linéaire :
#    prompt → LLM → parser → output
#
#  Avec LangGraph, on passe à une ARCHITECTURE DE GRAPHE :
#    → Les nœuds peuvent s'appeler mutuellement
#    → Le routage est conditionnel (if/else sur l'état)
#    → On peut faire des boucles (ReAct loop)
#    → L'état persiste entre les nœuds
#
#  C'est la transition fondamentale enseignée par Prof. Youssfi :
#  du "chaînage séquentiel" au "graphe d'état orienté".
#
#  Architecture de notre graphe :
#
#    ┌─────────┐      ┌──────────────┐      ┌─────────────┐
#    │  START  │─────►│  reasoning   │─────►│  Routeur ?   │
#    └─────────┘      │   (LLM)      │      └──────┬───────┘
#                     └──────────────┘             │
#                                          ┌───────┴───────┐
#                                          │               │
#                                   "call_tool"          "end"
#                                          │               │
#                                          ▼               ▼
#                                   ┌─────────────┐  ┌─────────┐
#                                   │    tool      │  │   END   │
#                                   │  (action)    │  └─────────┘
#                                   └──────┬──────┘
#                                          │
#                                          ▼
#                                   ┌─────────┐
#                                   │   END   │
#                                   └─────────┘


# ── Fonction de routage conditionnel ─────────────────────────────────────────
#
#  Cette fonction est le CŒUR du contrôle de flux.
#  Elle lit le signal current_action posé par le reasoning_node
#  et retourne une CHAÎNE qui correspond à une clé du mapping.
#
#  C'est exactement comme un switch/case basé sur l'état.
#  Pas de magie — juste un if/else explicite.

def router_decision_function(state: GraphState) -> str:
    """
    🔀 Fonction de routage — lit current_action et décide du prochain nœud.

    Retourne :
      "goToTool" → si l'action est "call_tool"
      "goToEnd"  → si l'action est "end" ou toute autre valeur
    """
    action = state["current_action"]

    print(f"\n  🔀 Routeur conditionnel : current_action = \"{action}\"")

    if action == "call_tool":
        print("  🔀 → Routage vers : tool_execution_node (goToTool)")
        return "goToTool"
    else:
        print("  🔀 → Routage vers : END (goToEnd)")
        return "goToEnd"


# ── Construction du StateGraph ───────────────────────────────────────────────

# 1. Instancier le graphe avec notre GraphState comme schéma d'état
workflow = StateGraph(GraphState)

# 2. Enregistrer les nœuds — chaque nœud a un nom unique (str) et une fonction
workflow.add_node("reasoning", reasoning_node)       # Node A : raisonnement LLM
workflow.add_node("tool",      tool_execution_node)  # Node B : exécution outil

# 3. Définir le point d'entrée : START → reasoning
#    Quand le graphe démarre, il va toujours au nœud de raisonnement d'abord
workflow.add_edge(START, "reasoning")

# 4. Arêtes conditionnelles : reasoning → (routeur) → tool OU END
#    Le dictionnaire mappe les chaînes retournées par router_decision_function
#    vers les noms des nœuds cibles :
#      "goToTool" → nœud "tool"
#      "goToEnd"  → nœud END (fin du graphe)
workflow.add_conditional_edges(
    "reasoning",                # Depuis ce nœud...
    router_decision_function,   # ...appeler cette fonction de routage...
    {                           # ...et mapper les résultats :
        "goToTool": "tool",     #   "goToTool" → aller au nœud "tool"
        "goToEnd": END,         #   "goToEnd"  → terminer le graphe
    },
)

# 5. Arête de sortie du tool : tool → END
#    Après exécution de l'outil, le graphe se termine gracieusement
workflow.add_edge("tool", END)

# 6. Compiler le graphe — le rend exécutable
#    C'est l'équivalent de "build" dans un pipeline CI/CD :
#    on vérifie la topologie et on fige l'architecture
app = workflow.compile()


print("\n" + "=" * 70)
print("  PHASE 3 ✅  StateGraph construit et compilé")
print("  → Nœuds : reasoning, tool")
print("  → Routage : reasoning →(conditionnel)→ tool OU END")
print("  → Sortie : tool → END")
print("=" * 70)

# ── Visualisation du graphe ──────────────────────────────────────────────────
print("\n📊 Diagramme Mermaid du graphe :")
print("─" * 40)
print(app.get_graph().draw_mermaid())

print("\n📊 Diagramme ASCII du graphe :")
print("─" * 40)
try:
    app.get_graph().print_ascii()
except ImportError:
    print("  (installer grandalf pour le rendu ASCII : pip install grandalf)")


# ═════════════════════════════════════════════════════════════════════════════
#  PHASE 4 : EXÉCUTION ET MONITORING CONSOLE
# ═════════════════════════════════════════════════════════════════════════════
#
#  POURQUOI cette phase ?
#  ──────────────────────
#  Prof. Youssfi insiste sur la TRAÇABILITÉ :
#  on doit pouvoir suivre, dans la console, exactement :
#    1. Quel nœud s'exécute
#    2. Quelle décision est prise
#    3. Comment l'état évolue d'une étape à l'autre
#
#  C'est ce qui différencie un "hello world" d'une architecture
#  de production : on monitore chaque étape.

def run_agent_workflow(query: str) -> dict:
    """
    🚀 Lance le workflow complet avec une requête utilisateur.

    Crée le payload initial, exécute le graphe compilé,
    et affiche le résultat final avec traçabilité complète.
    """
    print("\n")
    print("╔" + "═" * 68 + "╗")
    print("║  🚀 LANCEMENT DU WORKFLOW AGENT                                    ║")
    print("╠" + "═" * 68 + "╣")
    print(f"║  Requête : {query[:55]:<55} ║")
    print("╚" + "═" * 68 + "╝")

    # ── Payload initial ──
    # C'est le dictionnaire d'entrée qui initialise l'état du graphe.
    # Chaque clé correspond à un champ du GraphState.
    initial_state = {
        "input_query": query,
        "messages": [],
        "current_action": "",
        "final_response": "",
    }

    print(f"\n  📋 État initial :")
    print(f"     input_query    = \"{query}\"")
    print(f"     messages       = [] (vide)")
    print(f"     current_action = \"\" (non défini)")
    print(f"     final_response = \"\" (vide)")

    # ── Exécution du graphe ──
    # app.invoke() fait traverser le payload à travers tous les nœuds
    # selon la topologie définie en Phase 3.
    final_state = app.invoke(initial_state)

    # ── Affichage du résultat final ──
    print("\n")
    print("╔" + "═" * 68 + "╗")
    print("║  📊 ÉTAT FINAL DU GRAPHE                                           ║")
    print("╚" + "═" * 68 + "╝")

    print(f"\n  📥 input_query    = \"{final_state['input_query']}\"")
    print(f"  🎯 current_action = \"{final_state['current_action']}\"")
    print(f"  💬 messages       = [{len(final_state['messages'])} message(s)]")

    for i, msg in enumerate(final_state["messages"]):
        role = msg.__class__.__name__
        content_preview = msg.content[:80].replace("\n", " ")
        print(f"     [{i}] {role}: {content_preview}...")

    print(f"\n  ✅ final_response :")
    if final_state["final_response"]:
        for line in final_state["final_response"].split("\n"):
            print(f"     {line}")
    else:
        # Si current_action = "end", la réponse est dans le dernier message
        last_msg = final_state["messages"][-1].content
        print(f"     (Réponse directe du LLM)")
        for line in last_msg.split("\n")[:10]:
            print(f"     {line}")

    return final_state


# ═════════════════════════════════════════════════════════════════════════════
#  EXÉCUTION — Deux scénarios de test
# ═════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":

    # ── Test 1 : Requête nécessitant un outil (routage → tool → END) ──
    print("\n" + "█" * 70)
    print("  TEST 1 : Requête avec appel d'outil")
    print("  Chemin attendu : START → reasoning → tool → END")
    print("█" * 70)

    result_1 = run_agent_workflow(
        "Please calculate the total budget projections."
    )

    # ── Test 2 : Requête directe (routage → END, sans outil) ──
    print("\n\n" + "█" * 70)
    print("  TEST 2 : Requête directe (pas d'outil)")
    print("  Chemin attendu : START → reasoning → END")
    print("█" * 70)

    result_2 = run_agent_workflow(
        "Expliquez-moi ce qu'est LangGraph en 3 phrases."
    )

    # ── Résumé final ──
    print("\n\n" + "=" * 70)
    print("  📋 RÉSUMÉ DE L'EXÉCUTION")
    print("=" * 70)
    print(f"  Test 1 → current_action = \"{result_1['current_action']}\"")
    print(f"           Route empruntée : reasoning → {'tool → END' if result_1['current_action'] == 'call_tool' else 'END'}")
    print(f"  Test 2 → current_action = \"{result_2['current_action']}\"")
    print(f"           Route empruntée : reasoning → {'tool → END' if result_2['current_action'] == 'call_tool' else 'END'}")
    print("=" * 70)
    print("  ✅ Masterclass terminée — Architecture LangGraph maîtrisée !")
    print("=" * 70)
