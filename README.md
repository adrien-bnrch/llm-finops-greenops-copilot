# ⚡ LLM FinOps & GreenOps Copilot

> **Outil d'aide à la décision bout-en-bout** permettant aux équipes techniques et métiers d'arbitrer entre **qualité cognitive**, **coût d'infrastructure cloud** et **empreinte carbone** avant le déploiement en production d'un LLM.

🔗 **Démo interactive en ligne :** [Accéder à l'application sur Hugging Face Spaces](https://huggingface.co/spaces/adrien-bnrch/llm-finops-greenops-copilot)

---

## 🎯 Problème métier résolu

Lorsqu'une entreprise déploie un cas d'usage d'IA générative en production (support client, extraction documentaire, synthèse), le choix de l'architecture repose souvent sur des intuitions :
- *Faut-il appeler une API propriétaire (pay-per-token) ou héberger un modèle open-source sur une instance dédiée ?*
- *À partir de quel volume quotidien de requêtes l'auto-hébergement devient-il rentable (point mort / break-even) ?*
- *Quel est l'impact réel en $\text{kg CO}_2\text{eq}$ selon la taille du modèle, le matériel (CPU vs GPU) et le mix électrique de la région cloud (ex. Paris vs Francfort vs Virginie) ?*

**LLM FinOps & GreenOps Copilot** croise des benchmarks publics, des tarifs d'infrastructure cloud, des facteurs d'intensité carbone par réseau électrique et des **mesures télémétriques empiriques** pour recommander l'architecture optimale et générer une **note de cadrage technique (ADR)** exportable.

---

## 🏗️ Architecture technique

```mermaid
flowchart LR
    A[Hugging Face Hub<br/>Open LLM Leaderboard] --> D[(DuckDB<br/>Analytical Warehouse)]
    B[CodeCarbon Telemetry<br/>Mesures empiriques CPU/GPU] --> D
    C[Référentiels Cloud & Réseau<br/>Tarifs GPU + gCO2/kWh] --> D
    D --> E[Vue SQL Analytique<br/>v_model_unit_economics]
    E --> F[Moteur Python FinOps/GreenOps<br/>ROI, Break-even, Capacité]
    F --> G[Interface Streamlit + Plotly<br/>Frontière de Pareto & Export ADR]