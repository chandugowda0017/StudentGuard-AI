
from multi_agent.risk_agent import run_risk_agent
from multi_agent.rag_agent import run_rag_agent
from multi_agent.intervention_agent import run_intervention_agent


def run_multi_agent_system(student):

    print("\n[AGENT 1] Student Risk Intelligence")

    risk_result = run_risk_agent(student)

    print("[AGENT 1] Risk analysis completed.")

    print("\n[AGENT 2] RAG Knowledge Retrieval")

    rag_result = run_rag_agent(student, risk_result)

    print("[AGENT 2] Evidence-based recommendations generated.")

    print("\n[AGENT 3] Intervention Planning")

    intervention_plan = run_intervention_agent(
        student,
        risk_result,
        rag_result
    )

    print("[AGENT 3] Support plan completed.")

    return {
        "risk_analysis": risk_result,
        "support_plan": rag_result["answer"],
        "sources": rag_result["sources"],
        "retrieved_docs": rag_result["retrieved_docs"],
        "intervention_plan": intervention_plan
    }
