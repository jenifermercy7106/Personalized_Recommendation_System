"""
agent.py
--------
Day 9 Deliverable: Autonomous Shopping/Discovery Agent.

Implements the classic agentic loop — Perceive → Reason → Plan → Act —
over customer behavior data, tool-calling into the Day 1-8 components
(purchase-intent model, recommenders, RAG assistant). This is a
deterministic, rule-based orchestrator (no external LLM/API key
required), so it's fully testable offline; swap `reason()` for an LLM
call to add open-ended planning if you have API access.

Safety: every autonomous action is logged and require_human_approval()
gates any action above a configurable risk threshold (e.g., large
discount offers), per PS-027's Agentic AI safety requirement
("human-in-the-loop integration").
"""
import json
import datetime
import pandas as pd


class ShoppingAgent:
    def __init__(self, customer_features: pd.DataFrame, products: pd.DataFrame, rag=None, purchase_model=None):
        self.customer_features = customer_features
        self.products = products
        self.rag = rag
        self.purchase_model = purchase_model
        self.action_log = []

    # ---------------- PERCEPTION ----------------
    def perceive(self, customer_id):
        row = self.customer_features[self.customer_features["customer_id"] == customer_id]
        if row.empty:
            return None
        return row.iloc[0].to_dict()

    # ---------------- REASONING ----------------
    def reason(self, profile):
        """Rule-based reasoning over RFM profile to classify intent/risk."""
        if profile["recency_days"] > 60 and profile["frequency"] > 3:
            return "at_risk_valuable_customer"
        if profile["recency_days"] <= 7 and profile["frequency"] >= 5:
            return "highly_engaged_customer"
        if profile["monetary"] > self.customer_features["monetary"].quantile(0.8):
            return "high_value_customer"
        return "standard_customer"

    # ---------------- PLANNING ----------------
    def plan(self, intent, profile):
        plans = {
            "at_risk_valuable_customer": {
                "action": "send_winback_offer",
                "risk_level": "high",
                "detail": "Customer highly engaged historically but inactive recently — recommend a personalized discount + top category recs.",
            },
            "highly_engaged_customer": {
                "action": "recommend_new_arrivals",
                "risk_level": "low",
                "detail": "Customer is actively shopping — surface fresh recommendations to sustain engagement.",
            },
            "high_value_customer": {
                "action": "offer_loyalty_perks",
                "risk_level": "medium",
                "detail": "High lifetime value — offer early access / loyalty perks rather than generic discounts.",
            },
            "standard_customer": {
                "action": "recommend_popular_items",
                "risk_level": "low",
                "detail": "Default: recommend popular / trending items in favorite category.",
            },
        }
        return plans[intent]

    # ---------------- SAFETY GATE ----------------
    def require_human_approval(self, plan):
        """Human-in-the-loop gate: high-risk actions (e.g. win-back discounts) are
        flagged for human review rather than executed autonomously."""
        return plan["risk_level"] == "high"

    # ---------------- ACTION ----------------
    def act(self, customer_id, profile, plan):
        entry = {
            "timestamp": datetime.datetime.now().isoformat(),
            "customer_id": customer_id,
            "action": plan["action"],
            "detail": plan["detail"],
            "risk_level": plan["risk_level"],
            "status": None,
        }
        if self.require_human_approval(plan):
            entry["status"] = "PENDING_HUMAN_APPROVAL"
        else:
            recs = self._get_recommendations(customer_id, profile)
            entry["status"] = "EXECUTED"
            entry["recommendations"] = recs
        self.action_log.append(entry)
        return entry

    def _get_recommendations(self, customer_id, profile, top_n=3):
        favorite_category = profile.get("favorite_category")
        if favorite_category:
            candidates = self.products[self.products["category"] == favorite_category]
        else:
            candidates = self.products
        top = candidates.sort_values("avg_rating", ascending=False).head(top_n)
        return top[["product_id", "product_name", "avg_rating"]].to_dict("records")

    # ---------------- FULL LOOP ----------------
    def run(self, customer_id):
        profile = self.perceive(customer_id)
        if profile is None:
            return {"error": f"No profile found for customer {customer_id}"}
        intent = self.reason(profile)
        plan = self.plan(intent, profile)
        result = self.act(customer_id, profile, plan)
        return {"customer_id": customer_id, "intent": intent, "plan": plan, "result": result}

    def export_log(self, path):
        with open(path, "w") as f:
            json.dump(self.action_log, f, indent=2, default=str)
