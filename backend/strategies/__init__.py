from . import custom, hybrid, langchain, page_index

STRATEGIES = {
    custom.ID: custom,
    langchain.ID: langchain,
    page_index.ID: page_index,
    hybrid.ID: hybrid,
}


def get_strategy(strategy_id: str):
    strategy = STRATEGIES.get(strategy_id)
    if strategy is None:
        valid = ", ".join(STRATEGIES)
        raise ValueError(f"Unknown strategy '{strategy_id}'. Valid: {valid}")
    return strategy


def list_strategies() -> list[dict]:
    return [
        {"id": s.ID, "label": s.LABEL, "description": s.DESCRIPTION}
        for s in STRATEGIES.values()
    ]
