import wandb

api = wandb.Api()

# Filters runs created on a specific date (UTC)
runs = api.runs(
    "coen-sadrl/sadrl",
    filters={
        "state": {"$in": ["finished"]},       
        "created_at": {
            "$gte": "2026-11-23T00:00:00Z",
            "$lt": "2026-11-23T00:08:00Z",
        },
    },
)

for r in runs:
    print(f"id={r.id} | created={r.created_at} | name={r.name} | state={r.state} | env={r.config.get('ENV_NAME')} | seed={r.config.get('SEED')}")