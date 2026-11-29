"""Identify constructs and plan hypothesis features in one agent session; no extraction or tests."""

import json
import random
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import yaml

from .models import agent, pi_home


def run(hypotheses, csv, overview, cfg, n, out):
    hypotheses, csv, overview = (Path(p).resolve() for p in (hypotheses, csv, overview))
    bank = json.loads(hypotheses.read_text())["hypotheses"]
    selected = [{"id": i, "hypothesis": bank[i]} for i in sorted(random.Random(cfg["seed"]).sample(range(len(bank)), n))]
    dataset = yaml.safe_load(overview.read_text())
    columns = pd.read_csv(csv, nrows=0).columns.tolist()
    description = (
        f"CSV: {csv}\nColumns: {', '.join(columns)}\nOutcome: {dataset['target_column_name']}\n\n"
        + dataset["data"]["dataset_description"]
        + "\n"
        + dataset.get("environment", {}).get("feature_data_description", "")
    )
    template = yaml.safe_load(Path(__file__).with_name("categorizer.yaml").read_text())
    constructs_template = yaml.safe_load(Path(__file__).with_name("constructs.yaml").read_text())
    prompts = [
        constructs_template["prompt"].format(hypothesis=h["hypothesis"]) + "\n\n"
        + template["prompt"].format(hypothesis=h["hypothesis"], data_description=description)
        for h in selected
    ]

    if out is None:
        Path(cfg["out"]).mkdir(parents=True, exist_ok=True)
        output = Path(tempfile.mkdtemp(prefix="categorize-", dir=cfg["out"])).resolve()
    else:
        output = Path(out).resolve()
        output.mkdir(parents=True, exist_ok=False)
    (output / "categorized").mkdir()
    inputs = {"hypotheses": str(hypotheses), "csv": str(csv), "overview": str(overview), "config": cfg,
              "template": template, "constructs_template": constructs_template,
              "data_description": description, "selected": selected}
    (output / "inputs.json").write_text(json.dumps(inputs, indent=2))
    feature_schema = json.loads(Path(__file__).with_name("schema.json").read_text())["properties"]["features"]
    strings = {"type": "array", "items": {"type": "string"}}
    construct_fields = {
        "surface_features": strings,
        "theoretical_construct": {"type": "string"},
        "secondary_constructs": {**strings, "maxItems": 5},
        "domain": {"type": "string"},
        "queries": {**strings, "minItems": 5, "maxItems": 5},
    }
    construct_schema = {"type": "object", "properties": construct_fields,
                        "required": list(construct_fields), "additionalProperties": False}
    schema = output / "schema.json"
    schema.write_text(json.dumps({"type": "object", "properties": {
        "constructs": construct_schema, "features": feature_schema},
        "required": ["constructs", "features"], "additionalProperties": False}, indent=2))
    home = pi_home(cfg["agent"], output / "pi")
    print(f"Categorizing {len(selected)} hypotheses; output: {output}", flush=True)

    def categorize(item):
        hypothesis, prompt = item
        path = output / "categorized" / f"{hypothesis['id']}.json"
        agent("Finish by calling submit with the constructs and feature plan.", prompt, home, cfg["agent"], schema, path)
        return {**hypothesis, **json.loads(path.read_text())}

    with ThreadPoolExecutor(min(cfg["agent"]["workers"], len(selected))) as pool:
        categorized = list(pool.map(categorize, zip(selected, prompts)))
    (output / "categorized.json").write_text(json.dumps({"categorized": categorized}, indent=2))
    return {"categorized": len(categorized), "out": str(output)}
