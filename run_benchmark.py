from __future__ import annotations
import json
from pathlib import Path
import typer
from rich import print
from src.reflexion_lab.agents import ReActAgent, ReflexionAgent
from src.reflexion_lab.reporting import build_report, save_report
from src.reflexion_lab.utils import load_dataset, save_jsonl
app = typer.Typer(add_completion=False)

@app.command()
def main(dataset: str = "data/hotpot_mini.json", out_dir: str = "outputs/sample_run", reflexion_attempts: int = 3) -> None:
    examples = load_dataset(dataset)
    react = ReActAgent()
    reflexion = ReflexionAgent(max_attempts=reflexion_attempts)
    
    react_records = []
    print("[cyan]Running ReAct Agent...[/cyan]")
    for i, example in enumerate(examples, 1):
        if i % 5 == 0 or i == 1:
            print(f"ReAct Progress: {i}/{len(examples)}")
        react_records.append(react.run(example))
        
    reflexion_records = []
    print("\n[cyan]Running Reflexion Agent...[/cyan]")
    for i, example in enumerate(examples, 1):
        if i % 2 == 0 or i == 1:
            print(f"Reflexion Progress: {i}/{len(examples)}")
        reflexion_records.append(reflexion.run(example))
        
    all_records = react_records + reflexion_records
    out_path = Path(out_dir)
    save_jsonl(out_path / "react_runs.jsonl", react_records)
    save_jsonl(out_path / "reflexion_runs.jsonl", reflexion_records)
    
    import os
    mode = "llm" if bool(os.getenv("GEMINI_API_KEY", "")) else "mock"
    report = build_report(all_records, dataset_name=Path(dataset).name, mode=mode)
    
    json_path, md_path = save_report(report, out_path)
    print(f"\n[green]Saved[/green] {json_path}")
    print(f"[green]Saved[/green] {md_path}")
    print(json.dumps(report.summary, indent=2))

if __name__ == "__main__":
    app()
