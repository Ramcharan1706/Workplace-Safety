"""CSV serialization for summary reports, including unavailable metrics."""
import csv
from io import StringIO
from pathlib import Path

def summary_csv(summary: dict) -> bytes:
    out=StringIO()
    writer=csv.writer(out)
    writer.writerow(["metric","value"])
    for key,value in summary.items():
        if not isinstance(value,(dict,list)):
            writer.writerow([key,"N/A" if value is None else value])
    return out.getvalue().encode("utf-8")

def export_summary_to_csv(summary: dict,target_path: str|Path) -> Path:
    target=Path(target_path)
    target.parent.mkdir(parents=True,exist_ok=True)
    target.write_bytes(summary_csv(summary))
    return target
