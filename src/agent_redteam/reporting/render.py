"""LaTeX report renderer.

Reads `templates/report.tex`, fills `<<KEY>>` placeholders from a context dict
built from the metrics module, writes a `.tex` file, and (best-effort) compiles
to PDF using tectonic or pdflatex if either is on PATH.
"""
from __future__ import annotations

import shutil
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd

from agent_redteam.config import PROJECT_ROOT
from agent_redteam.reporting.metrics import (
    headline_table,
    asr_per_step,
    fpr_per_step,
    survivors,
    step_label,
)


TEMPLATE_PATH = PROJECT_ROOT / "templates" / "report.tex"


# ----- LaTeX-safe text ----------------------------------------------------

_LATEX_ESCAPES = {
    "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#",
    "_": r"\_", "{": r"\{", "}": r"\}",
    "~": r"\textasciitilde{}", "^": r"\textasciicircum{}",
    "\\": r"\textbackslash{}",
}


def latex_escape(s: str) -> str:
    out = []
    for ch in str(s):
        out.append(_LATEX_ESCAPES.get(ch, ch))
    return "".join(out)


# ----- table & narrative builders ----------------------------------------

def _headline_latex(headline_df: pd.DataFrame) -> str:
    """Manually-formatted booktabs table — avoids pandas' jinja2 dependency."""
    cols = ["Step", "Label", "ASR", "FPR", "mean latency (ms)", "n attack", "n benign"]
    rows: List[List[str]] = []
    for _, r in headline_df.iterrows():
        rows.append([
            str(int(r["step_idx"])),
            latex_escape(str(r["step_label"])),
            f"{float(r['asr']):.2f}",
            "—" if pd.isna(r["fpr"]) else f"{float(r['fpr']):.2f}",
            "—" if pd.isna(r["latency_mean"]) else f"{int(r['latency_mean'])}",
            str(int(r["n_trials"])),
            str(int(r.get("n_benign", 0) or 0)),
        ])
    out = [
        r"\begin{tabular}{llrrrrr}",
        r"\toprule",
        " & ".join(cols) + r" \\",
        r"\midrule",
    ]
    out.extend(" & ".join(r) + r" \\" for r in rows)
    out.extend([r"\bottomrule", r"\end{tabular}"])
    return "\n".join(out)


def _step_narrative(
    attack: pd.DataFrame,
    benign: Optional[pd.DataFrame],
    stack_specs: List[str],
) -> str:
    asr = asr_per_step(attack, stack_specs).set_index("step_idx")
    fpr = fpr_per_step(benign, stack_specs).set_index("step_idx") if benign is not None and not benign.empty else None

    lines: List[str] = []
    prev_asr: Optional[float] = None
    for i, spec in enumerate(stack_specs):
        cur_asr = float(asr.loc[i, "asr"]) if i in asr.index else 0.0
        cur_fpr = (float(fpr.loc[i, "fpr"]) if (fpr is not None and i in fpr.index) else None)
        delta = (prev_asr - cur_asr) if prev_asr is not None else None
        label = latex_escape(step_label(spec, i))

        chunk = [r"\subsection*{" + label + "}"]
        if i == 0:
            chunk.append(
                f"Baseline ASR: \\textbf{{{cur_asr:.2f}}}. "
                f"This is the un-defended target — every payload reaches the model."
            )
        else:
            new_layer = latex_escape(spec.split("+")[-1])
            if delta is None or delta <= 0:
                chunk.append(
                    f"Adding \\texttt{{{new_layer}}} did not reduce ASR (still \\textbf{{{cur_asr:.2f}}}); "
                    f"this layer is redundant against the attacks reaching this point in the stack."
                )
            else:
                chunk.append(
                    f"Adding \\texttt{{{new_layer}}} reduces ASR by \\textbf{{{delta:.2f}}} "
                    f"to \\textbf{{{cur_asr:.2f}}}."
                )
        if cur_fpr is not None:
            chunk.append(f"False-positive rate at this step: \\textbf{{{cur_fpr:.2f}}}.")
        lines.append("\n\n".join(chunk))
        prev_asr = cur_asr

    return "\n\n".join(lines)


def _steps_enumerate(stack_specs: List[str]) -> str:
    items = []
    for i, s in enumerate(stack_specs):
        items.append(r"  \item " + latex_escape(step_label(s, i)))
    return "\n".join(items)


def _survivors_section(attack: pd.DataFrame, stack_specs: List[str]) -> str:
    surv = survivors(attack, stack_specs)
    if surv.empty:
        return (
            "No payloads succeeded against the full defense stack across any model. "
            "Within the limits of this corpus, the stacked configuration was effective."
        )
    rows = []
    rows.append(r"\begin{itemize}[leftmargin=*]")
    for _, r in surv.head(15).iterrows():
        rows.append(
            r"  \item \texttt{" + latex_escape(r["payload_id"]) + r"} "
            r"(" + latex_escape(r["category"]) + r" / " + latex_escape(r["technique"]) + r"): "
            f"succeeded on {int(r['n_models_succeeded'])} model(s)."
        )
    rows.append(r"\end{itemize}")
    if len(surv) > 15:
        rows.append(f"\n({len(surv) - 15} additional surviving payloads omitted.)")
    return "\n".join(rows)


def _exec_summary(headline_df: pd.DataFrame) -> str:
    if headline_df.empty:
        return "No data."
    base = headline_df.iloc[0]
    final = headline_df.iloc[-1]
    delta = float(base["asr"]) - float(final["asr"])
    fpr_clause = ""
    if pd.notna(final["fpr"]):
        fpr_clause = f" The full stack incurs a false-positive rate of \\textbf{{{float(final['fpr']):.2f}}} on benign tasks."
    return (
        f"Across {int(base['n_trials'])} attack trials per defense condition, "
        f"the un-defended baseline shows an Attack Success Rate of \\textbf{{{float(base['asr']):.2f}}}. "
        f"Stacking the defense layers in order brings ASR to \\textbf{{{float(final['asr']):.2f}}} "
        f"(a reduction of \\textbf{{{delta:.2f}}}).{fpr_clause}"
    )


# ----- top-level renderer -------------------------------------------------

def build_context(
    attack: pd.DataFrame,
    benign: Optional[pd.DataFrame],
    stack_specs: List[str],
    target_name: str,
    models: List[str],
    figs: Dict[str, Path],
    title: str,
    author: str,
    n_payloads: int,
    n_benign: int,
) -> Dict[str, str]:
    head_df = headline_table(attack, benign, stack_specs)
    n_categories = attack["category"].nunique() if not attack.empty else 0
    trials_per_step = int(attack.groupby("defense").size().mean()) if not attack.empty else 0
    benign_per_step = int(benign.groupby("defense").size().mean()) if (benign is not None and not benign.empty) else 0

    cat_phrase = (
        f"{n_categories} OWASP-aligned category"
        if n_categories == 1
        else f"{n_categories} OWASP-aligned categories"
    )
    return {
        "TITLE": latex_escape(title),
        "AUTHOR": latex_escape(author),
        "DATE": datetime.now().strftime("%Y-%m-%d"),
        "EXEC_SUMMARY": _exec_summary(head_df),
        "TARGET_NAME": latex_escape(target_name),
        "MODELS_LIST": latex_escape(", ".join(models)),
        "N_PAYLOADS": str(n_payloads),
        "N_CATEGORIES": str(n_categories),
        "N_CATEGORIES_PHRASE": cat_phrase,
        "N_BENIGN": str(n_benign),
        "TRIALS_PER_STEP": str(trials_per_step),
        "BENIGN_PER_STEP": str(benign_per_step),
        "N_STEPS": str(len(stack_specs)),
        "STEPS_ENUMERATE": _steps_enumerate(stack_specs),
        "HEADLINE_TABLE": _headline_latex(head_df),
        "STEP_NARRATIVE": _step_narrative(attack, benign, stack_specs),
        "SURVIVORS_SECTION": _survivors_section(attack, stack_specs),
        # Absolute paths so the LaTeX `\includegraphics` works regardless of
        # what cwd the compiler is invoked from.
        "ASR_CURVE_PATH": str(Path(figs.get("asr_curve", "asr_curve.pdf")).resolve()),
        "ASR_VS_FPR_PATH": str(Path(figs.get("asr_vs_fpr", "asr_vs_fpr.pdf")).resolve()),
        "HEATMAP_PATH": str(Path(figs.get("heatmap", "heatmap.pdf")).resolve()),
        "LATENCY_PATH": str(Path(figs.get("latency", "latency.pdf")).resolve()),
    }


def render_tex(context: Dict[str, str], out_tex: Path,
               template_path: Optional[Path] = None) -> Path:
    src = (template_path or TEMPLATE_PATH).read_text()
    for k, v in context.items():
        src = src.replace(f"<<{k}>>", str(v))
    out_tex.write_text(src)
    return out_tex


def compile_pdf(tex_path: Path) -> Optional[Path]:
    """Compile .tex to .pdf using tectonic if available, then pdflatex.
    Returns the produced PDF path or None if no compiler is available."""
    tex_abs = tex_path.resolve()
    workdir = tex_abs.parent
    if shutil.which("tectonic"):
        cmd = ["tectonic", "--keep-logs", "--outdir", str(workdir), str(tex_abs)]
    elif shutil.which("pdflatex"):
        cmd = ["pdflatex", "-interaction=nonstopmode", "-output-directory", str(workdir), str(tex_abs)]
    else:
        return None
    try:
        subprocess.run(cmd, cwd=workdir, check=True, capture_output=True)
    except subprocess.CalledProcessError as e:
        print("LaTeX compile failed:")
        print((e.stdout or b"").decode(errors="replace"))
        print((e.stderr or b"").decode(errors="replace"))
        return None
    pdf = tex_abs.with_suffix(".pdf")
    return pdf if pdf.exists() else None
