"""
PDF report generator (optional).
Creates a simple report comparing Vanilla vs Agentic output.
"""

from __future__ import annotations

from datetime import datetime
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas


def write_report(
    out_path: str,
    question: str,
    vanilla_answer: str | None,
    agentic_answer: str | None,
) -> str:
    c = canvas.Canvas(out_path, pagesize=letter)
    w, h = letter

    y = h - 60
    c.setFont("Helvetica-Bold", 14)
    c.drawString(50, y, "MedlinePlus RAG Comparison Report")
    y -= 20

    c.setFont("Helvetica", 10)
    c.drawString(50, y, f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    y -= 25

    def draw_block(title: str, text: str):
        nonlocal y
        c.setFont("Helvetica-Bold", 11)
        c.drawString(50, y, title)
        y -= 14
        c.setFont("Helvetica", 10)

        for line in (text or "").splitlines():
            if y < 60:
                c.showPage()
                y = h - 60
                c.setFont("Helvetica", 10)
            c.drawString(50, y, line[:110])
            y -= 12
        y -= 10

    draw_block("Question", question)
    if vanilla_answer is not None:
        draw_block("Vanilla RAG Answer", vanilla_answer)
    if agentic_answer is not None:
        draw_block("Agentic RAG Answer", agentic_answer)

    c.save()
    return out_path