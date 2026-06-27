"""
report_generator.py — Generates a professional PDF medical scan report.
Uses reportlab. Returns PDF bytes (in-memory, never written to disk).
"""

import io
from datetime import datetime
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, HRFlowable
)
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT


# ── Colour palette ──────────────────────────────────────────────────────────
_PRIMARY     = colors.HexColor('#0F4C81')   # deep blue
_ACCENT      = colors.HexColor('#17A2B8')   # teal
_LIGHT_GREY  = colors.HexColor('#F5F7FA')
_DARK_GREY   = colors.HexColor('#333333')
_RISK_COLORS = {
    'LOW':      colors.HexColor('#28a745'),
    'MEDIUM':   colors.HexColor('#ffc107'),
    'HIGH':     colors.HexColor('#fd7e14'),
    'CRITICAL': colors.HexColor('#dc3545'),
}


def _risk_color(risk: str):
    return _RISK_COLORS.get((risk or 'LOW').upper(), _RISK_COLORS['LOW'])


def generate_pdf(scan_data: dict) -> bytes:
    """
    Generate a PDF report for one scan record.

    Args:
        scan_data: dict with all scan fields (from DB row or predict result)

    Returns:
        bytes — PDF file content (ready to send as HTTP response)
    """
    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=A4,
        leftMargin=2*cm,
        rightMargin=2*cm,
        topMargin=2*cm,
        bottomMargin=2*cm,
        title=f"ClarityMed Report — {scan_data.get('report_id', 'N/A')}"
    )

    styles = getSampleStyleSheet()
    story  = []

    # ── Header ──────────────────────────────────────────────────────────────
    header_style = ParagraphStyle(
        'Header', fontSize=22, textColor=_PRIMARY,
        fontName='Helvetica-Bold', alignment=TA_CENTER, spaceAfter=4
    )
    sub_style = ParagraphStyle(
        'Sub', fontSize=10, textColor=_ACCENT,
        fontName='Helvetica', alignment=TA_CENTER, spaceAfter=2
    )
    meta_style = ParagraphStyle(
        'Meta', fontSize=8, textColor=colors.grey,
        fontName='Helvetica', alignment=TA_CENTER
    )

    story.append(Paragraph("ClarityMed AI", header_style))
    story.append(Paragraph("Medical Diagnostic Report", sub_style))
    story.append(Paragraph(
        f"Report ID: <b>{scan_data.get('report_id','N/A')}</b>  |  "
        f"Generated: {datetime.now().strftime('%d %B %Y, %I:%M %p')}",
        meta_style
    ))
    story.append(Spacer(1, 0.4*cm))
    story.append(HRFlowable(width='100%', thickness=2, color=_PRIMARY))
    story.append(Spacer(1, 0.3*cm))

    # ── Patient Info ────────────────────────────────────────────────────────
    section_style = ParagraphStyle(
        'Section', fontSize=12, textColor=_PRIMARY,
        fontName='Helvetica-Bold', spaceBefore=12, spaceAfter=6
    )
    cell_style = ParagraphStyle(
        'Cell', fontSize=9, fontName='Helvetica', textColor=_DARK_GREY
    )

    story.append(Paragraph("Patient Information", section_style))

    patient_data = [
        ['Name',     scan_data.get('patient_name', 'N/A'),
         'Age',      scan_data.get('patient_age', 'N/A')],
        ['Gender',   scan_data.get('patient_gender', 'N/A'),
         'Location', scan_data.get('patient_location', 'N/A')],
        ['Duration', scan_data.get('duration', 'N/A'),
         'Module',   (scan_data.get('module_name') or scan_data.get('module', 'N/A')).title()],
    ]

    patient_table = Table(patient_data, colWidths=[3*cm, 6.5*cm, 3*cm, 6.5*cm])
    patient_table.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,-1), _LIGHT_GREY),
        ('FONTNAME',   (0,0), (-1,-1), 'Helvetica'),
        ('FONTSIZE',   (0,0), (-1,-1), 9),
        ('FONTNAME',   (0,0), (0,-1), 'Helvetica-Bold'),
        ('FONTNAME',   (2,0), (2,-1), 'Helvetica-Bold'),
        ('TEXTCOLOR',  (0,0), (0,-1), _PRIMARY),
        ('TEXTCOLOR',  (2,0), (2,-1), _PRIMARY),
        ('GRID',       (0,0), (-1,-1), 0.5, colors.white),
        ('ROWBACKGROUNDS', (0,0), (-1,-1), [_LIGHT_GREY, colors.white]),
        ('TOPPADDING',  (0,0), (-1,-1), 6),
        ('BOTTOMPADDING',(0,0), (-1,-1), 6),
        ('LEFTPADDING', (0,0), (-1,-1), 8),
    ]))
    story.append(patient_table)

    # ── Diagnosis ───────────────────────────────────────────────────────────
    story.append(Paragraph("Diagnosis Result", section_style))

    risk = (scan_data.get('risk_level') or scan_data.get('risk') or 'LOW').upper()
    condition = scan_data.get('condition_detected') or scan_data.get('condition', 'N/A')
    confidence = scan_data.get('confidence', 0)
    risk_color = _risk_color(risk)

    diag_data = [
        ['Condition Detected', condition],
        ['Confidence Score',   f"{float(confidence):.1f}%"],
        ['Risk Level',         risk],
    ]
    diag_table = Table(diag_data, colWidths=[6*cm, 13*cm])
    diag_table.setStyle(TableStyle([
        ('FONTNAME',   (0,0), (0,-1), 'Helvetica-Bold'),
        ('FONTSIZE',   (0,0), (-1,-1), 10),
        ('TEXTCOLOR',  (0,0), (0,-1), _PRIMARY),
        ('BACKGROUND', (0,0), (-1,-1), _LIGHT_GREY),
        ('ROWBACKGROUNDS', (0,0), (-1,-1), [_LIGHT_GREY, colors.white]),
        ('GRID',       (0,0), (-1,-1), 0.5, colors.white),
        ('TOPPADDING',  (0,0), (-1,-1), 8),
        ('BOTTOMPADDING',(0,0), (-1,-1), 8),
        ('LEFTPADDING', (0,0), (-1,-1), 10),
        # Color the risk value cell
        ('TEXTCOLOR',  (1,2), (1,2), risk_color),
        ('FONTNAME',   (1,2), (1,2), 'Helvetica-Bold'),
    ]))
    story.append(diag_table)

    # ── Recommendation ──────────────────────────────────────────────────────
    story.append(Paragraph("Clinical Recommendation", section_style))
    rec_style = ParagraphStyle(
        'Rec', fontSize=10, fontName='Helvetica',
        textColor=_DARK_GREY, leading=16, leftIndent=10
    )
    recommendation = scan_data.get('recommendation', 'No recommendation available.')
    story.append(Paragraph(recommendation, rec_style))

    # ── Description / Symptoms ──────────────────────────────────────────────
    description = scan_data.get('description', '').strip()
    if description:
        story.append(Paragraph("Patient-Reported Symptoms", section_style))
        story.append(Paragraph(description, rec_style))

    # ── Cost Estimate ───────────────────────────────────────────────────────
    cost_min = scan_data.get('cost_min')
    cost_max = scan_data.get('cost_max')
    try:
        cost_min = int(float(cost_min)) if cost_min is not None else None
        cost_max = int(float(cost_max)) if cost_max is not None else None
    except (ValueError, TypeError):
        cost_min = cost_max = None

    if cost_min is not None and cost_max is not None:
        story.append(Paragraph("Estimated Treatment Cost", section_style))
        cost_data = [
            ['Minimum Estimate', f"INR {cost_min:,}"],
            ['Maximum Estimate', f"INR {cost_max:,}"],
        ]
        cost_table = Table(cost_data, colWidths=[6*cm, 13*cm])
        cost_table.setStyle(TableStyle([
            ('FONTNAME',   (0,0), (0,-1), 'Helvetica-Bold'),
            ('FONTSIZE',   (0,0), (-1,-1), 10),
            ('TEXTCOLOR',  (0,0), (0,-1), _PRIMARY),
            ('ROWBACKGROUNDS', (0,0), (-1,-1), [_LIGHT_GREY, colors.white]),
            ('GRID',       (0,0), (-1,-1), 0.5, colors.white),
            ('TOPPADDING',  (0,0), (-1,-1), 8),
            ('BOTTOMPADDING',(0,0), (-1,-1), 8),
            ('LEFTPADDING', (0,0), (-1,-1), 10),
        ]))
        story.append(cost_table)

    # ── Recommended Hospitals ───────────────────────────────────────────────
    # Hospitals are not stored in DB row — fetch them live from DB by module
    hospitals = scan_data.get('hospitals', [])
    if not hospitals:
        try:
            from database.db import get_hospitals
            module = scan_data.get('module', '')
            db_hospitals = get_hospitals(module)
            hospitals = [
                {'name': h.get('name',''), 'city': h.get('city',''),
                 'dept': h.get('department',''), 'phone': h.get('phone') or 'N/A'}
                for h in db_hospitals
            ]
        except Exception:
            hospitals = []

    if hospitals:
        story.append(Paragraph("Recommended Hospitals", section_style))
        hosp_header = [['#', 'Hospital Name', 'City', 'Department', 'Phone']]
        hosp_rows = []
        for i, h in enumerate(hospitals, 1):
            hosp_rows.append([
                str(i),
                h.get('name', ''),
                h.get('city', ''),
                h.get('dept', h.get('department', '')),
                h.get('phone', 'N/A')
            ])
        hosp_data = hosp_header + hosp_rows
        hosp_table = Table(hosp_data, colWidths=[0.8*cm, 6.5*cm, 3*cm, 5*cm, 3.7*cm])
        hosp_table.setStyle(TableStyle([
            ('BACKGROUND', (0,0), (-1,0), _PRIMARY),
            ('TEXTCOLOR',  (0,0), (-1,0), colors.white),
            ('FONTNAME',   (0,0), (-1,0), 'Helvetica-Bold'),
            ('FONTSIZE',   (0,0), (-1,-1), 8),
            ('ROWBACKGROUNDS', (0,1), (-1,-1), [colors.white, _LIGHT_GREY]),
            ('GRID',       (0,0), (-1,-1), 0.3, colors.lightgrey),
            ('TOPPADDING',  (0,0), (-1,-1), 5),
            ('BOTTOMPADDING',(0,0), (-1,-1), 5),
            ('LEFTPADDING', (0,0), (-1,-1), 6),
            ('ALIGN',      (0,0), (-1,-1), 'LEFT'),
        ]))
        story.append(hosp_table)

    # ── Footer ──────────────────────────────────────────────────────────────
    story.append(Spacer(1, 0.5*cm))
    story.append(HRFlowable(width='100%', thickness=1, color=colors.lightgrey))
    footer_style = ParagraphStyle(
        'Footer', fontSize=7, textColor=colors.grey,
        fontName='Helvetica', alignment=TA_CENTER, spaceBefore=6
    )
    story.append(Paragraph(
        "This report is generated by ClarityMed AI for informational purposes only. "
        "It does not replace professional medical advice. Consult a licensed physician for diagnosis and treatment.",
        footer_style
    ))

    doc.build(story)
    return buf.getvalue()
