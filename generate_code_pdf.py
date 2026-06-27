import os
from reportlab.lib.pagesizes import letter
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Preformatted, PageBreak
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch

def create_pdf(output_filename, root_dir):
    doc = SimpleDocTemplate(output_filename, pagesize=letter,
                            rightMargin=30, leftMargin=30,
                            topMargin=30, bottomMargin=18)
    
    styles = getSampleStyleSheet()
    title_style = styles["Heading1"]
    file_title_style = styles["Heading2"]
    
    code_style = ParagraphStyle(
        'CodeStyle',
        parent=styles['Normal'],
        fontName='Courier',
        fontSize=8,
        leading=10,
        wordWrap='CJK',
    )
    
    Story = []
    
    Story.append(Paragraph("Project Code Documentation", title_style))
    Story.append(Spacer(1, 0.2 * inch))
    
    # Files and extensions to include
    include_extensions = {'.py', '.html', '.css', '.js', '.json', '.txt', '.md', '.env'}
    exclude_dirs = {'.git', '__pycache__', 'venv', 'node_modules', '.idea', '.vscode', 'static', 'images'}
    
    for subdir, dirs, files in os.walk(root_dir):
        # Exclude specified directories
        dirs[:] = [d for d in dirs if d not in exclude_dirs and not d.startswith('.')]
        
        for file in files:
            ext = os.path.splitext(file)[1].lower()
            if ext in include_extensions:
                filepath = os.path.join(subdir, file)
                rel_path = os.path.relpath(filepath, root_dir)
                
                try:
                    with open(filepath, 'r', encoding='utf-8') as f:
                        content = f.read()
                    
                    Story.append(Paragraph(f"File: {rel_path}", file_title_style))
                    Story.append(Spacer(1, 0.1 * inch))
                    
                    # escape < and > since reportlab might interpret them as tags in Paragraph
                    # Actually, Preformatted takes care of most, but still better to replace
                    content = content.replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')
                    
                    # Split content if it's too long, but Preformatted handles pages well
                    Story.append(Preformatted(content, code_style))
                    Story.append(PageBreak())
                    
                except Exception as e:
                    print(f"Could not read {rel_path}: {e}")
                    
    doc.build(Story)

if __name__ == "__main__":
    create_pdf("claritymed-ai_full_code.pdf", r"c:\Users\punit\Desktop\claritymed-ai")
    print("PDF generated successfully.")
