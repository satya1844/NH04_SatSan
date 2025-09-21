import os
import base64
import io
from flask import Flask, request, render_template, send_file, jsonify, session
from flask_cors import CORS
from PIL import Image as PILImage
from PIL import ImageDraw, ImageFont
from ultralytics import YOLO
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.pdfgen import canvas
from reportlab.platypus import SimpleDocTemplate, Table, TableStyle, Paragraph, Spacer, Image
from reportlab.lib.utils import ImageReader
from datetime import datetime
from chatbot_service import get_health_advice, get_stone_specific_info
import smtplib
import ssl
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from email.mime.application import MIMEApplication
import csv
import pandas as pd
import os
import base64

# Load environment variables from .env file
def load_env_file():
    """Load environment variables from .env file if it exists"""
    env_path = '.env'
    if os.path.exists(env_path):
        print(f"📄 Loading environment variables from {env_path}")
        with open(env_path, 'r') as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith('#') and '=' in line:
                    key, value = line.split('=', 1)
                    key = key.strip()
                    value = value.strip().strip('"').strip("'")  # Remove quotes if present
                    os.environ[key] = value
                    print(f"   ✅ Loaded: {key}")
        return True
    else:
        print(f"📄 No .env file found at {env_path}")
        return False

# Load .env file before anything else
load_env_file()

app = Flask(__name__)
CORS(app)  # Enable CORS for all routes
app.secret_key = 'your_secret_key_here'  # Required for session
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['REPORTS_FOLDER'] = 'reports'
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(app.config['REPORTS_FOLDER'], exist_ok=True)

# Email configuration (you should use environment variables for production)
EMAIL_CONFIG = {
    'smtp_server': 'smtp.gmail.com',
    'smtp_port': 587,
    'email': 'robinhud0527@gmail.com',  # This is already your email
    'password': os.environ.get('GMAIL_PASS'),  # Replace with actual Gmail app password
    'use_tls': True
}

# Sample doctors data (can be loaded from CSV)
SAMPLE_DOCTORS = [
    {
        'id': 1,
        'name': 'Dr. Arjun Sharma',
        'degree': 'MD, Nephrology',
        'specialization': 'Kidney Specialist',
        'email': 'robinhud0527@gmail.com',
        'phone': '+91-98765-43210'
    },
    {
        'id': 2,
        'name': 'Dr. Priya Patel',
        'degree': 'MD, Urology',
        'specialization': 'Urological Surgeon',
        'email': 'robinhud0527@gmail.com',
        'phone': '+91-98765-43211'
    },
    {
        'id': 3,
        'name': 'Dr. Rajesh Kumar',
        'degree': 'MD, Internal Medicine',
        'specialization': 'Internal Medicine',
        'email': 'robinhud0527@gmail.com',
        'phone': '+91-98765-43212'
    },
    {
        'id': 4,
        'name': 'Dr. Sunita Reddy',
        'degree': 'MD, Radiology',
        'specialization': 'Medical Imaging',
        'email': 'robinhud0527@gmail.com',
        'phone': '+91-98765-43213'
    },
    {
        'id': 5,
        'name': 'Dr. Vikram Singh',
        'degree': 'MD, Emergency Medicine',
        'specialization': 'Emergency Physician',
        'email': 'robinhud0527@gmail.com',
        'phone': '+91-98765-43214'
    }
]

def calculate_pixel_to_mm_scale(image_width, image_height):
    """
    Calculate a more accurate pixel-to-mm scale factor for medical imaging.
    
    For kidney stone imaging, typical scale factors are:
    - CT scans: 0.1-0.3 mm/pixel (depending on slice thickness and FOV)
    - Ultrasound: 0.05-0.2 mm/pixel (depending on depth and transducer)
    - X-ray: 0.1-0.4 mm/pixel (depending on technique and magnification)
    
    This function provides a more reasonable estimate based on image dimensions.
    """
    # Assume typical kidney imaging field of view
    # Standard abdominal CT FOV is about 35-50cm
    # Standard kidney dimensions: 10-12cm length, 5-7cm width
    
    # If image is very large (>1000px), likely high-resolution scan
    if max(image_width, image_height) > 1000:
        return 0.15  # Fine resolution CT or high-res ultrasound
    # If image is medium (500-1000px), standard resolution
    elif max(image_width, image_height) > 500:
        return 0.25  # Standard CT or ultrasound
    # If image is small (<500px), lower resolution or cropped
    else:
        return 0.35  # Lower resolution or zoomed view
        
def draw_annotations_on_image(image_path, detections, output_path):
    """
    Draw yellow bounding boxes on the image for detected stones.
    
    Args:
        image_path: Path to the original image
        detections: List of detection dictionaries with bbox coordinates
        output_path: Path to save the annotated image
    
    Returns:
        Path to the annotated image
    """
    # Open the image
    img = PILImage.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(img)
    
    # Try to load a font, fallback to default if not available
    try:
        # Try to use a larger font
        font = ImageFont.truetype("arial.ttf", 16)
    except:
        try:
            font = ImageFont.truetype("DejaVuSans.ttf", 16)
        except:
            font = ImageFont.load_default()
    
    # Define colors
    box_color = "yellow"
    text_color = "black"
    text_bg_color = "yellow"
    
    # Draw each detection
    for i, detection in enumerate(detections):
        bbox = detection["bbox"]
        stone_id = detection["id"]
        diameter_mm = detection["diameter_mm"]
        
        # Extract coordinates
        x1, y1, x2, y2 = bbox
        
        # Draw bounding box
        draw.rectangle([x1, y1, x2, y2], outline=box_color, width=3)
        
        # Prepare label text - only show diameter
        label = f"{diameter_mm:.1f}mm"
        
        # Get text size for background rectangle
        try:
            bbox_text = draw.textbbox((0, 0), label, font=font)
            text_width = bbox_text[2] - bbox_text[0]
            text_height = bbox_text[3] - bbox_text[1]
        except:
            # Fallback for older PIL versions
            text_width, text_height = draw.textsize(label, font=font)
        
        # Position label above the bounding box
        label_x = x1
        label_y = max(0, y1 - text_height - 5)
        
        # Draw background rectangle for text
        draw.rectangle(
            [label_x, label_y, label_x + text_width + 4, label_y + text_height + 4],
            fill=text_bg_color,
            outline=box_color
        )
        
        # Draw text
        draw.text((label_x + 2, label_y + 2), label, fill=text_color, font=font)
    
    # Save the annotated image
    img.save(output_path, "JPEG", quality=95)
    return output_path

def image_to_base64(image_path):
    """Convert image to base64 string for JSON response"""
    with open(image_path, "rb") as img_file:
        img_data = img_file.read()
        base64_string = base64.b64encode(img_data).decode('utf-8')
        return f"data:image/jpeg;base64,{base64_string}"

def generate_pdf_report(stones_data, annotated_image_path):
    report_filename = f"kidney_scan_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf"
    report_path = os.path.join(app.config['REPORTS_FOLDER'], report_filename)
    
    doc = SimpleDocTemplate(
        report_path,
        pagesize=letter,
        rightMargin=72,
        leftMargin=72,
        topMargin=72,
        bottomMargin=72
    )
    
    # Styles
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        'CustomTitle',
        parent=styles['Title'],
        fontSize=24,
        spaceAfter=30
    )
    
    # Content elements
    elements = []
    
    # Title
    elements.append(Paragraph("Kidney Scan Report", title_style))
    elements.append(Spacer(1, 20))
    
    # Patient Info Table
    patient_data = [
        ['Patient Name: _______', 'Uploaded By: _______'],
        ['Age/Sex: _______', 'Status: Reviewed'],
        [f'Scan Date: {datetime.now().strftime("%d %b %Y")}', '✓ Reviewed']
    ]
    
    patient_table = Table(patient_data, colWidths=[4*inch, 4*inch])
    patient_table.setStyle(TableStyle([
        ('GRID', (0, 0), (-1, -1), 1, colors.lightgrey),
        ('BACKGROUND', (0, 0), (-1, -1), colors.white),
        ('PADDING', (0, 0), (-1, -1), 12),
        ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
        ('FONTNAME', (0, 0), (-1, -1), 'Helvetica'),
        ('FONTSIZE', (0, 0), (-1, -1), 12),
    ]))
    elements.append(patient_table)
    elements.append(Spacer(1, 30))

    # Add the annotated image
    if os.path.exists(annotated_image_path):
        # Calculate image size to fit within margins while maintaining aspect ratio
        img = Image(annotated_image_path)
        aspect = img.imageWidth / float(img.imageHeight)
        # Set max width to 6 inches (432 points) and calculate height
        desired_width = 6 * inch
        desired_height = desired_width / aspect
        
        # If height is too large, scale based on height instead
        max_height = 4 * inch
        if desired_height > max_height:
            desired_height = max_height
            desired_width = desired_height * aspect
        
        img.drawWidth = desired_width
        img.drawHeight = desired_height
        elements.append(img)
        elements.append(Spacer(1, 20))
    
    # Stone Summary and Severity
    total_stone_burden = sum(float(stone.get('diameter_mm', '0').split()[0]) for stone in stones_data)
    severity = calculate_severity(len(stones_data), total_stone_burden)
    
    # Create custom styles for severity section
    summary_style = ParagraphStyle(
        'SummaryStyle',
        parent=styles['Normal'],
        fontSize=12,
        spaceBefore=10,
        spaceAfter=10,
        alignment=1  # Center alignment
    )
    
    severity_title_style = ParagraphStyle(
        'SeverityTitleStyle',
        parent=styles['Normal'],
        fontSize=14,
        textColor=getattr(colors, severity['color']),
        alignment=1,  # Center alignment
        spaceBefore=5,
        spaceAfter=5,
        fontName='Helvetica-Bold'
    )
    
    severity_desc_style = ParagraphStyle(
        'SeverityDescStyle',
        parent=styles['Normal'],
        fontSize=11,
        textColor=colors.darkgrey,
        alignment=1,  # Center alignment
        spaceBefore=5,
        spaceAfter=5
    )
    
    # Create a table for the summary box
    summary_data = [
        [Paragraph(f"<strong>{len(stones_data)} stones detected</strong>", summary_style)],
        [Paragraph(f"Total Stone Burden: {total_stone_burden:.1f} mm", summary_style)]
    ]
    
    summary_table = Table(summary_data, colWidths=[5*inch])
    summary_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, -1), colors.white),
        ('GRID', (0, 0), (-1, -1), 1, colors.lightgrey),
        ('BOX', (0, 0), (-1, -1), 2, colors.grey),
        ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ('PADDING', (0, 0), (-1, -1), 12),
    ]))
    
    # Create a table for the severity box
    severity_data = [
        [Paragraph(f"<strong>Severity Level: {severity['level']}</strong>", severity_title_style)],
        [Paragraph(severity['description'], severity_desc_style)]
    ]
    
    severity_table = Table(severity_data, colWidths=[5*inch])
    severity_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, -1), colors.white),
        ('GRID', (0, 0), (-1, -1), 1, getattr(colors, severity['color'])),
        ('BOX', (0, 0), (-1, -1), 2, getattr(colors, severity['color'])),
        ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ('PADDING', (0, 0), (-1, -1), 12),
    ]))
    
    # Add elements to the PDF
    elements.append(summary_table)
    elements.append(Spacer(1, 10))
    elements.append(severity_table)
    elements.append(Spacer(1, 20))
    
    # Stones Detail Table
    stones_table_data = [
        ['Stone #', 'Location', 'Size (mm)', 'Side', 'Type', 'Confidence']
    ]
    
    for stone in stones_data:
        stones_table_data.append([
            f"Stone {stone['id']}", 
            stone['position'],
            stone['diameter_mm'].split()[0],
            'Left' if 'left' in stone['position'].lower() else 'Right',
            stone['type'],
            stone['confidence']
        ])
    
    stones_table = Table(stones_table_data, colWidths=[1*inch, 1.5*inch, 1*inch, 1*inch, 1*inch, 1*inch])
    stones_table.setStyle(TableStyle([
        ('GRID', (0, 0), (-1, -1), 1, colors.black),
        ('BACKGROUND', (0, 0), (-1, 0), colors.lightgrey),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.black),
        ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, 0), 12),
        ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
        ('BACKGROUND', (0, 1), (-1, -1), colors.white),
        ('TEXTCOLOR', (0, 1), (-1, -1), colors.black),
        ('FONTNAME', (0, 1), (-1, -1), 'Helvetica'),
        ('FONTSIZE', (0, 1), (-1, -1), 11),
        ('TOPPADDING', (0, 1), (-1, -1), 8),
        ('BOTTOMPADDING', (0, 1), (-1, -1), 8),
    ]))
    elements.append(stones_table)
    elements.append(Spacer(1, 20))
    
    # Build the PDF
    doc.build(elements)
    return report_filename

# Load YOLO model
model_weights_path = 'C:\\Users\\dell\\Desktop\\stones\\stone\\runs\\detect\\train2\\weights\\best.pt'  # Use the local model file
stone_detection_model = YOLO(model_weights_path)

# Severity classification function
def calculate_severity(stone_count, total_burden_mm):
    """
    Calculate severity based on historical thresholds:
    Normal: ≤ 2 stones AND total burden < 5mm
    Moderate: 2-4 stones OR total burden 5-10mm
    Severe: > 4 stones OR total burden > 10mm
    """
    if stone_count <= 2 and total_burden_mm < 5:
        return {
            'level': 'Normal',
            'color': 'green',
            'description': 'Normal stone burden'
        }
    elif (stone_count <= 4 and total_burden_mm <= 10) or (stone_count <= 2 and total_burden_mm < 10):
        return {
            'level': 'Moderate',
            'color': 'yellow',
            'description': 'Moderate stone burden - regular monitoring recommended'
        }
    else:
        return {
            'level': 'Severe',
            'color': 'red',
            'description': 'Severe stone burden - immediate medical attention recommended'
        }

# Stone position function
def get_stone_position(x_center, y_center, img_width, img_height):
    x_third = img_width / 3
    y_third = img_height / 3
    if x_center < x_third: h_pos = "left"
    elif x_center < 2*x_third: h_pos = "center"
    else: h_pos = "right"
    if y_center < y_third: v_pos = "top"
    elif y_center < 2*y_third: v_pos = "middle"
    else: v_pos = "bottom"
    return f"{v_pos}-{h_pos}"

@app.route('/', methods=['GET', 'POST'])
def index():
    if request.method == 'POST':
        # Check if file uploaded
        if 'image' not in request.files:
            return "No file part"
        file = request.files['image']
        if file.filename == '':
            return "No selected file"
        
        # Save uploaded image
        img_path = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
        file.save(img_path)
        
        # Load image
        img_arr = PILImage.open(img_path).convert("RGB")
        h, w = img_arr.height, img_arr.width

        # Calculate appropriate scale factor based on image dimensions
        pixel_to_mm = calculate_pixel_to_mm_scale(w, h)

        # Predict stones
        results = stone_detection_model.predict(source=img_arr, save=False)
        boxes = results[0].boxes

        # Prepare drawing
        draw = ImageDraw.Draw(img_arr)
        font = ImageFont.load_default()
        stones_data = []
        no_stones_message = None

        if boxes is None or boxes.xyxy.shape[0] == 0:
            no_stones_message = "⚠ No stones detected. The input image may not be a kidney scan."
        else:
            stone_count = boxes.xyxy.shape[0]
            
            for i, box in enumerate(boxes, 1):
                x1, y1, x2, y2 = box.xyxy[0]
                width  = (x2 - x1).item()
                height = (y2 - y1).item()
                diameter = max(width, height)
                diameter_mm = diameter * pixel_to_mm  # Use calculated scale factor
                x_center = (x1 + x2) / 2
                y_center = (y1 + y2) / 2
                position = get_stone_position(x_center, y_center, w, h)
                
                # Get confidence score
                conf = box.conf[0].item()
                
                # Get class probabilities if available
                if hasattr(box, 'cls'):
                    cls_id = int(box.cls[0].item())
                    cls_name = results[0].names[cls_id]
                else:
                    cls_name = "stone"

                stone_info = {
                    "id": i,
                    "bounding_box": f"[{x1:.2f}, {y1:.2f}, {x2:.2f}, {y2:.2f}]",
                    "width_px": f"{width:.2f}px",
                    "height_px": f"{height:.2f}px",
                    "diameter_mm": f"{diameter_mm:.2f} mm",
                    "position": position,
                    "confidence": f"{conf:.1%}",
                    "type": cls_name
                }
                stones_data.append(stone_info)

                # Draw bounding box and diameter with yellow color
                draw.rectangle([x1, y1, x2, y2], outline="yellow", width=2)
                # Draw text with yellow color and black outline for better visibility
                text_position = (x1, y1 - 15)
                diameter_text = f"{diameter_mm:.1f}mm"
                # Draw text outline (black)
                for offset in [(1,1), (-1,-1), (1,-1), (-1,1)]:
                    draw.text((text_position[0]+offset[0], text_position[1]+offset[1]), 
                            diameter_text, fill="black", font=font)
                # Draw main text (yellow)
                draw.text(text_position, diameter_text, fill="yellow", font=font)

        # Save annotated image
        annotated_path = os.path.join(app.config['UPLOAD_FOLDER'], f"annotated_{file.filename}")
        img_arr.save(annotated_path)

        # Calculate severity if stones are detected
        severity = None
        
        if not no_stones_message and stones_data:
            total_burden = sum(float(stone['diameter_mm'].split()[0]) for stone in stones_data)
            severity = calculate_severity(len(stones_data), total_burden)
        elif not stones_data:
            severity = {
                'level': 'Normal',
                'color': 'green',
                'description': 'No stones detected'
            }

        return render_template('index.html', 
                            annotated_image=annotated_path, 
                            stones_data=stones_data, 
                            stone_count=len(stones_data),
                            no_stones_message=no_stones_message,
                            report_filename=None,  # No automatic report generation
                            severity=severity)

    return render_template('index.html', 
                         annotated_image=None, 
                         stones_data=None, 
                         stone_count=0, 
                         no_stones_message=None,
                         report_filename=None)

@app.route('/reports/<filename>')
def download_report(filename):
    return send_file(
        os.path.join(app.config['REPORTS_FOLDER'], filename),
        mimetype='application/pdf',
        as_attachment=True,
        download_name=filename
    )

@app.route('/uploads/<filename>')
def uploaded_file(filename):
    return send_file(os.path.join(app.config['UPLOAD_FOLDER'], filename))

@app.route('/predict', methods=['POST'])
def predict():
    """API endpoint for stone detection - compatible with Next.js frontend"""
    try:
        # Check if file uploaded
        if 'image' not in request.files:
            return jsonify({"error": "Missing file 'image'"}), 400
            
        file = request.files['image']
        if file.filename == '':
            return jsonify({"error": "No file selected"}), 400

        # Validate file type
        allowed_types = ['image/jpeg', 'image/jpg', 'image/png']
        if file.content_type not in allowed_types:
            return jsonify({"error": "Invalid file type. Please upload JPEG or PNG images only."}), 400

        # Validate file size (10MB limit)
        file.seek(0, os.SEEK_END)
        file_size = file.tell()
        file.seek(0)
        
        max_size = 10 * 1024 * 1024  # 10MB
        if file_size > max_size:
            return jsonify({"error": "File too large. Maximum size is 10MB."}), 400

        # Save uploaded image
        img_path = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
        file.save(img_path)
        
        # Load image
        img_arr = PILImage.open(img_path).convert("RGB")
        h, w = img_arr.height, img_arr.width

        # Calculate appropriate scale factor based on image dimensions
        pixel_to_mm = calculate_pixel_to_mm_scale(w, h)
        print(f"Using pixel-to-mm scale factor: {pixel_to_mm} for image {w}x{h}")

        # Predict stones
        results = stone_detection_model.predict(source=img_arr, save=False)
        boxes = results[0].boxes

        stones_data = []
        
        if boxes is None or boxes.xyxy.shape[0] == 0:
            # No stones detected
            return jsonify({
                "detections": [],
                "summary": {
                    "total_stones": 0,
                    "largest_stone_mm": 0,
                    "average_confidence": 0,
                    "risk_level": "normal"
                },
                "recommendations": [
                    "No stones detected",
                    "Continue regular health monitoring",
                    "Maintain adequate hydration"
                ],
                "analysis_timestamp": datetime.now().isoformat(),
                "metadata": {
                    "filename": file.filename,
                    "filesize": file_size,
                    "filetype": file.content_type,
                    "processed_at": datetime.now().isoformat(),
                    "api_version": "2.0",
                    "image_dimensions": f"{w}x{h}"
                }
            })
        else:
            stone_count = boxes.xyxy.shape[0]
            
            for i, box in enumerate(boxes, 1):
                x1, y1, x2, y2 = box.xyxy[0]
                width = (x2 - x1).item()
                height = (y2 - y1).item()
                diameter = max(width, height)
                diameter_mm = diameter * pixel_to_mm  # Use calculated scale factor
                x_center = (x1 + x2) / 2
                y_center = (y1 + y2) / 2
                position = get_stone_position(x_center, y_center, w, h)
                
                # Get confidence score
                conf = box.conf[0].item()
                
                # Get class probabilities if available
                if hasattr(box, 'cls'):
                    cls_id = int(box.cls[0].item())
                    cls_name = results[0].names[cls_id]
                else:
                    cls_name = "kidney_stone"

                stone_info = {
                    "id": i,
                    "bbox": [float(x1), float(y1), float(x2), float(y2)],
                    "confidence": conf,
                    "diameter_px": float(diameter),
                    "diameter_mm": round(diameter_mm, 2),
                    "type": cls_name,
                    "position": position
                }
                stones_data.append(stone_info)

            # Store stones data in session for chatbot use
            session['stones_data'] = [{
                "id": stone["id"],
                "diameter_mm": f"{stone['diameter_mm']:.2f} mm",
                "position": stone["position"],
                "confidence": f"{stone['confidence']:.1%}",
                "type": stone["type"]
            } for stone in stones_data]

            # Calculate summary
            total_stones = len(stones_data)
            largest_stone = max([d["diameter_mm"] for d in stones_data], default=0)
            avg_confidence = sum([d["confidence"] for d in stones_data]) / max(total_stones, 1)
            total_burden = sum([d["diameter_mm"] for d in stones_data])
            
            # Get severity
            severity_info = calculate_severity(total_stones, total_burden)
            
            # Generate recommendations
            recommendations = []
            recommendations.append("Drink plenty of water (2-3 liters daily)")
            if largest_stone > 5:
                recommendations.append("Consider consultation with urologist")
            if largest_stone > 10:
                recommendations.append("Urgent medical attention recommended")
            recommendations.append("Monitor symptoms and pain levels")
            
            # Generate annotated image
            annotated_img_path = os.path.join(app.config['UPLOAD_FOLDER'], f"annotated_{file.filename}")
            draw_annotations_on_image(img_path, stones_data, annotated_img_path)
            
            # Convert annotated image to base64 for JSON response
            annotated_image_base64 = image_to_base64(annotated_img_path)
            
            return jsonify({
                "detections": stones_data,
                "summary": {
                    "total_stones": total_stones,
                    "largest_stone_mm": largest_stone,
                    "average_confidence": round(avg_confidence, 3),
                    "risk_level": severity_info['level'].lower(),
                    "severity": severity_info
                },
                "recommendations": recommendations,
                "annotated_image": annotated_image_base64,
                "analysis_timestamp": datetime.now().isoformat(),
                "metadata": {
                    "filename": file.filename,
                    "filesize": file_size,
                    "filetype": file.content_type,
                    "processed_at": datetime.now().isoformat(),
                    "api_version": "2.0",
                    "image_dimensions": f"{w}x{h}",
                    "scale_factor_mm_per_pixel": pixel_to_mm
                }
            })
            
    except Exception as e:
        return jsonify({"error": f"Internal server error: {str(e)}"}), 500

@app.route('/generate-report', methods=['POST'])
def generate_report():
    """Generate PDF report on-demand from detection results"""
    try:
        # Get detection results from request
        data = request.get_json()
        if not data:
            return jsonify({"error": "No data provided"}), 400
        
        detections = data.get('detections', [])
        summary = data.get('summary', {})
        metadata = data.get('metadata', {})
        annotated_image_base64 = data.get('annotated_image', '')
        
        if not detections and summary.get('total_stones', 0) == 0:
            return jsonify({"error": "No detection data provided"}), 400
        
        # Create a temporary annotated image file if base64 is provided
        annotated_image_path = None
        if annotated_image_base64 and annotated_image_base64.startswith('data:image'):
            # Extract base64 data
            base64_data = annotated_image_base64.split(',')[1]
            image_data = base64.b64decode(base64_data)
            
            # Save temporary image
            temp_filename = f"temp_annotated_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
            annotated_image_path = os.path.join(app.config['UPLOAD_FOLDER'], temp_filename)
            
            with open(annotated_image_path, 'wb') as f:
                f.write(image_data)
        
        # Transform detections data to match the existing format
        stones_data = []
        for detection in detections:
            stone_info = {
                "id": detection.get('id', len(stones_data) + 1),
                "bounding_box": f"[{', '.join(map(str, detection.get('bbox', [0, 0, 0, 0])))}]",
                "width_px": f"{detection.get('diameter_px', 0):.2f}px",
                "height_px": f"{detection.get('diameter_px', 0):.2f}px",
                "diameter_mm": f"{detection.get('diameter_mm', 0):.2f} mm",
                "position": detection.get('position', 'unknown'),
                "confidence": f"{detection.get('confidence', 0):.1%}",
                "type": detection.get('type', 'kidney_stone')
            }
            stones_data.append(stone_info)
        
        # Generate PDF report
        report_filename = generate_pdf_report(stones_data, annotated_image_path)
        report_path = os.path.join(app.config['REPORTS_FOLDER'], report_filename)
        
        # Clean up temporary image if created
        if annotated_image_path and os.path.exists(annotated_image_path):
            try:
                os.remove(annotated_image_path)
            except:
                pass  # Ignore cleanup errors
        
        # Return the report file
        return send_file(
            report_path,
            mimetype='application/pdf',
            as_attachment=True,
            download_name=f"kidney_scan_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf"
        )
        
    except Exception as e:
        return jsonify({"error": f"Failed to generate report: {str(e)}"}), 500

@app.route('/chat', methods=['POST'])
def chat():
    """Chat endpoint for health advice based on stone detection results"""
    try:
        data = request.get_json()
        
        if not data:
            return jsonify({'error': 'No data provided'}), 400
        
        user_query = data.get('question', '').strip()
        stones_data = data.get('stones_data', [])
        
        if not user_query:
            return jsonify({'error': 'No question provided'}), 400
        
        if not stones_data:
            return jsonify({
                'response': 'Please upload a kidney scan image first to get personalized advice based on your stone analysis.'
            })
        
        # Get health advice using the chatbot service
        response = get_health_advice(stones_data, user_query)
        
        return jsonify({'response': response})
        
    except Exception as e:
        return jsonify({
            'error': f'I apologize, but I\'m unable to process your question at the moment. Error: {str(e)}'
        }), 500

@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
        "model_loaded": True,
        "version": "1.0"
    })

@app.route('/doctors', methods=['GET'])
def get_doctors():
    """Get list of available doctors"""
    try:
        # Try to load from CSV first
        doctors_from_csv = load_doctors_from_csv()
        if doctors_from_csv:
            return jsonify(doctors_from_csv)
        else:
            # Return sample doctors if CSV is empty or doesn't exist
            return jsonify(SAMPLE_DOCTORS)
    except Exception as e:
        # Fallback to sample doctors
        return jsonify(SAMPLE_DOCTORS)

def load_doctors_from_csv():
    """Load doctors from CSV file"""
    try:
        csv_path = 'doctor_contacts.csv'
        if os.path.exists(csv_path):
            df = pd.read_csv(csv_path)
            if not df.empty and 'doctor_email' in df.columns:
                doctors = []
                for index, row in df.iterrows():
                    doctor = {
                        'id': index + 1,
                        'name': row.get('doctor_name', f'Doctor {index + 1}'),
                        'degree': row.get('degree', 'MD'),
                        'specialization': row.get('specialization', 'General Medicine'),
                        'email': row.get('doctor_email', ''),
                        'phone': row.get('doctor_phone', '')
                    }
                    doctors.append(doctor)
                return doctors
        return None
    except Exception as e:
        print(f"Error loading doctors from CSV: {e}")
        return None

def send_email_with_report(doctor_email, doctor_name, report_data, patient_info):
    """Send email with report to doctor"""
    try:
        print(f"📧 Starting email send process...")
        print(f"   From: {EMAIL_CONFIG['email']}")
        print(f"   To: {doctor_email}")
        print(f"   Doctor: {doctor_name}")
        
        # Check if email configuration is properly set
        if not EMAIL_CONFIG.get('password'):
            print("⚠️  No Gmail password found in environment - running in demo mode")
            return True
        
        # Create message container
        msg = MIMEMultipart()
        msg['From'] = EMAIL_CONFIG['email']
        msg['To'] = doctor_email
        msg['Subject'] = f"Kidney Stone Analysis Report - {patient_info['analysis_date']}"

        print("📝 Creating email content...")

        # Create email body
        body = f"""
Dear {doctor_name},

I hope this email finds you well. Please find attached a kidney stone analysis report generated by our AI-powered diagnostic system.

Patient Analysis Summary:
- Analysis Date: {patient_info['analysis_date']}
- Total Stones Detected: {patient_info['total_stones']}
- Severity Level: {patient_info['severity']}

The attached PDF report contains detailed information about the detected kidney stones, including:
- Individual stone measurements and locations
- Annotated medical imaging
- Severity assessment
- Clinical recommendations

This analysis was performed using advanced computer vision and machine learning algorithms specifically trained for kidney stone detection. Please review the findings and correlate with clinical examination as appropriate.

For any questions regarding this report or our diagnostic system, please feel free to contact us.

Best regards,
Kidney Stone Analysis System
AI Medical Diagnostics Team

---
Note: This is an automated analysis. Please use clinical judgment and correlate with patient symptoms and additional diagnostic tests as needed.
"""

        # Attach body to email
        msg.attach(MIMEText(body, 'plain'))

        # Generate and attach PDF report
        try:
            print("📄 Generating PDF report...")
            # Transform report data for PDF generation
            stones_data = []
            for detection in report_data.get('detections', []):
                stone_info = {
                    "id": detection.get('id', len(stones_data) + 1),
                    "bounding_box": f"[{', '.join(map(str, detection.get('bbox', [0, 0, 0, 0])))}]",
                    "width_px": f"{detection.get('diameter_px', 0):.2f}px",
                    "height_px": f"{detection.get('diameter_px', 0):.2f}px",
                    "diameter_mm": f"{detection.get('diameter_mm', 0):.2f} mm",
                    "position": detection.get('position', 'unknown'),
                    "confidence": f"{detection.get('confidence', 0):.1%}",
                    "type": detection.get('type', 'kidney_stone')
                }
                stones_data.append(stone_info)

            # Create temporary annotated image if base64 is provided
            annotated_image_path = None
            annotated_image_base64 = report_data.get('annotated_image', '')
            if annotated_image_base64 and annotated_image_base64.startswith('data:image'):
                base64_data = annotated_image_base64.split(',')[1]
                image_data = base64.b64decode(base64_data)
                temp_filename = f"temp_email_annotated_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
                annotated_image_path = os.path.join(app.config['UPLOAD_FOLDER'], temp_filename)
                with open(annotated_image_path, 'wb') as f:
                    f.write(image_data)
                print(f"💾 Saved temporary annotated image: {temp_filename}")

            # Generate PDF report
            report_filename = generate_pdf_report(stones_data, annotated_image_path)
            report_path = os.path.join(app.config['REPORTS_FOLDER'], report_filename)
            print(f"📄 Generated PDF report: {report_filename}")

            # Attach PDF to email
            with open(report_path, "rb") as attachment:
                part = MIMEApplication(attachment.read(), _subtype="pdf")
                part.add_header(
                    'Content-Disposition',
                    f'attachment; filename="{report_filename}"'
                )
                msg.attach(part)
            print("📎 PDF attached to email")

            # Clean up temporary image
            if annotated_image_path and os.path.exists(annotated_image_path):
                try:
                    os.remove(annotated_image_path)
                    print("🗑️  Cleaned up temporary files")
                except:
                    pass

        except Exception as pdf_error:
            print(f"⚠️  Error generating PDF for email: {pdf_error}")
            print("📧 Continuing without PDF attachment...")

        # Send email
        print("🚀 Connecting to Gmail SMTP...")
        context = ssl.create_default_context()
        with smtplib.SMTP(EMAIL_CONFIG['smtp_server'], EMAIL_CONFIG['smtp_port']) as server:
            if EMAIL_CONFIG['use_tls']:
                server.starttls(context=context)
                print("🔒 TLS connection established")
            
            print("🔑 Authenticating with Gmail...")
            server.login(EMAIL_CONFIG['email'], EMAIL_CONFIG['password'])
            print("✅ Authentication successful")
            
            print("📤 Sending email...")
            server.send_message(msg)
            print("✅ Email sent successfully!")

        return True

    except Exception as e:
        print(f"❌ Error sending email: {e}")
        return False

@app.route('/send-report-email', methods=['POST'])
def send_report_email():
    """Send report via email to selected doctor"""
    try:
        data = request.get_json()
        if not data:
            return jsonify({"error": "No data provided"}), 400

        doctor_email = data.get('doctor_email')
        doctor_name = data.get('doctor_name')
        report_data = data.get('report_data', {})
        patient_info = data.get('patient_info', {})

        if not doctor_email or not doctor_name:
            return jsonify({"error": "Doctor email and name are required"}), 400

        if not report_data:
            return jsonify({"error": "Report data is required"}), 400

        # Check if password is available from environment variable
        gmail_password = EMAIL_CONFIG.get('password')
        
        if not gmail_password:
            print("No Gmail password found in environment variable GMAIL_PASS")
            return jsonify({
                "message": f"Demo mode: Email would be sent to {doctor_name} at {doctor_email}",
                "status": "success",
                "demo_mode": True
            })

        print(f"Attempting to send email to {doctor_name} at {doctor_email}")
        
        # Send email
        success = send_email_with_report(doctor_email, doctor_name, report_data, patient_info)

        if success:
            print(f"✅ SUCCESS: Email successfully sent to {doctor_name} at {doctor_email}")
            return jsonify({
                "message": f"Report successfully sent to {doctor_name} at {doctor_email}",
                "status": "success"
            })
        else:
            print(f"❌ FAILED: Could not send email to {doctor_name} at {doctor_email}")
            return jsonify({
                "error": "Failed to send email. Please check email configuration and try again."
            }), 500

    except Exception as e:
        print(f"❌ ERROR: Exception while sending email: {str(e)}")
        return jsonify({"error": f"Error sending email: {str(e)}"}), 500

if __name__ == '__main__':
    # Print email configuration status on startup
    print("\n" + "="*50)
    print("🏥 KIDNEY STONE DETECTION SYSTEM STARTING...")
    print("="*50)
    print(f"📧 Email Configuration:")
    print(f"   SMTP Server: {EMAIL_CONFIG['smtp_server']}")
    print(f"   Email From: {EMAIL_CONFIG['email']}")
    
    gmail_pass = EMAIL_CONFIG.get('password')
    if gmail_pass:
        print(f"   Password: ✅ Configured")
        print(f"   Password Source: Environment variable 'GMAIL_PASS'")
        print(f"   Password Length: {len(gmail_pass)} characters")
        print(f"   Status: 🟢 Ready to send real emails")
    else:
        print(f"   Password: ❌ Not configured")
        print(f"   Status: 🟡 Running in demo mode")
        print(f"   📝 To enable real emails:")
        print(f"      1. Add GMAIL_PASS=your-app-password to .env file")
        print(f"      2. Or set GMAIL_PASS environment variable")
    
    print("="*50)
    print("🚀 Starting Flask server on http://localhost:5000")
    print("="*50 + "\n")
    
    app.run(debug=True)