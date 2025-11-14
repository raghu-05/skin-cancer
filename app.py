import os
from flask import Flask, render_template, request, redirect, url_for, flash, session
from werkzeug.utils import secure_filename
from config import UPLOAD_FOLDER, ALLOWED_EXTENSIONS
import utils  # This imports our utils.py file

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16 MB max upload size
app.secret_key = "super_secret_key_change_me"  # Needed for flash messages

# Ensure the upload folder exists
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

def allowed_file(filename):
    """Checks if the file extension is allowed."""
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

@app.route('/')
def index():
    """Homepage"""
    return render_template('index.html')

@app.route('/about')
def info_about():
    """About the project page"""
    return render_template('info_about.html')

@app.route('/lesions')
def info_lesions():
    """Page describing the lesion types"""
    # Pass the details to the template
    return render_template('info_lesions.html', lesions=utils.CLASS_DETAILS)

@app.route('/predictor')
def predictor():
    """Page with the upload form."""
    return render_template('predictor.html')

@app.route('/predict', methods=['POST'])
def predict():
    """Handles the file upload and prediction."""
    if 'file' not in request.files:
        flash('No file part', 'error')
        return redirect(request.url)
    
    file = request.files['file']
    
    if file.filename == '':
        flash('No selected file', 'error')
        return redirect(request.url)
    
    if file and allowed_file(file.filename):
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        
        try:
            # Get prediction from our utils file
            prediction = utils.predict_lesion(filepath)
            
            if prediction:
                # Store prediction in session to pass to the result page
                session['prediction'] = prediction
                session['image_url'] = url_for('static', filename=f'uploads/{filename}')
                return redirect(url_for('result'))
            else:
                flash('Error during prediction.', 'error')
                return redirect(url_for('predictor'))

        except Exception as e:
            flash(f'An error occurred: {e}', 'error')
            return redirect(url_for('predictor'))
    
    else:
        flash('File type not allowed. Please upload a .png, .jpg, or .jpeg', 'error')
        return redirect(url_for('predictor'))

@app.route('/result')
def result():
    """Displays the prediction result."""
    prediction = session.get('prediction')
    image_url = session.get('image_url')
    
    if not prediction or not image_url:
        return redirect(url_for('predictor'))
        
    return render_template(
        'result.html',
        prediction=prediction,
        image_url=image_url
    )

if __name__ == '__main__':
    app.run(debug=True)