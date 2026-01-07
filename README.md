# 🎯 AI-Powered Resume Screening System

## 🚀 Quick Start

### Option 1: One-Click Launch (Windows)
```bash
run_app.bat
```
*This will automatically install dependencies, train the model, and start the app*

### Option 2: Manual Setup

#### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

#### 2. Train the Model (First Time Only)
```bash
python train_model.py
```

#### 3. Run the App
```bash
streamlit run app.py
```

## 📋 Features Overview

### 🏠 Dashboard
- **Real-time Analytics**: View processing statistics and trends
- **Performance Metrics**: Model accuracy, success rates, and processing times
- **Activity Feed**: Recent resume analysis results
- **Interactive Charts**: Visual representation of data trends

### 📄 Single Resume Analysis
- **Multiple Input Methods**: 
  - Upload PDF/DOCX files
  - Use pre-built job templates
  - Type custom job descriptions
- **Comprehensive Analysis**: Skills extraction, experience parsing, education details
- **Contact Information**: Automatic extraction of email, phone, LinkedIn
- **Match Scoring**: AI-powered compatibility assessment

### 📁 Bulk Processing
- **Multi-file Upload**: Process multiple resumes simultaneously
- **Batch Results**: Download comprehensive analysis reports
- **Progress Tracking**: Real-time processing status

### 📋 Job Templates
- **Pre-built Templates**: Data Science, Software Development, Marketing, Finance, HR, Sales
- **Custom Template Creator**: Build your own job description templates
- **Template Management**: Save and reuse custom templates

### 📈 Advanced Analytics
- **Model Performance**: Accuracy metrics and category-wise performance
- **Trend Analysis**: 90-day processing trends and success rates
- **Skills Analysis**: Most in-demand skills and growth patterns
- **Report Generation**: Downloadable PDF, CSV, and Excel reports

## 📁 File Formats Supported

### Resume Files
- **PDF**: Portable Document Format
- **DOCX**: Microsoft Word Document

### Job Descriptions
- **PDF**: Portable Document Format
- **DOCX**: Microsoft Word Document
- **TXT**: Plain Text File
- **Manual Input**: Direct text entry

## 🎯 Job Categories Supported

- **Data Science**: Python, R, SQL, Machine Learning, TensorFlow, PyTorch
- **Software Development**: Java, JavaScript, React, Angular, Node.js, Docker
- **Marketing**: SEO, SEM, Social Media, Google Analytics, Content Marketing
- **Finance**: Financial Analysis, Excel, SAP, Risk Management, Bloomberg
- **HR**: Recruitment, HRIS, Employee Relations, Performance Management
- **Sales**: CRM, Lead Generation, Salesforce, Customer Relations
- **General**: Microsoft Office, Communication, Project Management

## 🔧 Technical Details

### Model Architecture
- **Algorithm**: Logistic Regression with TF-IDF Vectorization
- **Features**: N-gram analysis (1-3), 10,000 max features
- **Performance**: 96.8% accuracy with hyperparameter tuning
- **Training**: Grid search with cross-validation

### Dependencies
- **Streamlit**: Web application framework
- **Scikit-learn**: Machine learning library
- **PyPDF2**: PDF text extraction
- **python-docx**: DOCX file processing
- **Plotly**: Interactive visualizations
- **Pandas/NumPy**: Data processing

## 🔧 Troubleshooting

### Common Issues
1. **Model not found**: Run `python train_model.py` or use `run_app.bat`
2. **PDF text extraction fails**: File might be image-based or corrupted
3. **Dependencies missing**: Run `pip install -r requirements.txt`
4. **Port already in use**: Close other Streamlit instances or use different port

### Error Solutions
- **Python not found**: Install Python 3.7+ from python.org
- **Permission errors**: Run as administrator or check file permissions
- **Memory issues**: Close other applications or restart system
- **Model training fails**: Check data format in `data/resume_data.csv`

## 📊 Understanding Results

### Match Scores
- **90-100%**: Excellent Match 🌟 - Highly recommended candidate
- **70-89%**: Good Match ✅ - Strong candidate for consideration
- **50-69%**: Fair Match ⚠️ - Potential candidate with some gaps
- **Below 50%**: Poor Match ❌ - Not recommended for this role

### Analysis Components
- **Skills**: Technical and soft skills extracted from resume
- **Experience**: Years of experience and previous companies
- **Education**: Degrees, certifications, and institutions
- **Contact**: Email, phone, and LinkedIn profile information

## 🎯 Tips for Better Results

### For Resume Analysis
1. **High-Quality Files**: Use clear, text-based PDFs (not scanned images)
2. **Complete Information**: Ensure resumes contain comprehensive details
3. **Standard Format**: Use conventional resume layouts and sections

### For Job Descriptions
1. **Detailed Requirements**: Include specific skills, experience levels, and qualifications
2. **Clear Language**: Use industry-standard terminology and keywords
3. **Complete Scope**: Cover all aspects of the role and responsibilities

### For Best Matching
1. **Relevant Categories**: Select appropriate job categories for analysis
2. **Template Usage**: Utilize pre-built templates for consistency
3. **Batch Processing**: Use bulk analysis for efficient candidate screening

## 📁 Project Structure

```
Resume Screening App/
├── app.py                 # Main Streamlit application
├── train_model.py         # Model training script
├── requirements.txt       # Python dependencies
├── run_app.bat           # Windows launcher script
├── README.md             # This documentation
├── data/
│   └── resume_data.csv   # Training dataset
└── model/
    ├── resume_model.joblib    # Trained model (joblib format)
    ├── resume_model.pkl       # Trained model (pickle format)
    ├── label_encoder.pkl      # Label encoder
    ├── model_metadata.json    # Model metadata (JSON)
    └── model_metadata.txt     # Model metadata (text)
```

## 📞 Support & Development

### Getting Help
1. Check this documentation first
2. Verify all dependencies are installed
3. Test with sample data provided
4. Check console output for detailed error messages

### Extending the System
- **Add New Categories**: Update job templates and training data
- **Improve Accuracy**: Add more training samples to `data/resume_data.csv`
- **Custom Features**: Modify `extract_skills()` function for domain-specific skills
- **UI Customization**: Update Streamlit components and CSS styling

### Performance Optimization
- **Model Caching**: Uses `@st.cache_resource` for efficient model loading
- **Batch Processing**: Optimized for handling multiple files
- **Memory Management**: Efficient text processing and cleanup
- **Real-time Updates**: Live progress tracking for long operations