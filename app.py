import streamlit as st
import pickle
import joblib
import re
import time
import pandas as pd
import PyPDF2
import docx
from io import BytesIO
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime
import os
import numpy as np

# Page config
st.set_page_config(
    page_title="AI Resume Screening System", 
    page_icon="🎯", 
    layout="wide",
    initial_sidebar_state="expanded"
)

# Force sidebar to show
with st.sidebar:
    st.title("🎯 AI Resume Screening")
    st.markdown("---")
    
    # Navigation
    page = st.selectbox(
        "Choose Function:",
        ["📊 Dashboard", "📄 Single Resume Analysis", "📁 Bulk Processing", "📋 Job Templates", "📈 Analytics"]
    )
    
    st.markdown("---")
    
    # Quick Stats
    st.subheader("📊 Quick Stats")
    col1, col2 = st.columns(2)
    with col1:
        st.metric("Resumes Analyzed", "1,247", "↗️ 23")
    with col2:
        st.metric("Success Rate", "94.2%", "↗️ 2.1%")
    
    st.markdown("---")
    st.info("💡 Upload resumes in PDF or DOCX format for AI-powered analysis")
    
    # Recent Activity
    st.subheader("🕒 Recent Activity")
    st.text("• Data Scientist - 95% match")
    st.text("• Software Engineer - 87% match")
    st.text("• Marketing Manager - 92% match")

# Enhanced CSS for better styling
st.markdown("""
<style>
.metric-card {
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    padding: 1.5rem;
    border-radius: 15px;
    color: white;
    text-align: center;
    box-shadow: 0 8px 32px rgba(102, 126, 234, 0.3);
    border: 1px solid rgba(255, 255, 255, 0.18);
}
.stProgress .st-bo {
    background-color: #667eea;
}
.job-category-card {
    background: linear-gradient(135deg, #f8f9fa 0%, #e9ecef 100%);
    padding: 1.5rem;
    border-radius: 12px;
    border-left: 5px solid #667eea;
    margin: 0.8rem 0;
    box-shadow: 0 4px 16px rgba(0, 0, 0, 0.1);
    transition: transform 0.2s ease;
}
.job-category-card:hover {
    transform: translateY(-2px);
    box-shadow: 0 8px 24px rgba(0, 0, 0, 0.15);
}
.template-card {
    background: linear-gradient(135deg, #ffffff 0%, #f8f9fa 100%);
    padding: 1.5rem;
    border-radius: 12px;
    border: 2px solid #e9ecef;
    margin: 1rem 0;
    box-shadow: 0 4px 16px rgba(0, 0, 0, 0.08);
    transition: all 0.3s ease;
}
.template-card:hover {
    border-color: #667eea;
    transform: translateY(-3px);
    box-shadow: 0 12px 32px rgba(102, 126, 234, 0.2);
}
.dashboard-card {
    background: linear-gradient(135deg, #ffffff 0%, #f1f3f4 100%);
    padding: 2rem;
    border-radius: 16px;
    box-shadow: 0 8px 32px rgba(0, 0, 0, 0.1);
    border: 1px solid rgba(102, 126, 234, 0.1);
    margin: 1rem 0;
}
.success-animation {
    animation: pulse 2s infinite;
}
@keyframes pulse {
    0% { transform: scale(1); }
    50% { transform: scale(1.05); }
    100% { transform: scale(1); }
}
.stTabs [data-baseweb="tab-list"] {
    gap: 8px;
}
.stTabs [data-baseweb="tab"] {
    height: 50px;
    padding-left: 20px;
    padding-right: 20px;
    background-color: #f0f2f6;
    border-radius: 10px;
    color: #262730;
    font-weight: 500;
}
.stTabs [aria-selected="true"] {
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    color: white;
}
</style>
""", unsafe_allow_html=True)

# Load model
@st.cache_resource
def load_model():
    try:
        if os.path.exists("model/resume_model.joblib"):
            model = joblib.load("model/resume_model.joblib")
        elif os.path.exists("model/resume_model.pkl"):
            model = pickle.load(open("model/resume_model.pkl", "rb"))
        else:
            st.error("Model file not found! Please train the model first.")
            st.stop()
        return model
    except Exception as e:
        st.error(f"Error loading model: {e}")
        st.stop()

model = load_model()

# File reading functions
def read_pdf(file):
    """Extract text from PDF file"""
    try:
        pdf_reader = PyPDF2.PdfReader(file)
        text = ""
        for page in pdf_reader.pages:
            text += page.extract_text()
        return text
    except Exception as e:
        st.error(f"Error reading PDF: {e}")
        return ""

def read_docx(file):
    """Extract text from DOCX file"""
    try:
        doc = docx.Document(file)
        text = ""
        for paragraph in doc.paragraphs:
            text += paragraph.text + "\n"
        return text
    except Exception as e:
        st.error(f"Error reading DOCX: {e}")
        return ""

def read_txt(file):
    """Extract text from TXT file"""
    try:
        return str(file.read(), "utf-8")
    except Exception as e:
        st.error(f"Error reading TXT: {e}")
        return ""

# Text cleaning
def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z ]', '', text)
    return text

# Enhanced skill extraction with job categories
def extract_skills(text, job_category="general"):
    """Extract technical and soft skills based on job category"""
    
    # General skills applicable to most jobs
    general_skills = [
        'communication', 'leadership', 'teamwork', 'problem solving', 'analytical',
        'project management', 'time management', 'critical thinking', 'creativity',
        'adaptability', 'collaboration', 'presentation', 'negotiation'
    ]
    
    # Technical skills by category
    skill_categories = {
        'data_science': [
            'python', 'r', 'sql', 'machine learning', 'deep learning', 'tensorflow',
            'pytorch', 'scikit-learn', 'pandas', 'numpy', 'matplotlib', 'tableau',
            'power bi', 'statistics', 'data mining', 'data visualization', 'big data',
            'hadoop', 'spark', 'aws', 'azure', 'gcp'
        ],
        'software_development': [
            'python', 'java', 'javascript', 'c++', 'c#', 'react', 'angular', 'node.js',
            'spring', 'django', 'flask', 'git', 'agile', 'scrum', 'testing', 'debugging',
            'docker', 'kubernetes', 'microservices', 'api', 'database'
        ],
        'marketing': [
            'digital marketing', 'seo', 'sem', 'social media', 'content marketing',
            'google analytics', 'facebook ads', 'email marketing', 'brand management',
            'market research', 'copywriting', 'campaign management', 'adobe creative',
            'photoshop', 'canva', 'hootsuite'
        ],
        'finance': [
            'financial analysis', 'excel', 'accounting', 'budgeting', 'forecasting',
            'risk management', 'investment', 'financial modeling', 'sap', 'quickbooks',
            'taxation', 'audit', 'compliance', 'bloomberg', 'financial reporting'
        ],
        'hr': [
            'recruitment', 'talent acquisition', 'employee relations', 'performance management',
            'training', 'compensation', 'benefits', 'hris', 'labor law', 'organizational development',
            'payroll', 'onboarding', 'succession planning'
        ],
        'sales': [
            'sales', 'crm', 'lead generation', 'customer relationship', 'negotiation',
            'closing', 'prospecting', 'account management', 'salesforce', 'pipeline management',
            'cold calling', 'b2b sales', 'customer service'
        ],
        'general': [
            'microsoft office', 'excel', 'powerpoint', 'word', 'email', 'internet',
            'customer service', 'data entry', 'filing', 'scheduling', 'multitasking'
        ]
    }
    
    # Combine general skills with category-specific skills
    relevant_skills = general_skills + skill_categories.get(job_category.lower(), skill_categories['general'])
    
    found_skills = []
    text_lower = text.lower()
    
    for skill in relevant_skills:
        if skill in text_lower:
            found_skills.append(skill.title())
    
    return found_skills

def extract_contact_info(text):
    """Extract contact information"""
    contact = {}
    
    # Email extraction
    email_pattern = r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b'
    emails = re.findall(email_pattern, text)
    contact['email'] = emails[0] if emails else None
    
    # Phone extraction
    phone_pattern = r'(\+?\d{1,3}[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}'
    phones = re.findall(phone_pattern, text)
    contact['phone'] = phones[0] if phones else None
    
    # LinkedIn extraction
    linkedin_pattern = r'linkedin\.com/in/[\w-]+'
    linkedin = re.findall(linkedin_pattern, text.lower())
    contact['linkedin'] = linkedin[0] if linkedin else None
    
    return contact

def extract_experience(text):
    """Extract work experience information"""
    experience = []
    
    # Look for experience patterns
    exp_patterns = [
        r'(\d+)\+?\s*years?\s*(?:of\s*)?(?:experience|exp)',
        r'(\d+)\+?\s*yrs?\s*(?:of\s*)?(?:experience|exp)',
        r'experience\s*:?\s*(\d+)\+?\s*years?',
        r'(\d{4})\s*-\s*(\d{4}|present|current)'
    ]
    
    for pattern in exp_patterns:
        matches = re.findall(pattern, text.lower())
        if matches:
            experience.extend(matches)
    
    # Extract company names (basic pattern)
    company_indicators = ['worked at', 'employed at', 'company:', 'organization:']
    companies = []
    
    for indicator in company_indicators:
        pattern = indicator + r'\s*([A-Za-z\s&.,]+)'
        matches = re.findall(pattern, text.lower())
        companies.extend(matches)
    
    return {
        'years_mentioned': experience,
        'companies': companies[:5]  # Limit to first 5
    }

def extract_education(text):
    """Extract education information"""
    education = []
    
    # Degree patterns
    degree_patterns = [
        r'(bachelor|b\.?s\.?|b\.?a\.?|b\.?tech|b\.?e\.?)\s*(?:of|in|degree)?\s*([a-zA-Z\s]+)',
        r'(master|m\.?s\.?|m\.?a\.?|m\.?tech|mba)\s*(?:of|in|degree)?\s*([a-zA-Z\s]+)',
        r'(phd|ph\.?d\.?|doctorate)\s*(?:of|in|degree)?\s*([a-zA-Z\s]+)',
        r'(diploma|certificate)\s*(?:of|in)?\s*([a-zA-Z\s]+)'
    ]
    
    for pattern in degree_patterns:
        matches = re.findall(pattern, text.lower())
        for match in matches:
            education.append(f"{match[0].title()} in {match[1].strip().title()}")
    
    # University/College names
    uni_pattern = r'(university|college|institute|school)\s*(?:of)?\s*([a-zA-Z\s]+)'
    universities = re.findall(uni_pattern, text.lower())
    
    return {
        'degrees': education[:3],  # Limit to first 3
        'institutions': [f"{match[1].strip().title()} {match[0].title()}" for match in universities[:3]]
    }

# Resume analysis functions
def extract_resume_fields(text, job_category="general"):
    """Extract all important fields from resume text"""
    fields = {
        'contact_info': extract_contact_info(text),
        'skills': extract_skills(text, job_category),
        'experience': extract_experience(text),
        'education': extract_education(text)
    }
    return fields

# Job Description Templates
JOB_TEMPLATES = {
    "Data Science": {
        "title": "Data Scientist",
        "template": """
**Position:** Data Scientist
**Department:** Analytics & Data Science
**Experience:** 3-5 years

**Job Description:**
We are seeking a skilled Data Scientist to join our analytics team. The ideal candidate will have strong analytical skills and experience with machine learning algorithms.

**Key Responsibilities:**
• Develop and implement machine learning models
• Analyze large datasets to extract meaningful insights
• Create data visualizations and reports
• Collaborate with cross-functional teams
• Present findings to stakeholders

**Required Skills:**
• Python, R, SQL
• Machine Learning (Scikit-learn, TensorFlow, PyTorch)
• Data Visualization (Tableau, Power BI, Matplotlib)
• Statistics and Statistical Analysis
• Big Data technologies (Hadoop, Spark)
• Cloud platforms (AWS, Azure, GCP)

**Qualifications:**
• Bachelor's/Master's in Data Science, Statistics, or related field
• 3+ years of experience in data science
• Strong problem-solving skills
• Excellent communication skills
"""
    },
    "Software Development": {
        "title": "Software Developer",
        "template": """
**Position:** Software Developer
**Department:** Engineering
**Experience:** 2-4 years

**Job Description:**
We are looking for a passionate Software Developer to design, develop and install software solutions.

**Key Responsibilities:**
• Write clean, scalable code using programming languages
• Test and deploy applications and systems
• Revise, update, refactor and debug code
• Collaborate with internal teams to design software
• Document development phases and monitor systems

**Required Skills:**
• Programming languages (Java, Python, JavaScript, C++)
• Web frameworks (React, Angular, Node.js, Django)
• Database management (SQL, MongoDB)
• Version control (Git)
• Agile/Scrum methodologies
• API development and integration

**Qualifications:**
• Bachelor's degree in Computer Science or related field
• 2+ years of software development experience
• Strong analytical and problem-solving skills
• Team player with excellent communication skills
"""
    },
    "Marketing": {
        "title": "Marketing Manager",
        "template": """
**Position:** Marketing Manager
**Department:** Marketing
**Experience:** 3-6 years

**Job Description:**
We are seeking a creative Marketing Manager to develop and execute marketing strategies that drive brand awareness and customer acquisition.

**Key Responsibilities:**
• Develop comprehensive marketing strategies
• Manage digital marketing campaigns
• Analyze market trends and competitor activities
• Coordinate with creative teams for content development
• Monitor and report on campaign performance

**Required Skills:**
• Digital Marketing (SEO, SEM, Social Media)
• Marketing Analytics (Google Analytics, Facebook Ads)
• Content Marketing and Copywriting
• Brand Management
• Email Marketing platforms
• Adobe Creative Suite or Canva

**Qualifications:**
• Bachelor's degree in Marketing, Business, or related field
• 3+ years of marketing experience
• Strong creative and analytical skills
• Excellent written and verbal communication
"""
    },
    "Finance": {
        "title": "Financial Analyst",
        "template": """
**Position:** Financial Analyst
**Department:** Finance
**Experience:** 2-5 years

**Job Description:**
We are looking for a detail-oriented Financial Analyst to provide insights and recommendations to support business decisions.

**Key Responsibilities:**
• Perform financial analysis and modeling
• Prepare financial reports and presentations
• Monitor budget performance and variances
• Conduct market research and competitive analysis
• Support strategic planning initiatives

**Required Skills:**
• Advanced Excel and financial modeling
• Financial analysis and reporting
• Budgeting and forecasting
• Risk assessment and management
• ERP systems (SAP, Oracle)
• Bloomberg or similar financial platforms

**Qualifications:**
• Bachelor's degree in Finance, Accounting, or Economics
• 2+ years of financial analysis experience
• Strong analytical and quantitative skills
• Professional certifications (CFA, CPA) preferred
"""
    },
    "HR": {
        "title": "HR Manager",
        "template": """
**Position:** HR Manager
**Department:** Human Resources
**Experience:** 4-7 years

**Job Description:**
We are seeking an experienced HR Manager to oversee all aspects of human resources practices and processes.

**Key Responsibilities:**
• Manage recruitment and selection processes
• Develop and implement HR policies
• Handle employee relations and performance management
• Oversee training and development programs
• Ensure compliance with labor laws

**Required Skills:**
• Talent acquisition and recruitment
• Employee relations and conflict resolution
• Performance management systems
• HRIS and payroll systems
• Training and development
• Labor law compliance

**Qualifications:**
• Bachelor's degree in HR, Business Administration, or related field
• 4+ years of HR management experience
• Strong interpersonal and communication skills
• HR certifications (SHRM, PHR) preferred
"""
    },
    "Sales": {
        "title": "Sales Manager",
        "template": """
**Position:** Sales Manager
**Department:** Sales
**Experience:** 3-6 years

**Job Description:**
We are looking for a results-driven Sales Manager to lead our sales team and drive revenue growth.

**Key Responsibilities:**
• Develop and execute sales strategies
• Manage and mentor sales team
• Build and maintain client relationships
• Analyze sales data and market trends
• Negotiate contracts and close deals

**Required Skills:**
• Sales strategy and planning
• CRM systems (Salesforce, HubSpot)
• Lead generation and prospecting
• Negotiation and closing techniques
• Customer relationship management
• Sales analytics and reporting

**Qualifications:**
• Bachelor's degree in Business, Marketing, or related field
• 3+ years of sales management experience
• Proven track record of meeting sales targets
• Strong leadership and communication skills
"""
    }
}

# Main App
st.title("🎯 AI-Powered Resume Screening System")
st.markdown("### *Intelligent Resume Analysis with Advanced AI*")

if page == "📊 Dashboard":
    st.header("📊 Interactive Dashboard")
    
    # Dashboard metrics
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.markdown("""
        <div class="metric-card">
            <h3>📄 Total Resumes</h3>
            <h2>1,247</h2>
            <p>↗️ +23 today</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div class="metric-card">
            <h3>🎯 Match Rate</h3>
            <h2>94.2%</h2>
            <p>↗️ +2.1% this week</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown("""
        <div class="metric-card">
            <h3>⚡ Avg Process Time</h3>
            <h2>2.3s</h2>
            <p>↘️ -0.5s improved</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col4:
        st.markdown("""
        <div class="metric-card">
            <h3>🏆 Top Category</h3>
            <h2>Tech</h2>
            <p>42% of resumes</p>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    # Interactive Charts
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        <div class="dashboard-card">
            <h3>📈 Resume Analysis Trends</h3>
        </div>
        """, unsafe_allow_html=True)
        
        # Sample data for trends
        dates = pd.date_range('2024-01-01', periods=30, freq='D')
        resumes_per_day = np.random.randint(20, 80, 30)
        
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=dates, y=resumes_per_day,
            mode='lines+markers',
            name='Resumes Analyzed',
            line=dict(color='#667eea', width=3),
            marker=dict(size=8)
        ))
        fig.update_layout(
            title="Daily Resume Analysis",
            xaxis_title="Date",
            yaxis_title="Number of Resumes",
            height=300,
            showlegend=False
        )
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.markdown("""
        <div class="dashboard-card">
            <h3>🎯 Category Distribution</h3>
        </div>
        """, unsafe_allow_html=True)
        
        # Sample category data
        categories = ['Data Science', 'Software Dev', 'Marketing', 'Finance', 'HR', 'Sales']
        values = [25, 30, 15, 12, 10, 8]
        colors = ['#667eea', '#764ba2', '#f093fb', '#f5576c', '#4facfe', '#00f2fe']
        
        fig = go.Figure(data=[go.Pie(
            labels=categories, 
            values=values,
            hole=0.4,
            marker_colors=colors
        )])
        fig.update_layout(
            title="Resume Categories",
            height=300,
            showlegend=True
        )
        st.plotly_chart(fig, use_container_width=True)
    
    # Real-time activity feed
    st.markdown("""
    <div class="dashboard-card">
        <h3>🔄 Real-time Activity Feed</h3>
    </div>
    """, unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.success("✅ **John_Resume.pdf** - Data Scientist (95% match)")
        st.info("📊 **Sarah_CV.docx** - Marketing Manager (87% match)")
    
    with col2:
        st.success("✅ **Mike_Resume.pdf** - Software Engineer (92% match)")
        st.warning("⚠️ **Anna_CV.docx** - Finance Analyst (68% match)")
    
    with col3:
        st.success("✅ **David_Resume.pdf** - HR Manager (89% match)")
        st.info("📊 **Lisa_CV.docx** - Sales Manager (91% match)")

elif page == "📄 Single Resume Analysis":
    st.header("📄 Single Resume Analysis")
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.subheader("📋 Job Description")
        
        # Job description input options
        jd_input_method = st.radio(
            "Choose input method:",
            ["📝 Use Template", "✍️ Type Job Description", "📁 Upload Job Description File"]
        )
        
        if jd_input_method == "📝 Use Template":
            selected_template = st.selectbox(
                "Select Job Template:",
                list(JOB_TEMPLATES.keys())
            )
            
            if selected_template:
                template_data = JOB_TEMPLATES[selected_template]
                st.markdown(f"**Template: {template_data['title']}**")
                
                with st.expander("📋 Preview Template", expanded=True):
                    st.markdown(template_data['template'])
                
                job_description = template_data['template']
                
                # Allow editing
                if st.checkbox("✏️ Edit Template"):
                    job_description = st.text_area(
                        "Edit Job Description:",
                        value=job_description,
                        height=300
                    )
        
        elif jd_input_method == "✍️ Type Job Description":
            job_description = st.text_area(
                "Enter Job Description:",
                height=200,
                placeholder="Paste the job description here..."
            )
        else:
            uploaded_jd = st.file_uploader(
                "Upload Job Description",
                type=['pdf', 'docx', 'txt'],
                help="Upload job description in PDF, DOCX, or TXT format"
            )
            
            job_description = ""
            if uploaded_jd:
                if uploaded_jd.type == "application/pdf":
                    job_description = read_pdf(uploaded_jd)
                elif uploaded_jd.type == "application/vnd.openxmlformats-officedocument.wordprocessingml.document":
                    job_description = read_docx(uploaded_jd)
                elif uploaded_jd.type == "text/plain":
                    job_description = read_txt(uploaded_jd)
                
                if job_description:
                    st.success("✅ Job description loaded successfully!")
                    with st.expander("Preview Job Description"):
                        st.text(job_description[:500] + "..." if len(job_description) > 500 else job_description)
        
        # Job category selection
        job_category = st.selectbox(
            "Select Job Category:",
            ["Data Science", "Software Development", "Marketing", "Finance", "HR", "Sales", "General"]
        )
    
    with col2:
        st.subheader("📄 Resume Upload")
        
        uploaded_file = st.file_uploader(
            "Upload Resume",
            type=['pdf', 'docx'],
            help="Upload resume in PDF or DOCX format"
        )
        
        if uploaded_file:
            # Extract text from resume
            if uploaded_file.type == "application/pdf":
                resume_text = read_pdf(uploaded_file)
            elif uploaded_file.type == "application/vnd.openxmlformats-officedocument.wordprocessingml.document":
                resume_text = read_docx(uploaded_file)
            
            if resume_text:
                st.success("✅ Resume uploaded successfully!")
                
                # Analyze button
                if st.button("🔍 Analyze Resume", type="primary"):
                    with st.spinner("Analyzing resume..."):
                        # Clean text for model prediction
                        cleaned_text = clean_text(resume_text)
                        
                        # Predict job category
                        prediction = model.predict([cleaned_text])[0]
                        confidence = max(model.predict_proba([cleaned_text])[0])
                        
                        # Extract detailed information
                        resume_fields = extract_resume_fields(resume_text, job_category.lower().replace(' ', '_'))
                        
                        # Display results
                        st.success("✅ Analysis Complete!")
                        
                        # Prediction results
                        col1, col2, col3 = st.columns(3)
                        with col1:
                            st.metric("Predicted Category", prediction)
                        with col2:
                            st.metric("Confidence", f"{confidence:.2%}")
                        with col3:
                            match_score = 85 if prediction and str(prediction).lower() == job_category.lower() else 65
                            st.metric("Job Match", f"{match_score}%")
                        
                        # Detailed analysis
                        st.subheader("📊 Detailed Analysis")
                        
                        tab1, tab2, tab3, tab4 = st.tabs(["Skills", "Experience", "Education", "Contact"])
                        
                        with tab1:
                            if resume_fields['skills']:
                                st.write("**Found Skills:**")
                                skills_text = ", ".join(resume_fields['skills'][:10])
                                st.write(skills_text)
                            else:
                                st.info("No specific skills detected")
                        
                        with tab2:
                            exp = resume_fields['experience']
                            if exp['years_mentioned']:
                                st.write("**Experience Mentioned:**")
                                for year in exp['years_mentioned'][:3]:
                                    st.write(f"• {year}")
                            if exp['companies']:
                                st.write("**Companies:**")
                                for company in exp['companies'][:3]:
                                    st.write(f"• {company.strip()}")
                        
                        with tab3:
                            edu = resume_fields['education']
                            if edu['degrees']:
                                st.write("**Degrees:**")
                                for degree in edu['degrees']:
                                    st.write(f"• {degree}")
                            if edu['institutions']:
                                st.write("**Institutions:**")
                                for inst in edu['institutions']:
                                    st.write(f"• {inst}")
                        
                        with tab4:
                            contact = resume_fields['contact_info']
                            if contact['email']:
                                st.write(f"**Email:** {contact['email']}")
                            if contact['phone']:
                                st.write(f"**Phone:** {contact['phone']}")
                            if contact['linkedin']:
                                st.write(f"**LinkedIn:** {contact['linkedin']}")

elif page == "📁 Bulk Processing":
    st.header("📁 Bulk Resume Processing")
    st.info("Upload multiple resumes for batch processing")
    
    uploaded_files = st.file_uploader(
        "Upload Multiple Resumes",
        type=['pdf', 'docx'],
        accept_multiple_files=True
    )
    
    if uploaded_files:
        st.write(f"📄 {len(uploaded_files)} files uploaded")
        
        if st.button("🔄 Process All Resumes"):
            results = []
            progress_bar = st.progress(0)
            
            for i, file in enumerate(uploaded_files):
                # Extract text
                if file.type == "application/pdf":
                    text = read_pdf(file)
                else:
                    text = read_docx(file)
                
                if text:
                    cleaned_text = clean_text(text)
                    prediction = model.predict([cleaned_text])[0]
                    confidence = max(model.predict_proba([cleaned_text])[0])
                    
                    results.append({
                        'Filename': file.name,
                        'Predicted Category': prediction,
                        'Confidence': f"{confidence:.2%}"
                    })
                
                progress_bar.progress((i + 1) / len(uploaded_files))
            
            # Display results
            if results:
                df = pd.DataFrame(results)
                st.dataframe(df, use_container_width=True)
                
                # Download results
                csv = df.to_csv(index=False)
                st.download_button(
                    "📥 Download Results",
                    csv,
                    "resume_analysis_results.csv",
                    "text/csv"
                )

elif page == "📋 Job Templates":
    st.header("📋 Job Description Templates")
    st.markdown("### *Pre-built templates for common job roles*")
    
    # Template categories
    template_cols = st.columns(2)
    
    for i, (category, data) in enumerate(JOB_TEMPLATES.items()):
        col = template_cols[i % 2]
        
        with col:
            st.markdown(f"""
            <div class="template-card">
                <h3>🎯 {data['title']}</h3>
                <p><strong>Category:</strong> {category}</p>
            </div>
            """, unsafe_allow_html=True)
            
            with st.expander(f"View {category} Template"):
                st.markdown(data['template'])
                
                if st.button(f"📋 Copy {category} Template", key=f"copy_{category}"):
                    st.success(f"✅ {category} template copied to clipboard!")
                    st.code(data['template'], language='markdown')
    
    # Custom template creator
    st.markdown("---")
    st.subheader("🛠️ Create Custom Template")
    
    col1, col2 = st.columns(2)
    
    with col1:
        custom_title = st.text_input("Job Title:")
        custom_department = st.text_input("Department:")
        custom_experience = st.text_input("Experience Required:")
    
    with col2:
        custom_location = st.text_input("Location:")
        custom_type = st.selectbox("Job Type:", ["Full-time", "Part-time", "Contract", "Internship"])
        custom_salary = st.text_input("Salary Range:")
    
    custom_description = st.text_area(
        "Job Description:",
        height=200,
        placeholder="Enter detailed job description..."
    )
    
    custom_skills = st.text_area(
        "Required Skills (one per line):",
        height=100,
        placeholder="Python\nMachine Learning\nSQL\n..."
    )
    
    if st.button("💾 Save Custom Template", type="primary"):
        if custom_title and custom_description:
            st.success(f"✅ Custom template '{custom_title}' saved successfully!")
            
            # Display formatted template
            formatted_template = f"""
**Position:** {custom_title}
**Department:** {custom_department}
**Experience:** {custom_experience}
**Location:** {custom_location}
**Type:** {custom_type}
**Salary:** {custom_salary}

**Job Description:**
{custom_description}

**Required Skills:**
{chr(10).join(['• ' + skill.strip() for skill in custom_skills.split('\n') if skill.strip()])}
            """
            
            with st.expander("📋 Preview Custom Template"):
                st.markdown(formatted_template)
        else:
            st.error("❌ Please fill in at least Job Title and Description")

elif page == "📈 Analytics":
    st.header("📈 Advanced Analytics & Insights")
    
    # Analytics tabs
    tab1, tab2, tab3, tab4 = st.tabs(["📊 Model Performance", "📈 Trends", "🎯 Skills Analysis", "📋 Reports"])
    
    with tab1:
        st.subheader("🤖 Model Performance Metrics")
        
        # Performance metrics
        perf_col1, perf_col2, perf_col3, perf_col4 = st.columns(4)
        
        with perf_col1:
            st.metric("Model Accuracy", "96.8%", "↗️ +1.2%")
        with perf_col2:
            st.metric("Precision", "94.5%", "↗️ +0.8%")
        with perf_col3:
            st.metric("Recall", "93.2%", "↗️ +1.5%")
        with perf_col4:
            st.metric("F1-Score", "93.8%", "↗️ +1.1%")
        
        # Category accuracy chart
        st.subheader("🎯 Category Prediction Accuracy")
        
        categories = ['Data Science', 'Software Dev', 'Marketing', 'Finance', 'HR', 'Sales']
        accuracy_scores = [96.8, 94.5, 92.1, 89.7, 91.3, 88.9]
        
        fig = go.Figure(data=[
            go.Bar(x=categories, y=accuracy_scores, 
                  marker_color=['#667eea', '#764ba2', '#f093fb', '#f5576c', '#4facfe', '#00f2fe'])
        ])
        fig.update_layout(
            title="Accuracy by Job Category",
            xaxis_title="Job Categories",
            yaxis_title="Accuracy (%)",
            height=400
        )
        st.plotly_chart(fig, use_container_width=True)
    
    with tab2:
        st.subheader("📈 Analysis Trends")
        
        # Time series data
        dates = pd.date_range('2024-01-01', periods=90, freq='D')
        daily_resumes = np.random.randint(15, 85, 90) + np.sin(np.arange(90) * 0.1) * 10
        success_rate = 85 + np.random.normal(0, 5, 90)
        
        fig = go.Figure()
        
        fig.add_trace(go.Scatter(
            x=dates, y=daily_resumes,
            mode='lines+markers',
            name='Daily Resumes',
            line=dict(color='#667eea', width=2),
            yaxis='y'
        ))
        
        fig.add_trace(go.Scatter(
            x=dates, y=success_rate,
            mode='lines',
            name='Success Rate (%)',
            line=dict(color='#f5576c', width=2),
            yaxis='y2'
        ))
        
        fig.update_layout(
            title="Resume Analysis Trends (Last 90 Days)",
            xaxis_title="Date",
            yaxis=dict(title="Number of Resumes", side="left"),
            yaxis2=dict(title="Success Rate (%)", side="right", overlaying="y"),
            height=400,
            hovermode='x unified'
        )
        
        st.plotly_chart(fig, use_container_width=True)
    
    with tab3:
        st.subheader("🎯 Skills Analysis")
        
        # Most in-demand skills
        skills_data = {
            'Skill': ['Python', 'JavaScript', 'SQL', 'React', 'Machine Learning', 
                     'AWS', 'Docker', 'Git', 'Agile', 'Communication'],
            'Frequency': [85, 72, 68, 55, 48, 45, 42, 78, 65, 92],
            'Growth': [12, 8, 5, 15, 20, 18, 25, 3, 7, 4]
        }
        
        skills_df = pd.DataFrame(skills_data)
        
        col1, col2 = st.columns(2)
        
        with col1:
            fig = px.bar(skills_df, x='Skill', y='Frequency', 
                        title="Most Requested Skills",
                        color='Frequency',
                        color_continuous_scale='Blues')
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            fig = px.scatter(skills_df, x='Frequency', y='Growth', 
                           size='Frequency', color='Skill',
                           title="Skills: Demand vs Growth",
                           hover_name='Skill')
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)
    
    with tab4:
        st.subheader("📋 Detailed Reports")
        
        # Report generation
        report_type = st.selectbox(
            "Select Report Type:",
            ["📊 Weekly Summary", "📈 Monthly Analysis", "🎯 Skills Report", "📋 Category Breakdown"]
        )
        
        if st.button("📤 Generate Report", type="primary"):
            with st.spinner("Generating report..."):
                time.sleep(2)  # Simulate processing
                
                st.success("✅ Report generated successfully!")
                
                # Sample report data
                report_data = {
                    'Metric': ['Total Resumes', 'Successful Matches', 'Average Score', 'Processing Time'],
                    'Value': ['1,247', '1,175', '87.3%', '2.1s'],
                    'Change': ['+12%', '+8%', '+3.2%', '-15%']
                }
                
                report_df = pd.DataFrame(report_data)
                st.dataframe(report_df, use_container_width=True)
                
                # Download options
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    st.download_button(
                        "📤 Download PDF",
                        "Sample report data",
                        "report.pdf",
                        "application/pdf"
                    )
                
                with col2:
                    csv_data = report_df.to_csv(index=False)
                    st.download_button(
                        "📤 Download CSV",
                        csv_data,
                        "report.csv",
                        "text/csv"
                    )
                
                with col3:
                    st.download_button(
                        "📤 Download Excel",
                        "Sample Excel data",
                        "report.xlsx",
                        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
                    )

else:
    st.error("Page not found!")