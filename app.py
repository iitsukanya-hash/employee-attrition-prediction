## import all libraies 
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
from src.feature_engineering import create_tenure_features






## streamlit page configuration
st.set_page_config(
    page_title='Employee Attrition Intelligence',
    page_icon='📊',
    layout='wide'
)
st.markdown("""
<style>
[data-testid="stAppViewContainer"] {
    background-color: #F4F7FB;
}

[data-testid="stSidebar"] {
    background-color: #EAF1F8;
}

h1, h2, h3 {
    color: #173B67 !important;
}
[data-testid="stSidebar"] * {
    color: #173B67 !important;
}

.stApp {
    color: #263238;
}

[data-testid="stMetric"] {
    background-color: white;
    border: 1px solid #E2E8F0;
    padding: 18px;
    border-radius: 12px;
}

.kpi-card {
    padding: 18px;
    border-radius: 12px;
    color: white;
    min-height: 115px;
    box-shadow: 0 3px 8px rgba(0,0,0,0.10);
}

.kpi-label {
    font-size: 14px;
    font-weight: 600;
}

.kpi-value {
    font-size: 28px;
    font-weight: bold;
    margin-top: 12px;
}
</style>
""", unsafe_allow_html=True)

### load trained model
@st.cache_resource
def load_model():
    model=joblib.load(
        'models/best_attrition_model.joblib'
    )
    return model





## load dataset
@st.cache_data
def load_data():
    df=pd.read_csv(
        'data/raw/Palo Alto Networks.csv'
    )
    return df
model=load_model()
df=load_data()
original_df=df.copy()
original_X=original_df.drop('Attrition',axis=1)






## feature engineering
df=create_tenure_features(df)




## prepare features
X=df.drop('Attrition',axis=1)



## predict attrition probablity
probablities=model.predict_proba(X)[:,1]






## risk scoring
risk_report=pd.DataFrame()
risk_report['Employee_ID']=range(1,len(df)+1)
risk_report['Risk_Percentage']=probablities*100
risk_report['Risk_Category']=np.where(
    risk_report['Risk_Percentage']<30,
    'Low',
    np.where(
        risk_report['Risk_Percentage']<=60,
        'Medium',
        'High'
    )
)
risk_report['Department']=df['Department'].values
risk_report['JobRole']=df['JobRole'].values

st.sidebar.title('Employee Intelligence')
st.sidebar.caption('HR Analytics Platform')
page=st.sidebar.radio(
    'Navigation',
    [
        'Dashboard',
        'Employees',
        'New Employee',
        'Risk Analysis',
        'SHAP Explainability',
        'What-if Simulator'
    ]
)
if page=='Dashboard':
    st.title('Employee Attrition Intelligence')
    st.caption('HR Analytics| Workforce Risk Dashboard')

    




## kpi metrics
    total_employees=len(risk_report)
    high_risk=(
    risk_report['Risk_Category']=='High'
).sum()
    medium_risk=(risk_report['Risk_Category']=='Medium').sum()
    low_risk=(risk_report['Risk_Category']=='Low').sum()
    average_risk=risk_report['Risk_Percentage'].mean()
    col1,col2,col3,col4,col5=st.columns(5)

    cards = [
    (col1, "Total Employees", f"{total_employees:,}", "#173B67"),
    (col2, "High Risk", f"{high_risk:,}", "#D94B55"),
    (col3, "Medium Risk", f"{medium_risk:,}", "#E9A23B"),
    (col4, "Low Risk", f"{low_risk:,}", "#299B72"),
    (col5, "Average Risk", f"{average_risk:.2f}%", "#8064C8")
]

    for col, label, value, color in cards:
        with col:
            st.markdown(
            f"""
            <div class="kpi-card" style="background-color:{color};">
                <div class="kpi-label">{label}</div>
                <div class="kpi-value">{value}</div>
            </div>
            """,
            unsafe_allow_html=True
        )
    st.divider()






    ## Employee Risk Overview
    st.markdown(
    "<h2 style='text-align:center; color:#173B67;'>Employee Attrition Risk Distribution & Key Drivers</h2>",
    unsafe_allow_html=True
)

    col1, col2 = st.columns(2)

    # LEFT: Employee Risk Distribution
    with col1:

        risk_counts = (
            risk_report['Risk_Category']
            .value_counts()
            .reindex(['Low', 'Medium', 'High'], fill_value=0)
        )

        fig, ax = plt.subplots(figsize=(7, 6.2))

        risk_counts.plot(
            kind='bar',
            color=['#299B72', '#E9A23B', '#D94B55'],
            ax=ax,
            width=0.55
        )

        ax.set_title('Employee Attrition Risk Distribution')
        ax.set_xlabel('Risk Category')
        ax.set_ylabel('Number of Employees')
        ax.bar_label(ax.containers[0], padding=4)

        plt.xticks(rotation=0)
        plt.tight_layout()

        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    # RIGHT: HR Analytics
    with col2:
       

        # Chart 1: Overtime Analysis
      

        overtime_risk = (
            df.assign(
                Risk_Percentage=risk_report['Risk_Percentage'].values
            )
            .groupby('OverTime')['Risk_Percentage']
            .mean()
            .reindex(['No', 'Yes'])
        )

        fig, ax = plt.subplots(figsize=(6, 2.5))

        overtime_risk.sort_values().plot(
            kind='barh',
            ax=ax,
            color=['#299B72', '#D94B55'],
            width=0.55
        )

        ax.set_title('Predicted Risk by Overtime')
        ax.set_xlabel('Average Risk (%)')
        ax.set_ylabel('OverTime')
        

        plt.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

        # Chart 2: Job Satisfaction Analysis
       

        satisfaction_risk = (
            df.assign(
                Risk_Percentage=risk_report['Risk_Percentage'].values
            )
            .groupby('JobSatisfaction')['Risk_Percentage']
            .mean()
            .sort_index()
        )

        fig, ax = plt.subplots(figsize=(6, 2.7))

        ax.plot(
            satisfaction_risk.index,
            satisfaction_risk.values,
            marker='o',
            linewidth=2.5,
            markersize=7,
            color='#8064C8'
        )

        ax.set_title('Predicted Risk by Job Satisfaction')
        ax.set_xlabel('Job Satisfaction (1–4)')
        ax.set_ylabel('Average Risk (%)')
        ax.set_xticks(satisfaction_risk.index)
        ax.grid(axis='y', alpha=0.3)

        plt.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    st.divider()






## department wise risk analysis
    st.markdown(
    "<h2 style='text-align: center;'>Department Wise Risk Analysis</h2>",
    unsafe_allow_html=True
)
    department_risk=(risk_report.groupby('Department').agg(
    Total_Employees=('Employee_ID','count'),
    Average_Risk=('Risk_Percentage','mean'),
    High_Risk_Employees=(
     'Risk_Category',lambda x: (x=='High').sum()
 )   
).reset_index())
    col1,col2=st.columns(2)
    with col1:
        fig,ax=plt.subplots(figsize=(7,5))
        department_risk.plot(
    x='Department',
    y='Average_Risk',
    kind='bar',
    ax=ax,
    legend=False,
    color='#173B67'
)
        ax.set_ylabel('Average Risk (%)')
        ax.set_title('Average Attrition Risk by Department')
        plt.xticks(rotation=30,ha='right')
        plt.tight_layout()
        st.pyplot(fig,use_container_width=True)
        plt.close(fig)
    with col2:

        department_high_risk = department_risk[
            ['Department', 'High_Risk_Employees']
        ].set_index('Department')

        fig, ax = plt.subplots(figsize=(7,5))

        department_high_risk.plot(
            kind='bar',
            ax=ax,
            legend=False,
            color='#D94B55',
            width=0.55
        )

        ax.set_title('High-Risk Employees by Department')
        ax.set_xlabel('Department')
        ax.set_ylabel('Number of Employees')
        plt.xticks(rotation=30,ha='right')
        plt.tight_layout()

        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    st.divider()







elif page == "Employees":
## individual employee risk profile
    st.subheader('Individual Employee Risk Profile')
    employee_id=st.selectbox(
    'Select Employee ID',
    risk_report['Employee_ID']
)
    employee=risk_report[risk_report['Employee_ID']==employee_id].iloc[0]
    col1,col2,col3,col4=st.columns(4)
    col1.metric(
    'Employee Risk',
    f"{employee['Risk_Percentage']:.2f}%"
)
    col2.metric(
    'Risk Category',employee['Risk_Category']
)
    col3.metric(
    'Department',employee['Department']
)
    col4.metric(
        'Job Role',
        employee['JobRole']
)
    st.divider()







elif page == "Risk Analysis":

    st.title("Employee Risk Analysis")

    st.write(
        "Analyze employee attrition risk across "
        "different departments and risk categories."
    )

    st.divider()

    # Department filter
    departments = ["All Departments"] + sorted(
        risk_report['Department'].dropna().unique().tolist()
    )

    selected_department = st.selectbox(
        "Select Department",
        departments
    )
    # job filter 
    job_roles=['All Roles']+sorted(
        risk_report['JobRole'].dropna().unique().tolist()
    )
    selected_role=st.selectbox(
        'Select Job Role',
        job_roles
    )

    # Risk category filter
    selected_risk_categories = st.multiselect(
        "Select Risk Categories",
        ["Low", "Medium", "High"],
        default=["Low", "Medium", "High"]
    )
    ## Risk threshold slider
    risk_threshold=st.slider(
        'Minimum Risk Threshold (%)',
        min_value=0,
        max_value=100,
        value=30,
        step=5
    )
    

    # Filter data
    filtered_risk = risk_report.copy()

    if selected_department != "All Departments":
        filtered_risk = filtered_risk[
            filtered_risk['Department'] == selected_department
        ]
    if selected_role!='All Roles':
        filtered_risk=filtered_risk[
           filtered_risk['JobRole']==selected_role
        ]
    filtered_risk = filtered_risk[
        filtered_risk['Risk_Category'].isin(
            selected_risk_categories
        )
    ]
    filtered_risk=filtered_risk[filtered_risk['Risk_Percentage']>=risk_threshold]

    st.divider()

    # Risk summary
    st.subheader("Risk Summary")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Total Employees",
        len(filtered_risk)
    )

    col2.metric(
        "High Risk Employees",
        len(
            filtered_risk[
                filtered_risk['Risk_Category'] == 'High'
            ]
        )
    )

    col3.metric(
        "Average Risk",
        f"{filtered_risk['Risk_Percentage'].mean():.2f}%"
        if len(filtered_risk) > 0 else "N/A"
    )
    st.divider()





    # Risk category distribution
    st.subheader("Risk Category Distribution")

    risk_counts = (
        filtered_risk['Risk_Category']
        .value_counts()
        .reindex(["Low", "Medium", "High"], fill_value=0)
    )

    st.bar_chart(risk_counts)

    st.divider()



    # Department-wise average risk
    st.subheader("Department-wise Average Risk")

    department_risk = (
        filtered_risk
        .groupby('Department')['Risk_Percentage']
        .mean()
        .sort_values(ascending=False)
    )

    st.bar_chart(department_risk)

    st.divider()
    #3 job role wise average risk
    st.subheader('Job Role-Wise Average Risk')
    role_risk=(
        filtered_risk
        .groupby('JobRole')['Risk_Percentage']
        .mean()
        .sort_values(ascending=False)
    )
    st.bar_chart(role_risk)

    # Employee risk details
    st.subheader("Employee Risk Details")

    st.dataframe(
        filtered_risk.sort_values(
            'Risk_Percentage',
            ascending=False
        ),
        use_container_width=True
    )




#### new employee prediction






elif page == "New Employee":

    ## New Employee Prediction
    st.subheader('New Employee Prediction')

    st.write(
        'Enter the new employee information '
        'to predict their attrition risk.'
    )

    ## Create input features
    with st.form('new_employee_form'):

        employee_details = {}

        st.write('Employee Information')

        ## Collect original employee features
        for column in original_X.columns:
            if column in original_X.select_dtypes(include=['object', 'str']).columns:

                options = sorted(
                    original_X[column].dropna().unique().tolist()
                )

                employee_details[column] = st.selectbox(
                    column,
                    options
                )

            else:

                minimum = int(original_X[column].min())
                maximum = int(original_X[column].max())

                default_value = int(
                    original_X[column].median()
                )

                employee_details[column] = st.number_input(
                    column,
                    min_value=minimum,
                    max_value=maximum,
                    value=default_value,
                    step=1
                )

        ## Submit button
        submit = st.form_submit_button(
            'Predict Attrition Risk'
        )

    ## Prediction after form submission
    if submit:

        ## Convert employee details into DataFrame
        new_employee = pd.DataFrame(
            [employee_details]
        )

        ## Apply feature engineering
        new_employee = create_tenure_features(new_employee)

        ## Arrange features in model training order
        new_employee = new_employee[X.columns]

        ## Save new employee for separate What-if analysis
        st.session_state['new_employee'] = new_employee.copy()
        st.session_state['new_employee_id'] = 'NEW-001'
     

        ## New employee SHAP explanation
        import shap

        background = X.sample(
            n=min(30, len(X)),
            random_state=42
        )

        ## Separate prediction function for new employee SHAP
        def predict_new_employee(data):

            data = pd.DataFrame(
                data,
                columns=X.columns
            )

            return model.predict_proba(data)

        ## Create SHAP explainer
        new_explainer = shap.KernelExplainer(
            predict_new_employee,
            background.to_numpy()
        )

        ## Calculate SHAP values
        new_shap_values = new_explainer.shap_values(
            new_employee,
            nsamples=100
        )

        ## Handle different SHAP output formats
        if isinstance(new_shap_values, list):

            new_employee_shap = np.asarray(
                new_shap_values[1]
            ).reshape(-1)

        else:

            new_shap_values = np.asarray(new_shap_values)

            if new_shap_values.ndim == 3:

                new_employee_shap = new_shap_values[0, :, 1]

            else:

                new_employee_shap = new_shap_values.reshape(-1)

        ## Create SHAP result DataFrame
        new_shap_result = pd.DataFrame({
            'Feature': X.columns,
            'new_SHAP_Value': new_employee_shap
        })

        ## Interpret feature impact
        new_shap_result['Impact'] = np.select(
            [
                new_shap_result['new_SHAP_Value'] > 0,
                new_shap_result['new_SHAP_Value'] < 0
            ],
            [
                'pushes prediction toward attrition',
                'pushes prediction away from attrition'
            ],
            default='no measurable contribution'
        )

        ## Calculate absolute impact
        new_shap_result['new_Absolute_Impact'] = (
            new_shap_result['new_SHAP_Value'].abs()
        )

        ## Sort features by importance
        new_shap_result = new_shap_result.sort_values(
            'new_Absolute_Impact',
            ascending=False
        )

        ## Display top 10 contributing features
        st.subheader('New Employee - Top 10 Contributing Features')

        st.dataframe(
            new_shap_result[
                ['Feature', 'new_SHAP_Value', 'Impact']
            ].head(10),
            use_container_width=True
        )

        ## SHAP bar chart
        fig, ax = plt.subplots(figsize=(9, 5))

        top_new_features = new_shap_result.head(10).sort_values(
            'new_SHAP_Value'
        )

        ax.barh(
            top_new_features['Feature'],
            top_new_features['new_SHAP_Value']
        )

        ax.set_xlabel('SHAP Value')
        ax.set_title('New Employee Feature Contribution')

        st.pyplot(fig)
        plt.close(fig)

        ## Predict new employee attrition risk
        new_probability = model.predict_proba(
            new_employee
        )[:, 1][0]

        new_risk = new_probability * 100

        ## Assign risk category
        if new_risk < 30:

            risk_category = 'Low'

        elif new_risk <= 60:

            risk_category = 'Medium'

        else:

            risk_category = 'High'

        ## Display prediction result
        st.subheader('New Employee Prediction Result')
        st.write(
    f"New Employee ID: **{st.session_state['new_employee_id']}**"
)

        col1, col2 = st.columns(2)

        ## Risk card color
        if risk_category == 'Low':

            risk_color = '#299B72'

        elif risk_category == 'Medium':

            risk_color = '#E9A23B'

        else:

            risk_color = '#D94B55'

        ## Display attrition risk
        with col1:

            st.markdown(
                f"""
                <div class="kpi-card" style="background-color:{risk_color};">
                    <div class="kpi-label">Attrition Risk</div>
                    <div class="kpi-value">{new_risk:.2f}%</div>
                </div>
                """,
                unsafe_allow_html=True
            )

        ## Display risk category
        with col2:

            st.markdown(
                f"""
                <div class="kpi-card" style="background-color:{risk_color};">
                    <div class="kpi-label">Risk Category</div>
                    <div class="kpi-value">{risk_category}</div>
                </div>
                """,
                unsafe_allow_html=True
            )

        st.success('New employee prediction completed')

        st.divider()







## SHAP Explainability
elif page == "SHAP Explainability":

    ## SHAP Explainability
    st.subheader('Employee Risk Explanation')

    st.write(
        'Understand which features influence '
        'the selected employee predicted attrition risk'
    )

    ## Select employee independently
    employee_type = st.radio(
    'Select Employee Type',
    ['Existing Employee', 'New Employee'],
    horizontal=True
)

    if employee_type == 'Existing Employee':

        employee_id = st.selectbox(
        'Select Employee ID for SHAP Explanation',
        risk_report['Employee_ID'],
        key='shap_employee_id'
    )

        employee_data = X.iloc[[employee_id - 1]].copy()

    else:

        if 'new_employee' in st.session_state:

            employee_data = st.session_state['new_employee'].copy()

            st.write(
            f"Selected Employee ID: **{st.session_state['new_employee_id']}**"
        )

        else:
            employee_data = None
            st.info('Submit a new employee profile first.')

    if st.button('Generate SHAP Explanation',
                 disabled=employee_data is None):

        import shap

        ## Background data
        background = X.sample(
            n=min(30, len(X)),
            random_state=42
        )

        ## Selected employee data


        ## Prediction function
        def predict_attrition(data):
            data = pd.DataFrame(data, columns=X.columns)
            return model.predict_proba(data)

        ## Create SHAP explainer
        explainer = shap.KernelExplainer(
            predict_attrition,
            background.to_numpy()
        )

        ## Calculate SHAP values
        shap_values = explainer.shap_values(
            employee_data,
            nsamples=100
        )

        ## Handle different SHAP output formats
        if isinstance(shap_values, list):

            employee_shap = np.asarray(
                shap_values[1]
            ).reshape(-1)

        else:

            shap_values = np.asarray(shap_values)

            if shap_values.ndim == 3:
                employee_shap = shap_values[0, :, 1]

            else:
                employee_shap = shap_values.reshape(-1)

        ## Create SHAP result DataFrame
        shap_result = pd.DataFrame({
            'Feature': X.columns,
            'SHAP_Value': employee_shap
        })

        ## Interpret feature impact
        shap_result['Impact'] = np.select(
            [
                shap_result['SHAP_Value'] > 0,
                shap_result['SHAP_Value'] < 0
            ],
            [
                'pushes prediction toward attrition',
                'pushes prediction away from attrition'
            ],
            default='no measurable contribution'
        )

        ## Calculate absolute impact
        shap_result['Absolute_Impact'] = (
            shap_result['SHAP_Value'].abs()
        )

        ## Sort features by importance
        shap_result = shap_result.sort_values(
            'Absolute_Impact',
            ascending=False
        )

        ## Display top 10 features
        st.write('Top Contributing Features')

        st.dataframe(
            shap_result[
                ['Feature', 'SHAP_Value', 'Impact']
            ].head(10),
            use_container_width=True
        )

        ## SHAP bar chart
        fig, ax = plt.subplots(figsize=(9, 5))

        top_features = shap_result.head(10).sort_values(
            'SHAP_Value'
        )

        ax.barh(
            top_features['Feature'],
            top_features['SHAP_Value']
        )

        ax.set_xlabel('SHAP Value')
        ax.set_title('Feature Contributions to Attrition Prediction')

        st.pyplot(fig)
        plt.close(fig)

        st.divider()





elif page == "What-if Simulator":

    st.title("What-if Risk Simulator")

    st.write(
        "Explore how hypothetical changes in employee "
        "attributes affect predicted attrition risk."
    )

    st.divider()

    # ==========================================
    # 1. EXISTING EMPLOYEE WHAT-IF ANALYSIS
    # ==========================================

    st.header("Existing Employee What-if Analysis")

    selected_employee_id = st.selectbox(
        "Select Existing Employee ID",
        risk_report['Employee_ID'],
        key='existing_whatif_employee_id'
    )

    # Get selected employee data
    existing_employee_data = X.iloc[
        [selected_employee_id - 1]
    ].copy()

    st.write("Change the selected employee attributes below.")

    # OverTime
    st.write("OverTime")

    current_existing_overtime = (
        existing_employee_data['OverTime'].iloc[0]
    )

    new_existing_overtime = st.selectbox(
        "Change OverTime",
        ['No', 'Yes'],
        index=['No', 'Yes'].index(current_existing_overtime),
        key='existing_whatif_overtime'
    )

    # Job Satisfaction
    st.write("#### Job Satisfaction")

    current_existing_satisfaction = (
        existing_employee_data['JobSatisfaction'].iloc[0]
    )

    new_existing_satisfaction = st.slider(
        "Job Satisfaction",
        min_value=1,
        max_value=4,
        value=int(current_existing_satisfaction),
        key='existing_whatif_satisfaction'
    )

    # Monthly Income
    st.write("#### Monthly Income")

    current_existing_income = (
        existing_employee_data['MonthlyIncome'].iloc[0]
    )

    new_existing_income = st.number_input(
        "Monthly Income",
        min_value=0,
        value=int(current_existing_income),
        step=1000,
        key='existing_whatif_income'
    )

    # Apply hypothetical changes
    hypothetical_existing_employee = (
        existing_employee_data.copy()
    )

    hypothetical_existing_employee['OverTime'] = (
        new_existing_overtime
    )

    hypothetical_existing_employee['JobSatisfaction'] = (
        new_existing_satisfaction
    )

    hypothetical_existing_employee['MonthlyIncome'] = (
        new_existing_income
    )

    # Predict original and hypothetical risk
    existing_original_probability = (
        model.predict_proba(existing_employee_data)[:, 1][0]
    )

    existing_hypothetical_probability = (
        model.predict_proba(
            hypothetical_existing_employee
        )[:, 1][0]
    )

    existing_original_risk = (
        existing_original_probability * 100
    )

    existing_hypothetical_risk = (
        existing_hypothetical_probability * 100
    )

    existing_risk_difference = (
        existing_hypothetical_risk - existing_original_risk
    )

    # Display results
    st.subheader("Existing Employee What-if Results")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Original Risk",
        f"{existing_original_risk:.2f}%"
    )

    col2.metric(
        "Hypothetical Risk",
        f"{existing_hypothetical_risk:.2f}%",
        delta=f"{existing_risk_difference:+.2f}%"
    )

    col3.metric(
        "Risk Difference",
        f"{existing_risk_difference:+.2f}%"
    )

    # Interpretation
    if existing_risk_difference > 0:

        st.warning(
            "The changed employee attributes increase "
            "the predicted attrition risk."
        )

    elif existing_risk_difference < 0:

        st.success(
            "The changed employee attributes decrease "
            "the predicted attrition risk."
        )

    else:

        st.info(
            "The changed attributes do not affect "
            "the predicted attrition risk."
        )

    st.divider()

    # ==========================================
    # 2. NEW EMPLOYEE WHAT-IF ANALYSIS
    # ==========================================

    st.header("New Employee What-if Analysis")

    if "new_employee" in st.session_state:

        new_employee_data = (
            st.session_state['new_employee'].copy()
        )
        st.write(
            f"Employee ID : **{st.session_state['new_employee_id']}**"
        )

        st.write(
            "Explore hypothetical changes for the "
            "new employee submitted in the prediction page."
        )

        # OverTime
        st.write("OverTime")

        current_new_overtime = (
            new_employee_data['OverTime'].iloc[0]
        )

        new_employee_overtime = st.selectbox(
            "Change OverTime for New Employee",
            ['No', 'Yes'],
            index=['No', 'Yes'].index(current_new_overtime),
            key='new_whatif_overtime'
        )

        # Job Satisfaction
        st.write("#### Job Satisfaction")

        current_new_satisfaction = (
            new_employee_data['JobSatisfaction'].iloc[0]
        )

        new_employee_satisfaction = st.slider(
            "New Employee Job Satisfaction",
            min_value=1,
            max_value=4,
            value=int(current_new_satisfaction),
            key='new_whatif_satisfaction'
        )

        # Monthly Income
        st.write("#### Monthly Income")

        current_new_income = (
            new_employee_data['MonthlyIncome'].iloc[0]
        )

        new_employee_income = st.number_input(
            "New Employee Monthly Income",
            min_value=0,
            value=int(current_new_income),
            step=1000,
            key='new_whatif_income'
        )

        # Apply hypothetical changes
        hypothetical_new_employee = (
            new_employee_data.copy()
        )

        hypothetical_new_employee['OverTime'] = (
            new_employee_overtime
        )

        hypothetical_new_employee['JobSatisfaction'] = (
            new_employee_satisfaction
        )

        hypothetical_new_employee['MonthlyIncome'] = (
            new_employee_income
        )

        # Predict original and hypothetical risk
        new_employee_original_probability = (
            model.predict_proba(new_employee_data)[:, 1][0]
        )

        new_employee_hypothetical_probability = (
            model.predict_proba(
                hypothetical_new_employee
            )[:, 1][0]
        )

        new_employee_original_risk = (
            new_employee_original_probability * 100
        )

        new_employee_hypothetical_risk = (
            new_employee_hypothetical_probability * 100
        )

        new_employee_risk_difference = (
            new_employee_hypothetical_risk
            - new_employee_original_risk
        )

        # Display results
        st.subheader("New Employee What-if Results")

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Original Risk",
            f"{new_employee_original_risk:.2f}%"
        )

        col2.metric(
            "Hypothetical Risk",
            f"{new_employee_hypothetical_risk:.2f}%",
            delta=f"{new_employee_risk_difference:+.2f}%"
        )

        col3.metric(
            "Risk Difference",
            f"{new_employee_risk_difference:+.2f}%"
        )

        # Interpretation
        if new_employee_risk_difference > 0:

            st.warning(
                "The changed attributes increase the "
                "new employee's predicted attrition risk."
            )

        elif new_employee_risk_difference < 0:

            st.success(
                "The changed attributes decrease the "
                "new employee's predicted attrition risk."
            )

        else:

            st.info(
                "The changed attributes do not affect "
                "the new employee's predicted attrition risk."
            )

    else:

        st.info(
            "No new employee prediction is available yet. "
            "Go to the New Employee page and submit an employee "
            "profile first."
        )

    st.divider()