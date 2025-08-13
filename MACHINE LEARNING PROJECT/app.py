import streamlit as st
import pandas as pd

from trainModels import trainModels
from printChart import printChart

st.title('Machine Learning Model Explorer')

st.sidebar.title('Navigation')
options = ['Home', 'Upload Data', 'Select Features', 'Model Training', 'Results']
selection = st.sidebar.radio('Go to', options)

if selection == 'Home':
    st.write("""Welcome to the Machine Learning Model Explorer!
This app allows you to upload your dataset, select features, train a model, and view the results.
- Upload your dataset
- Select features and target variables
- Choose and train different ML models
- Evaluate and visualize the results.
""")

   
if selection == 'Upload Data':
    st.header('Upload your dataset')
    uploaded_file = st.file_uploader("Choose a CSV file to upload", type="csv")

    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
        st.write("Data Preview:")
        st.dataframe(df.head())

        st.session_state['df'] = df


if selection == 'Select Features':
    st.header('Select Features and Target Variable')
    
    if 'df' not in st.session_state:
        st.warning("Please upload a dataset first.")
    else:
        df = st.session_state['df']
        all_columns = df.select_dtypes(exclude=['category', 'object']).columns.tolist()

        target = st.selectbox('Select Target Variable', all_columns)
        features = st.multiselect('Select Features', [col for col in all_columns if col != target])

        if st.button('Confirm Selection'):
            if not features:
                st.error('Please select at least one feature')
            else:
                st.session_state['features'] = features
                st.session_state['target'] = target
                st.success('Features and target variable selected successfully.')


if selection == 'Model Training':
    st.header('Train Machine Learning Models')

    if 'df' not in st.session_state or 'features' not in st.session_state or 'target' not in st.session_state:
        st.warning('Please upload a dataset and select features first.')
    else:
        trainModels()

if selection == 'Results':
    st.header('Model performance Results')

    if 'trained_models' not in st.session_state:
        st.warning('Please train the models first.')
    else: 
        trained_models = st.session_state['trained_models']
        X_test = st.session_state['X_test']
        y_test = st.session_state['y_test']

        for model_name, model in trained_models.items():
            printChart(model_name, model, X_test, y_test)