import gradio as gr
import pandas as pd
import numpy as np
import pickle
with open("student_rf.pkl",'rb') as f:
        model=pickle.load(f) 
def hsc_result_predictor(gender,age,address,famsize,Pstatus,M_Edu,F_Edu,M_Job,F_Job,relationship,smoker,tuition_fee,time_friends,ssc_result):

    df=pd.DataFrame([[
        gender,age,address,famsize,Pstatus,M_Edu,F_Edu,M_Job,F_Job,relationship,smoker,tuition_fee,time_friends,ssc_result
    ]],
    columns=[
        "gender","age","address","famsize","Pstatus","M_Edu","F_Edu","M_Job","F_Job","relationship","smoker","tuition_fee","time_friends","ssc_result"
    ]
    )

    predict=model.predict(df)

    return f"Predict HSC Result: {np.clip(predict[0],0,5):.2f}"

inputs=[
        gr.Radio(["M","F"],label="Gender"),
        gr.Number(label="Age",precision=0),
        gr.Radio(["Urban","Rular"],label="Address"),
        gr.Radio(["GT3", "LE3"], label="Family Size"),
        gr.Radio(["Together", "Apart"], label="Parent Status"),
        gr.Slider(0, 4, step=1, label="Mother's Edu"),
        gr.Slider(0, 4, step=1, label="Father's Edu"),
        gr.Dropdown(["At_home", "Health", "Other", "Services", "Teacher"], label="Mother's Job"),
        gr.Dropdown(["Teacher", "Other", "Services", "Health", "Business", "Farmer"], label="Father's Job"),
        gr.Radio(["Yes", "No"], label="Relationship"),
        gr.Radio(["Yes", "No"], label="Smoker"),
        gr.Number(label="Tuition Fee"),
        gr.Slider(1, 5, step=1, label="Time with Friends"),
        gr.Number(label="SSC Result (GPA)")
]


app=gr.Interface(
        fn=hsc_result_predictor,
        inputs=inputs,
        outputs="text",
        title="HSC Result Predictor"
)

app.launch()