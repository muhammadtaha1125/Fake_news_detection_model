import streamlit as st
import pickle
import re
import nltk
from nltk.corpus import stopwords
import numpy as np


# ================= CONFIG =================

st.set_page_config(
    page_title="Fake News Detection AI",
    page_icon="🛡️",
    layout="wide"
)



# ================= MODEL =================

nltk.download("stopwords")

stop_words = set(stopwords.words("english"))


model = pickle.load(
    open("model2.pkl","rb")
)

vectorizer = pickle.load(
    open("vectorizer2.pkl","rb")
)



# ================= SESSION =================

if "history" not in st.session_state:
    st.session_state.history = []



# ================= CLEAN =================

def clean_text(text):

    text = text.lower()

    text = re.sub(
        "[^a-zA-Z]",
        " ",
        text
    )

    words = text.split()

    words = [
        w for w in words
        if w not in stop_words
    ]

    return " ".join(words)



# ================= PREDICT =================

def predict_news(text):

    cleaned = clean_text(text)

    vector = vectorizer.transform(
        [cleaned]
    )

    prediction = model.predict(vector)[0]


    if hasattr(model,"predict_proba"):

        confidence = (
            np.max(
                model.predict_proba(vector)
            )
            *100
        )

    else:

        confidence = 85


    return prediction,confidence




# ================= STYLE =================


st.markdown("""

<style>


.stApp{

background:
linear-gradient(
135deg,
#020617,
#111827
);

color:white;

}



section[data-testid="stSidebar"]{


background:#020617;

border-right:1px solid #1e293b;

}



section[data-testid="stSidebar"] *{

color:white;

}



.title{


text-align:center;

font-size:48px;

font-weight:800;


background:

linear-gradient(
90deg,
#38bdf8,
#818cf8
);


-webkit-background-clip:text;

color:transparent;

}



.subtitle{


text-align:center;

color:#94a3b8;

font-size:18px;

margin-bottom:35px;

}




.card{


background:#111827;

padding:25px;

border-radius:18px;

border:1px solid #334155;

}



textarea{


background:#020617 !important;

color:white !important;

border-radius:15px !important;

}




.stButton button{


background:

linear-gradient(
90deg,
#2563eb,
#06b6d4
);


color:white;


border:none;


border-radius:12px;


height:50px;


font-weight:700;

font-size:16px;


}




.result{


padding:30px;

border-radius:20px;

margin-top:25px;

text-align:center;

font-size:26px;

font-weight:800;


}



.metric{


background:#111827;


padding:20px;


border-radius:15px;


border:1px solid #334155;


text-align:center;


}



.history{


background:#111827;


padding:18px;


border-radius:15px;


border:1px solid #334155;


margin-bottom:15px;


}



</style>

""",
unsafe_allow_html=True)





# ================= SIDEBAR =================


st.sidebar.title(
"🛡️ Fake News Detection AI"
)

st.sidebar.caption(
"Fake News Intelligence System"
)


page = st.sidebar.radio(
"Navigation",
[
"Analyzer",
"History",
"About"
]

)





# ================= HEADER =================


st.markdown(
"""
<div class="title">

Fake News Detection AI

</div>


<div class="subtitle">

AI powered misinformation detection platform

</div>

""",
unsafe_allow_html=True
)





# ================= ANALYZER =================


if page=="Analyzer":


    st.markdown(

    """

    <div class="card">

    <h2>
    🔍 Analyze News
    </h2>


    <p>
    Enter news text and let AI verify authenticity.
    </p>


    </div>

    """,

    unsafe_allow_html=True

    )


    st.write("")


    text = st.text_area(
        "Enter News Text",
        height=170
    )



    if st.button(
        "🚀 Run AI Analysis"
    ):


        if text.strip()=="":

            st.warning(
                "Please enter news text"
            )


        else:


            prediction,confidence = predict_news(text)



            st.session_state.history.append({

                "text":
                text[:80]+"...",


                "result":
                prediction,


                "confidence":
                round(confidence,2)

            })





            if prediction==0:


                st.markdown(

                f"""

                <div class="result"

                style="background:#450a0a;
                color:#fecaca;
                border:1px solid #dc2626;">

                🚨 FAKE NEWS DETECTED

                <br><br>

                Confidence:
                {confidence:.2f}%

                </div>

                """,

                unsafe_allow_html=True

                )



            else:


                st.markdown(

                f"""

                <div class="result"

                style="background:#052e16;
                color:#bbf7d0;
                border:1px solid #16a34a;">


                ✅ REAL NEWS


                <br><br>


                Confidence:

                {confidence:.2f}%


                </div>


                """,

                unsafe_allow_html=True

                )




    st.write("")


    a,b,c = st.columns(3)


    a.markdown(
    '<div class="metric">🤖<br>ML Model</div>',
    unsafe_allow_html=True
    )


    b.markdown(
    '<div class="metric">⚡<br>Real-Time</div>',
    unsafe_allow_html=True
    )


    c.markdown(
    '<div class="metric">🎯<br>Confidence</div>',
    unsafe_allow_html=True
    )






# ================= HISTORY =================


elif page=="History":


    st.title("📊 Prediction History")


    if not st.session_state.history:

        st.info(
            "No predictions yet"
        )

    else:


        for item in reversed(
            st.session_state.history[-10:]
        ):


            st.markdown(

            f"""

            <div class="history">


            📝 {item['text']}

            <br><br>

            🎯 Result:

            {
            "FAKE"
            if item['result']==0
            else
            "REAL"
            }


            <br>

            📈 Confidence:

            {item['confidence']}%


            </div>

            """,

            unsafe_allow_html=True

            )







# ================= ABOUT =================


else:


    st.title(
        "🧠 About NeuraGuard AI"
    )


    st.write(
"""
Machine learning based fake news detection platform.

### Stack

🐍 Python

🤖 Scikit-Learn

📊 TF-IDF

⚡ Streamlit


### Features

✔ Real-time analysis

✔ Confidence score

✔ Prediction history

✔ SaaS dashboard UI

"""
)